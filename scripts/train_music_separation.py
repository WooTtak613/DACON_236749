"""Adapt the original music expert on paired clean/separated views; preserve all originals."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
import argparse
from collections import Counter,defaultdict
import csv
import fcntl
import gc
import json
import math
from pathlib import Path
import random
import shutil
import signal
import tempfile
import time
import traceback

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader,Dataset
from scipy.special import expit
from train_music_finetune import setup,metrics,monitored_parameters,optimizer_for
from music_finetune_model import MusicFineTune,FORMAT
from music_finetune_data import AllTrackBatches,encode_input,worker_init,codec
from music_features import starts
from training_state import atomic_save,cpu_state,rng_state,restore_rng
from music_separation_data import ROOT,RUN,DATA,BASE,read_csv,read_plan,audio_path,seed,sha,write,now,render,finalize


class PairedAudio(Dataset):
    def __init__(self,rows,kind,weights,plan,probe=False):
        self.rows,self.kind,self.weights,self.probe=rows,kind,weights,probe
        self.views=defaultdict(list)
        for r in plan:
            if r['split']=='train' or probe:self.views[r['music_id']].append(r)

    def __len__(self): return len(self.rows)

    def __getitem__(self,key):
        epoch,i=key;r=self.rows[i]
        rng=np.random.default_rng(seed(f'adapt/{epoch}/{r["id"]}'))
        n=min(64000 if rng.random()<.25 else 80000,int(r['frames']))
        offset=int(rng.integers(max(1,int(r['frames'])-n+1)))
        clean,sr=sf.read(r['audio_path'],start=offset,frames=n,dtype='float32');assert sr==16000
        choices=self.views[r['id']];view=choices[(epoch+seed(r['id']))%len(choices)]
        path=RUN/'probe_audio'/(view['id']+'.wav') if self.probe else audio_path(view)
        separated,sr=sf.read(path,start=int(rng.integers(192000-n+1)),frames=n,dtype='float32');assert sr==16000
        if rng.random()<.2:clean=codec(clean,int(rng.choice([64,96,128])))
        gain=np.float32(10**(rng.uniform(-6,6)/20))
        clean*=gain;separated*=gain
        assert len(clean)==len(separated)==n and np.isfinite(clean).all() and np.isfinite(separated).all()
        return torch.stack([encode_input(clean,self.kind),encode_input(separated,self.kind)]),int(r['target_fake']),float(self.weights[i])


class AdaptDev(Dataset):
    def __init__(self,rows,kind,plan,probe=False):
        self.kind=kind
        self.tracks=[dict(r,domain='clean',path=r['audio_path']) for r in rows]
        lookup={r['id']:r for r in rows}
        for v in plan:
            if v['split']=='dev':
                original=lookup[v['music_id']]
                path=RUN/'probe_audio'/(v['id']+'.wav') if probe else audio_path(v)
                self.tracks.append(dict(original,id=v['id'],domain='separated',path=str(path),
                    frames=192000,voice_fake=v['voice_fake'],vocal_type=v['vocal_type'],voice_gain_db=v['voice_gain_db']))
        self.entries=[(i,s) for i,r in enumerate(self.tracks) for s in starts(int(r['frames']))]

    def __len__(self):return len(self.entries)

    def __getitem__(self,i):
        track,offset=self.entries[i];r=self.tracks[track]
        x,sr=sf.read(r['path'],start=offset,frames=80000,dtype='float32');assert sr==16000 and len(x)>=64000
        return encode_input(x,self.kind),track


@torch.inference_mode()
def evaluate(model,loader,report,epoch):
    model.eval();rows=loader.dataset.tracks;sums=np.zeros(len(rows));counts=np.zeros(len(rows),np.int64)
    for i,(x,index) in enumerate(loader,1):
        z=model(x.cuda(non_blocking=True));assert torch.isfinite(z).all()
        np.add.at(sums,index.numpy(),(z[:,1]-z[:,0]).cpu().numpy());np.add.at(counts,index.numpy(),1)
        if i==1 or i%100==0:report('validating',epoch=epoch,batch=i,batches=len(loader))
    assert (counts>0).all();scores=sums/counts;result={}
    for domain in ('clean','separated'):
        idx=[i for i,r in enumerate(rows) if r['domain']==domain]
        result[domain]=metrics([rows[i] for i in idx],scores[idx])
    result['eer']=(result['clean']['eer']+result['separated']['eer'])/2
    result['loss']=(result['clean']['loss']+result['separated']['loss'])/2
    result['criterion']='mean of clean-music EER and separated-music EER; loss tie break'
    result['separated_by_voice']={}
    for fake in (0,1):
        for typ in ('speech','singing'):
            idx=[i for i,r in enumerate(rows) if r['domain']=='separated' and r['voice_fake']==fake and r['vocal_type']==typ]
            result['separated_by_voice'][f'{typ}_{fake}']=metrics([rows[i] for i in idx],scores[idx])
    return result,scores


def initialize(kind):
    saved=torch.load(BASE/kind/'best.pt',map_location='cpu',weights_only=True)
    model=MusicFineTune(saved['config']);model.load_state_dict(saved['model'],strict=True)
    return model.cuda(),saved


def pair_loss(model,x,y,weight):
    batch=len(y);z=model(x.flatten(0,1)).reshape(batch,2,2)
    ce=torch.nn.functional.cross_entropy(z.reshape(-1,2),y[:,None].expand(-1,2).reshape(-1),
        reduction='none',label_smoothing=.02).reshape(batch,2)
    return ((.3*ce[:,0]+.7*ce[:,1])*weight).sum()


def prepare_model(kind):
    setup();out=RUN/kind;out.mkdir(exist_ok=True,parents=True)
    if (out/'config.json').exists():raise FileExistsError('Prepared run preserved')
    model,saved=initialize(kind)
    assert sha(BASE/kind/'best.pt')==json.loads((BASE/kind/'COMPLETE.json').read_text())['best_sha256']
    config=dict(saved['config'])
    config.update(experiment='separated_music_adaptation',initial_checkpoint=str(BASE/kind/'best.pt'),
        initial_checkpoint_sha256=sha(BASE/kind/'best.pt'),initial_epoch=saved['epoch'],
        encoder_lr=1e-6 if kind=='mert' else 2e-6,head_lr=1e-5,
        max_epochs=60,min_epochs=5,patience=7,warmup_epochs=.5,
        scheduler='ReduceLROnPlateau factor=.5 patience=2 min_lr=base/32',
        clean_loss_weight=.3,separated_loss_weight=.7,micro_pairs=16 if kind=='mert' else 32,
        gradient_accumulation=2 if kind=='mert' else 1,effective_batch_size=64,effective_track_pairs=32,
        num_workers=10,dev_batch_size=64,checkpoint_every_updates=200,
        best_metric='mean(clean dev EER, separated dev EER)',initial_music_eligible_for_best=True,
        training_coverage='all train music once per epoch, paired clean and separated, alternating separated views',
        augmentations=dict(random_crop_seconds=[4,5],gain_db=[-6,6],clean_mp3_probability=.2),
        data_plan_sha256=sha(DATA/'plan.jsonl'),encoder_frozen=False)
    # Stale cosine/old manifest settings must not imply this run uses the original music recipe.
    for k in ('minimum_lr_ratio','manifest_sha256','source_sha256','micro_batch_size','prefetch_factor'):
        config.pop(k,None)
    plan=json.loads((RUN/'probe_audio/rows.json').read_text())
    ids=list(dict.fromkeys(r['music_id'] for r in plan))
    music={r['id']:r for s in ('train','dev') for r in read_csv(DATA/f'{s}.csv')}
    dataset=PairedAudio([music[i] for i in ids],kind,np.ones(len(ids)),plan,True)
    data=[dataset[(1,i)] for i in range(len(ids))]
    x=torch.stack([t[0] for t in data]);y=torch.tensor([t[1] for t in data])
    repeat=math.ceil(config['micro_pairs']/len(x));x=x.repeat((repeat,)+(1,)*(x.ndim-1))[:config['micro_pairs']].cuda()
    y=y.repeat(repeat)[:config['micro_pairs']].cuda();weight=torch.ones(len(y),device='cuda')
    opt=optimizer_for(model,config);names=monitored_parameters(model)
    before={n:p.detach().cpu().clone() for n,p in model.named_parameters() if n in names}
    def step():
        model.train();opt.zero_grad(set_to_none=True)
        loss=pair_loss(model,x,y,weight)/len(y);assert torch.isfinite(loss)
        loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
        return float(loss.detach()),float(norm)
    torch.cuda.reset_peak_memory_stats();started=time.monotonic();loss,norm=step();torch.cuda.synchronize()
    grads={n:float(p.grad.norm()) for n,p in model.named_parameters() if n in names}
    updates={n:float((p.detach().cpu()-before[n]).abs().max()) for n,p in model.named_parameters() if n in names}
    assert all(v>0 and math.isfinite(v) for v in grads.values()) and all(v>0 for v in updates.values())
    with tempfile.TemporaryDirectory(prefix='resume_',dir=out) as temp:
        checkpoint=Path(temp)/'probe.pt';atomic_save(checkpoint,dict(model=cpu_state(model),optimizer=opt.state_dict(),rng=rng_state()))
        step();expected={n:p.detach().cpu().clone() for n,p in model.named_parameters() if n in names}
        checkpoint=torch.load(checkpoint,map_location='cpu',weights_only=False)
        model.load_state_dict(checkpoint['model']);opt.load_state_dict(checkpoint['optimizer']);restore_rng(checkpoint['rng']);step()
        delta=max(float((p.detach().cpu()-expected[n]).abs().max()) for n,p in model.named_parameters() if n in names)
        assert delta<1e-6,delta
    dev_probe=DataLoader(AdaptDev([music[i] for i in ids],kind,plan,probe=True),batch_size=8,num_workers=0)
    evaluation,_=evaluate(model,dev_probe,lambda *args,**kw:None,0)
    assert math.isfinite(evaluation['eer'])
    write(out/'PREFLIGHT.json',dict(status='passed',kind=kind,clean_and_actual_separated_audio=True,
        all_12_layers_updated=True,aasist_updated=True,gradients=grads,updates=updates,resume_max_delta=delta,
        loss=loss,gradient_norm=norm,peak_cuda_MiB=torch.cuda.max_memory_allocated()/2**20,
        seconds=time.monotonic()-started,probe_updates_discarded=True,
        clean_and_separated_dev_execution_verified=True,evaluation_smoke=evaluation))
    files=[ROOT/'scripts'/n for n in ('train_music_separation.py','music_separation_data.py','train_music_finetune.py',
        'music_finetune_model.py','music_finetune_data.py','music_features.py','music_architecture.py',
        'training_state.py','prepare_music_finetune.py')]
    config['source_sha256']={str(p):sha(p) for p in files}
    write(out/'config.json',config);(out/'src').mkdir()
    for p in files:shutil.copyfile(p,out/'src'/p.name)
    write(out/'STATUS.json',dict(stage='prepared',kind=kind,updated_utc=now()))
    print('ADAPTATION PREFLIGHT PASSED',kind,flush=True)


def train(kind):
    setup();out=RUN/kind;config=json.loads((out/'config.json').read_text());config_sha=sha(out/'config.json')
    for p,h in config['source_sha256'].items(): assert sha(p)==h,p
    assert json.loads((DATA/'COMPLETE.json').read_text())['status']=='verified'
    assert sha(DATA/'plan.jsonl')==config['data_plan_sha256']
    assert sha(config['initial_checkpoint'])==config['initial_checkpoint_sha256']
    lock=(out/'RUN.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (out/'COMPLETE.json').exists():return
    def report(stage,**kw):write(out/'STATUS.json',dict(stage=stage,kind=kind,pid=os.getpid(),updated_utc=now(),**kw))
    report('loading')
    rows,dev=read_csv(DATA/'train.csv'),read_csv(DATA/'dev.csv');plan=read_plan()
    counts=Counter((r['target_fake'],r['source'].lower(),r['generator'].lower()) for r in rows)
    labels=Counter(r['target_fake'] for r in rows);domains=Counter(k[0] for k in counts)
    weights=np.array([np.clip(math.sqrt(labels[r['target_fake']]/domains[r['target_fake']]/counts[r['target_fake'],r['source'].lower(),r['generator'].lower()]),.5,2.) for r in rows])
    for label in labels:
        mask=np.array([r['target_fake']==label for r in rows]);weights[mask]*=len(rows)/(2*labels[label])/weights[mask].mean()
    dataset=PairedAudio(rows,kind,weights,plan);sampler=AllTrackBatches(len(rows),config['micro_pairs'])
    loader=DataLoader(dataset,batch_sampler=sampler,num_workers=config['num_workers'],persistent_workers=True,
        prefetch_factor=3,pin_memory=True,worker_init_fn=worker_init,generator=torch.Generator().manual_seed(2828))
    devloader=DataLoader(AdaptDev(dev,kind,plan),batch_size=64,num_workers=8,persistent_workers=True,
        prefetch_factor=2,pin_memory=True,worker_init_fn=worker_init,generator=torch.Generator().manual_seed(3939))
    model,_=initialize(kind);opt=optimizer_for(model,config)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='min',factor=.5,patience=2,threshold=0.,
        min_lr=[g['initial_lr']/32 for g in opt.param_groups],eps=1e-12)
    steps=math.ceil(len(sampler.batches())/config['gradient_accumulation']);warmup=round(steps*config['warmup_epochs'])
    epoch,start_batch,update,bad,best,history=1,0,0,0,None,[];partial_loss,partial_seen=0.,0
    stop={'requested':False}
    signal.signal(signal.SIGTERM,lambda *args:stop.update(requested=True))
    signal.signal(signal.SIGINT,lambda *args:stop.update(requested=True))
    def save_best(ep,result,scores):
        atomic_save(out/'best.pt',dict(format=FORMAT,kind=kind,config=config,config_sha256=config_sha,
            epoch=ep,dev=result,model=cpu_state(model),encoder_finetuned=True,separation_adapted=ep>0))
        with (out/'best_dev_scores.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['id','domain','target_fake','logit','probability'])
            w.writerows((r['id'],r['domain'],r['target_fake'],float(s),float(expit(s))) for r,s in zip(devloader.dataset.tracks,scores))
    def save_last(ep,nb,loss_sum,seen):
        atomic_save(out/'last.pt',dict(format=FORMAT,config_sha256=config_sha,model=cpu_state(model),optimizer=opt.state_dict(),
            scheduler=scheduler.state_dict(),rng=rng_state(),epoch=ep,next_batch=nb,update=update,bad_epochs=bad,
            best=best,history=history,partial_loss=loss_sum,partial_seen=seen))
    if (out/'last.pt').exists():
        state=torch.load(out/'last.pt',map_location='cpu',weights_only=False);assert state['config_sha256']==config_sha
        model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler']);restore_rng(state['rng'])
        epoch,start_batch,update,bad,best,history=[state[k] for k in ('epoch','next_batch','update','bad_epochs','best','history')]
        partial_loss,partial_seen=state['partial_loss'],state['partial_seen'];del state
    else:
        result,scores=evaluate(model,devloader,report,0);best=dict(epoch=0,dev=result)
        write(out/'BASELINE_DEV.json',result);save_best(0,result,scores)
        random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
        save_last(1,0,0.,0)
        print('Initial music clean/separated/macro EER',kind,result['clean']['eer'],result['separated']['eer'],result['eer'],flush=True)
    while epoch<=config['max_epochs']:
        if epoch>config['min_epochs'] and bad>=config['patience']:break
        sampler.epoch=epoch;sampler.start_batch=start_batch;all_batches=sampler.batches()
        model.train();opt.zero_grad(set_to_none=True);started=time.monotonic();loss_sum,seen=partial_loss,partial_seen
        end=start_batch;group_pairs=0
        for batch_index,(x,y,w) in enumerate(loader,start_batch):
            if batch_index==end:
                end=min(batch_index+config['gradient_accumulation'],len(all_batches))
                group_pairs=sum(len(all_batches[i]) for i in range(batch_index,end))
                if update<warmup:
                    for g in opt.param_groups:g['lr']=g['initial_lr']*(.1+.9*(update+1)/warmup)
            x=x.cuda(non_blocking=True);y=y.cuda(non_blocking=True);w=w.cuda(non_blocking=True).float()
            loss=pair_loss(model,x,y,w)/group_pairs;assert torch.isfinite(loss)
            loss.backward();loss_sum+=float(loss.detach())*group_pairs;seen+=len(y)
            if batch_index+1==end:
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();opt.zero_grad(set_to_none=True);update+=1
                if update==1 or update%20==0:
                    report('training',epoch=epoch,batch=batch_index+1,batches=len(all_batches),update=update,
                        seen_music=seen,train_music=len(rows),audio_examples=seen*2,loss=loss_sum/seen,
                        gradient_norm=float(norm),max_lr=max(g['lr'] for g in opt.param_groups),
                        peak_cuda_MiB=torch.cuda.max_memory_allocated()/2**20,elapsed_epoch_seconds=time.monotonic()-started)
                    print(kind,'epoch',epoch,'seen',seen,'/',len(rows),'loss',loss_sum/seen,flush=True)
                if update%config['checkpoint_every_updates']==0 or stop['requested']:save_last(epoch,batch_index+1,loss_sum,seen)
                if stop['requested']:report('paused',epoch=epoch,next_batch=batch_index+1);return
        assert seen==len(rows)
        result,scores=evaluate(model,devloader,report,epoch)
        improved=(result['eer'],result['loss'])<(best['dev']['eer'],best['dev']['loss'])
        if improved:best=dict(epoch=epoch,dev=result);bad=0;save_best(epoch,result,scores)
        else:bad+=1
        scheduler.step(result['eer'])
        history.append(dict(epoch=epoch,dev=result,train_loss=loss_sum/seen,all_train_music_seen=seen,
            seconds=time.monotonic()-started,update=update,improved=improved,max_lr=max(g['lr'] for g in opt.param_groups)))
        write(out/'history.json',history);save_last(epoch+1,0,0.,0)
        print('EPOCH COMPLETE',kind,epoch,'clean/separated/macro',result['clean']['eer'],result['separated']['eer'],result['eer'],'best',best['epoch'],flush=True)
        epoch+=1;start_batch=0;partial_loss,partial_seen=0.,0
    saved=torch.load(out/'best.pt',map_location='cpu',weights_only=True);model.load_state_dict(saved['model']);del saved
    reproduced,_=evaluate(model,devloader,report,best['epoch'])
    for domain in ('clean','separated'):assert abs(reproduced[domain]['eer']-best['dev'][domain]['eer'])<1e-6
    write(out/'COMPLETE.json',dict(status='trained',kind=kind,completed_utc=now(),epochs=len(history),best=best,
        best_checkpoint=str(out/'best.pt'),best_sha256=sha(out/'best.pt'),separation_adapted=best['epoch']>0,
        initial_music_retained_as_best=best['epoch']==0,checkpoint_reload_dev_eer_verified=True,
        encoder_finetuned=True,all_12_transformer_layers_finetuned=True,seed_repetitions=False,
        train_files=len(rows),clean_dev_files=len(dev),separated_dev_views=10212,
        official_submission_performance_verified=False,zip_created=False))
    report('complete',best_epoch=best['epoch'],best_dev=best['dev'])


def pipeline(kind):
    out=RUN/kind
    config=json.loads((out/'config.json').read_text())
    for p,h in config['source_sha256'].items():assert sha(p)==h,p
    shard=0 if kind=='mert' else 1
    write(out/'STATUS.json',dict(stage='preparing_separated_audio',shard=shard,updated_utc=now()))
    render(shard)
    other=RUN/f'render_{1-shard}'
    while not (other/'COMPLETE.json').exists():
        if (RUN/('beats' if kind=='mert' else 'mert')/'ERROR.json').exists():
            raise RuntimeError('Other data-preparation shard failed; preserved current shard')
        write(out/'STATUS.json',dict(stage='waiting_for_other_data_shard',updated_utc=now()))
        time.sleep(30)
    finalize();gc.collect();torch.cuda.empty_cache();train(kind)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--kind',required=True,choices=['beats']);p.add_argument('command',choices=['prepare','train','pipeline'])
    args=p.parse_args()
    try:
        {'prepare':prepare_model,'train':train,'pipeline':pipeline}[args.command](args.kind)
    except Exception:
        write(RUN/args.kind/'ERROR.json',dict(at=now(),traceback=traceback.format_exc()))
        write(RUN/args.kind/'STATUS.json',dict(stage='failed',updated_utc=now()))
        raise
