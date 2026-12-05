"""One full-SSL fine-tuning run per GPU; best is selected only by dev EER."""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import collections
import csv
from datetime import datetime, timezone
import fcntl
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import signal
import sys
import tempfile
import time
import traceback

import numpy as np
import torch
from torch.utils.data import DataLoader
from scipy.special import expit
from sklearn.metrics import roc_curve, roc_auc_score, log_loss

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from music_finetune_model import FORMAT, MusicFineTune, parameter_groups
from music_finetune_data import TrainAudio, DevAudio, AllTrackBatches, worker_init, encode_input
from training_state import atomic_save, cpu_state, rng_state, restore_rng
from prepare_music_finetune import sha, read, write

RUN=ROOT/'runs/music_finetune'
DATA=RUN/'data'


def now(): return datetime.now(timezone.utc).isoformat()


def setup():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.cuda.set_per_process_memory_fraction(.92)
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)


def initial_config(kind):
    label='MERT' if kind=='mert' else 'BEATs'
    initial=ROOT/'data/music_initialization'/kind
    selected=json.loads((initial/'selected.json').read_text())
    assert selected['kind']==kind and selected['architecture_version']=='v2_1'
    return dict(format=FORMAT,kind=kind,seed=42,seed_repetitions=False,
        assets=str(initial/'assets'),initial_head=str(initial/'head.pt'),
        initial_head_sha256=sha(initial/'head.pt'),initial_head_epoch=selected['epoch'],
        architecture=selected['architecture'],head_dropout=selected['dropout'],
        encoder_lr=5e-6 if kind=='mert' else 1e-5,
        head_lr=3e-5 if kind=='mert' else 5e-5,
        layer_lr_decay=.8 if kind=='mert' else .85,weight_decay=.01,
        effective_batch_size=64,max_epochs=20,min_epochs=5,patience=5,
        warmup_epochs=1.,minimum_lr_ratio=.05,gradient_clip=1.,label_smoothing=.02,
        precision='BF16 encoder / FP32 moment pooling and AASIST',tf32=True,
        encoder_frozen=False,trainable_transformer_layers=list(range(1,13)),
        layerdrop=0.,mert_spec_augment=False,pooling_variance_floor=1e-5,
        beats_fbank_location='CPU dataloader workers',num_workers=12,prefetch_factor=4,
        checkpoint_metric='minimum track-level dev EER, dev loss tie break',
        training_coverage='every train track once per epoch; epoch-varying 4/5-second random crop padded to 5 seconds',
        augmentations=dict(mp3_probability=.35,mp3_kbps=[64,96,128],gain_db=[-6,6],
                           noise_probability=.15,noise_snr_db=[30,40]),
        max_gpu_memory_fraction=.92,checkpoint_every_updates=200,
        eval_set=False,additional_voice_training=False,mixed_attribution_training=False,
        official_evaluation_used=False,automatic_zip_creation=False)


def optimizer_for(model,config):
    return torch.optim.AdamW(parameter_groups(model,config),betas=(.9,.999),eps=1e-8,fused=True)


def monitored_parameters(model):
    names=[]
    for index in range(12):
        prefix=f'encoder.model.encoder.layers.{index}.'
        names.append(next(n for n,p in model.named_parameters() if n.startswith(prefix) and p.ndim==2))
    names.append('head.aasist.out_layer.weight')
    return names


def step_once(model,opt,x,y):
    model.train();opt.zero_grad(set_to_none=True)
    loss=torch.nn.functional.cross_entropy(model(x),y,label_smoothing=.02)
    assert torch.isfinite(loss)
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return float(loss.detach()),float(norm)


def trial(config,batch,x,y):
    model=MusicFineTune(config).cuda()
    opt=optimizer_for(model,config)
    x=x.repeat((math.ceil(batch/len(x)),)+(1,)*(x.ndim-1))[:batch].cuda()
    y=y.repeat(math.ceil(batch/len(y)))[:batch].cuda()
    torch.cuda.reset_peak_memory_stats()
    step_once(model,opt,x,y)
    samples=[]
    for _ in range(3):
        torch.cuda.synchronize();started=time.monotonic()
        loss,norm=step_once(model,opt,x,y)
        torch.cuda.synchronize();samples.append(time.monotonic()-started)
    peak=torch.cuda.max_memory_allocated()/2**20
    speed=batch/float(np.median(samples))
    del model,opt,x,y
    gc.collect();torch.cuda.empty_cache()
    return dict(batch=batch,examples_per_second=speed,median_step_seconds=float(np.median(samples)),
                peak_cuda_MiB=peak,loss=loss,gradient_norm=norm,status='passed')


def probe(kind):
    setup()
    out=RUN/kind;out.mkdir(exist_ok=True,parents=True)
    if (out/'config.json').exists(): raise FileExistsError('Prepared run preserved')
    config=initial_config(kind)
    rows=read(DATA/'train.csv')
    # Use eight different real files, balanced by label; probe updates are discarded.
    selected=[r for y in (0,1) for r in [r for r in rows if int(r['target_fake'])==y][:4]]
    import soundfile as sf
    wave=[]
    for r in selected:
        assert sha(r['audio_path'])==r['audio_sha256']
        a,sr=sf.read(r['audio_path'],frames=80000,dtype='float32');assert sr==16000
        wave.append(encode_input(a,kind))
    x=torch.stack(wave);y=torch.tensor([int(r['target_fake']) for r in selected])
    results=[]
    for batch in (8,16,32,64):
        print(kind,'capacity trial',batch,flush=True)
        try:
            result=trial(config,batch,x,y)
        except torch.OutOfMemoryError:
            result=dict(batch=batch,status='out_of_memory')
            gc.collect();torch.cuda.empty_cache()
        results.append(result);write(out/'CAPACITY_PROGRESS.json',dict(trials=results))
        print(json.dumps(result),flush=True)
        if result['status']!='passed': break
    # Leave reserve below the allocator cap; choose throughput, not occupancy alone.
    cap=torch.cuda.get_device_properties(0).total_memory/2**20*.88
    eligible=[r for r in results if r['status']=='passed' and r['peak_cuda_MiB']<cap]
    assert eligible,'No safe full fine-tuning batch'
    chosen=max(eligible,key=lambda r:r['examples_per_second'])
    config.update(micro_batch_size=chosen['batch'],gradient_accumulation=64//chosen['batch'],
                  dev_batch_size=min(64,chosen['batch']*2))
    # Verify gradients reach all transformer blocks and a saved optimizer/RNG
    # resumes the same second update, without retaining any probe-trained weights.
    model=MusicFineTune(config).cuda();opt=optimizer_for(model,config)
    names=monitored_parameters(model)
    before={n:p.detach().cpu().clone() for n,p in model.named_parameters() if n in names}
    x=x.cuda();y=y.cuda()
    loss,norm=step_once(model,opt,x,y)
    gradients={n:float(p.grad.norm()) for n,p in model.named_parameters() if n in names}
    assert all(math.isfinite(g) and g>0 for g in gradients.values()),gradients
    updates={n:float((p.detach().cpu()-before[n]).abs().max()) for n,p in model.named_parameters() if n in names}
    assert all(d>0 for d in updates.values()),updates
    with tempfile.TemporaryDirectory(prefix='resume_probe_',dir=out) as temp:
        checkpoint=Path(temp)/'resume.pt'
        atomic_save(checkpoint,dict(model=cpu_state(model),optimizer=opt.state_dict(),rng=rng_state()))
        step_once(model,opt,x,y)
        expected={n:p.detach().cpu().clone() for n,p in model.named_parameters() if n in names}
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);restore_rng(state['rng'])
        step_once(model,opt,x,y)
        delta=max(float((p.detach().cpu()-expected[n]).abs().max()) for n,p in model.named_parameters() if n in names)
        assert delta<1e-6,delta
    model.eval()
    with torch.inference_mode():
        logits=model(x)
    assert torch.isfinite(logits).all()
    checks=dict(status='passed',kind=kind,trials=results,selected=chosen,
        all_12_ssl_blocks_receive_gradients=True,aasist_receives_gradients=True,
        parameter_updates=updates,gradient_norms=gradients,resume_max_delta=delta,
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        frozen_parameters=sum(p.numel() for p in model.parameters() if not p.requires_grad),
        probe_updates_discarded=True,completed_utc=now())
    del model,opt,state,x,y
    gc.collect();torch.cuda.empty_cache()
    files=[Path(__file__).resolve(),ROOT/'scripts/music_finetune_model.py',ROOT/'scripts/music_finetune_data.py',
           ROOT/'scripts/music_features.py',ROOT/'scripts/music_architecture.py',
           ROOT/'scripts/training_state.py',ROOT/'scripts/prepare_music_finetune.py']
    files.extend(p for p in Path(config['assets']).rglob('*') if p.is_file() and p.suffix!='.pyc' and '__pycache__' not in p.parts)
    files.append(Path(config['initial_head']))
    config['source_sha256']={str(p):sha(p) for p in files}
    config['manifest_sha256']={s:sha(DATA/f'{s}.csv') for s in ('train','dev')}
    write(out/'PREFLIGHT.json',checks)
    write(out/'config.json',config)
    (out/'src').mkdir()
    for p in files[:7]: shutil.copyfile(p,out/'src'/p.name)
    write(out/'STATUS.json',dict(stage='prepared',kind=kind,config_sha256=sha(out/'config.json')))
    print('PREFLIGHT PASSED',kind,'micro_batch',chosen['batch'],'effective_batch',64,flush=True)


def metrics(rows,scores):
    labels=np.array([int(r['target_fake']) for r in rows]);prob=expit(scores)
    fpr,tpr,_=roc_curve(labels,scores,pos_label=1,drop_intermediate=False)
    idx=np.argmin(np.abs(fpr-(1-tpr)))
    return dict(files=len(rows),eer=float((fpr[idx]+1-tpr[idx])/2),auc=float(roc_auc_score(labels,scores)),
                loss=float(log_loss(labels,np.clip(prob,1e-7,1-1e-7),labels=[0,1])))


@torch.inference_mode()
def evaluate(model,loader,rows,report,epoch):
    model.eval();sums=np.zeros(len(rows));counts=np.zeros(len(rows),np.int64)
    for step,(x,index) in enumerate(loader,1):
        logits=model(x.cuda(non_blocking=True))
        assert torch.isfinite(logits).all()
        values=(logits[:,1]-logits[:,0]).cpu().numpy()
        np.add.at(sums,index.numpy(),values);np.add.at(counts,index.numpy(),1)
        if step==1 or step%100==0: report('validating',epoch=epoch,step=step,steps=len(loader))
    assert (counts>0).all()
    scores=sums/counts
    result=metrics(rows,scores)
    result['by_collection']={}
    for label in ['existing','expanded']:
        indices=[i for i,r in enumerate(rows) if r['collection']==label]
        result['by_collection'][label]=metrics([rows[i] for i in indices],scores[indices])
    return result,scores


def train(kind):
    setup()
    out=RUN/kind
    config=json.loads((out/'config.json').read_text())
    prepared=json.loads((DATA/'PREPARED.json').read_text())
    assert prepared['status']=='verified' and prepared['all_accepted_used']
    if (out/'COMPLETE.json').exists(): return
    lock=(out/'RUN.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    digest=sha(out/'config.json')
    def report(stage,**kw):
        write(out/'STATUS.json',dict(stage=stage,kind=kind,pid=os.getpid(),updated_utc=now(),**kw))
    report('loading')
    for p,h in config['source_sha256'].items(): assert sha(p)==h,p
    for split,h in config['manifest_sha256'].items(): assert sha(DATA/f'{split}.csv')==h
    rows,dev=read(DATA/'train.csv'),read(DATA/'dev.csv')
    sizes=collections.Counter((r['target_fake'],r['source'].lower(),r['generator'].lower()) for r in rows)
    labels=collections.Counter(r['target_fake'] for r in rows)
    domains=collections.Counter(key[0] for key in sizes)
    weights=np.array([np.clip(math.sqrt(labels[r['target_fake']]/domains[r['target_fake']]/sizes[r['target_fake'],r['source'].lower(),r['generator'].lower()]),.5,2.) for r in rows])
    for label in labels:
        mask=np.array([r['target_fake']==label for r in rows])
        weights[mask]*=(len(rows)/(2*labels[label]))/weights[mask].mean()
    write(out/'LOSS_WEIGHTS.json',dict(min=float(weights.min()),max=float(weights.max()),
        policy='All tracks every epoch, inverse-square-root source/generator weights clipped before within-class normalization',
        sources=[dict(label=k[0],source=k[1],generator=k[2],count=n) for k,n in sizes.items()]))
    dataset=TrainAudio(rows,kind,weights)
    sampler=AllTrackBatches(len(rows),config['micro_batch_size'])
    loader=DataLoader(dataset,batch_sampler=sampler,num_workers=config['num_workers'],pin_memory=True,
        persistent_workers=True,prefetch_factor=config['prefetch_factor'],worker_init_fn=worker_init,
        generator=torch.Generator().manual_seed(8181))
    devset=DevAudio(dev,kind)
    devloader=DataLoader(devset,batch_size=config['dev_batch_size'],num_workers=config['num_workers'],
        pin_memory=True,persistent_workers=True,prefetch_factor=2,worker_init_fn=worker_init,
        generator=torch.Generator().manual_seed(9191))
    model=MusicFineTune(config).cuda();opt=optimizer_for(model,config)
    steps_per_epoch=math.ceil(len(sampler.batches())/config['gradient_accumulation'])
    total_updates=steps_per_epoch*config['max_epochs'];warmup=round(steps_per_epoch*config['warmup_epochs'])
    epoch,start_batch,update,bad,best,history=1,0,0,0,None,[]
    partial_loss,partial_seen=0.,0
    if (out/'last.pt').exists():
        state=torch.load(out/'last.pt',map_location='cpu',weights_only=False)
        assert state['config_sha256']==digest
        model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);restore_rng(state['rng'])
        epoch,start_batch,update,bad,best,history=[state[k] for k in ['epoch','next_batch','update','bad_epochs','best','history']]
        partial_loss,partial_seen=state['partial_loss'],state['partial_seen'];del state
    else:
        baseline,baseline_scores=evaluate(model,devloader,dev,report,0)
        write(out/'BASELINE_DEV.json',dict(metrics=baseline,description='Initial pretrained SSL plus existing AASIST head, current numerical pipeline and expanded dev'))
        print(kind,'initial dev EER',baseline['eer'],flush=True)
        random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    stop={'requested':False}
    def request_stop(signum,frame): stop['requested']=True
    signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop)
    def save_last(ep,next_batch,loss_sum,seen):
        atomic_save(out/'last.pt',dict(format=FORMAT,config_sha256=digest,model=cpu_state(model),
            optimizer=opt.state_dict(),rng=rng_state(),epoch=ep,next_batch=next_batch,update=update,
            bad_epochs=bad,best=best,history=history,partial_loss=loss_sum,partial_seen=seen))
    while epoch<=config['max_epochs']:
        if epoch>config['min_epochs'] and bad>=config['patience']: break
        sampler.epoch=epoch;sampler.start_batch=start_batch
        all_batches=sampler.batches()
        model.train();opt.zero_grad(set_to_none=True)
        started=time.monotonic();loss_sum,seen=partial_loss,partial_seen
        group_end=start_batch;group_samples=0
        for batch_index,(x,y,weight) in enumerate(loader,start_batch):
            if batch_index==group_end:
                group_end=min(batch_index+config['gradient_accumulation'],len(all_batches))
                group_samples=sum(len(all_batches[j]) for j in range(batch_index,group_end))
                if update<warmup:
                    ratio=.1+.9*(update+1)/max(1,warmup)
                else:
                    t=min(1.,(update-warmup)/max(1,total_updates-warmup))
                    ratio=config['minimum_lr_ratio']+(1-config['minimum_lr_ratio'])*.5*(1+math.cos(math.pi*t))
                for group in opt.param_groups: group['lr']=group['initial_lr']*ratio
            x=x.cuda(non_blocking=True);y=y.cuda(non_blocking=True);weight=weight.cuda(non_blocking=True).float()
            z=model(x)
            per_example=torch.nn.functional.cross_entropy(z,y,reduction='none',label_smoothing=config['label_smoothing'])
            loss=(per_example*weight).sum()/group_samples
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite fine-tuning loss')
            loss.backward();loss_sum+=float(loss.detach())*group_samples;seen+=len(y)
            if batch_index+1==group_end:
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),config['gradient_clip'],error_if_nonfinite=True)
                opt.step();opt.zero_grad(set_to_none=True);update+=1
                if update%20==0 or batch_index+1==group_end and update==1:
                    report('training',epoch=epoch,batch=batch_index+1,batches=len(all_batches),update=update,
                        train_loss=loss_sum/seen,gradient_norm=float(norm),seen=seen,train_files=len(rows),
                        encoder_top_lr=config['encoder_lr']*ratio,head_lr=config['head_lr']*ratio,
                        peak_cuda_MiB=torch.cuda.max_memory_allocated()/2**20,
                        micro_batch_size=config['micro_batch_size'],effective_batch_size=64,
                        elapsed_epoch_seconds=time.monotonic()-started)
                    print(kind,'epoch',epoch,'batch',batch_index+1,'/',len(all_batches),'loss',round(loss_sum/seen,6),flush=True)
                if update%config['checkpoint_every_updates']==0 or stop['requested']:
                    save_last(epoch,batch_index+1,loss_sum,seen)
                if stop['requested']:
                    report('paused',epoch=epoch,next_batch=batch_index+1,checkpoint='last.pt')
                    return
        assert seen==len(rows),(seen,len(rows))
        result,scores=evaluate(model,devloader,dev,report,epoch)
        improved=best is None or (result['eer'],result['loss'])<(best['dev']['eer'],best['dev']['loss'])
        if improved:
            best=dict(epoch=epoch,dev=result);bad=0
            atomic_save(out/'best.pt',dict(format=FORMAT,kind=kind,config=config,config_sha256=digest,
                epoch=epoch,dev=result,model=cpu_state(model),encoder_finetuned=True))
            with (out/'best_dev_scores.csv').open('w',newline='') as f:
                w=csv.writer(f);w.writerow(['id','target_fake','logit','probability'])
                w.writerows((r['id'],r['target_fake'],float(score),float(expit(score))) for r,score in zip(dev,scores))
        else: bad+=1
        history.append(dict(epoch=epoch,dev=result,train_loss=loss_sum/seen,all_train_files_seen=seen,
            seconds=time.monotonic()-started,update=update,improved=improved,layer_weights=model.head.layer_weights()))
        write(out/'history.json',history)
        print(kind,'EPOCH COMPLETE',epoch,'dev EER',result['eer'],'best',best['epoch'],flush=True)
        save_last(epoch+1,0,0.,0)
        epoch+=1;start_batch=0;partial_loss=0.;partial_seen=0
    assert best is not None
    report('verifying_best_checkpoint',best_epoch=best['epoch'])
    saved=torch.load(out/'best.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(saved['model'],strict=True);del saved
    reproduced,_=evaluate(model,devloader,dev,report,best['epoch'])
    assert abs(reproduced['eer']-best['dev']['eer'])<1e-6
    write(out/'COMPLETE.json',dict(status='trained',kind=kind,completed_utc=now(),epochs=len(history),
        best=best,best_checkpoint=str(out/'best.pt'),best_sha256=sha(out/'best.pt'),
        encoder_finetuned=True,all_12_transformer_layers_finetuned=True,
        checkpoint_reload_dev_eer_verified=True,data_manifest_sha256=config['manifest_sha256'],
        train_files=len(rows),dev_files=len(dev),seed_repetitions=False,
        baseline_dev=json.loads((out/'BASELINE_DEV.json').read_text())['metrics'],
        official_submission_performance_verified=False,zip_created=False))
    report('complete',best_epoch=best['epoch'],best_dev_eer=best['dev']['eer'])
    print(kind,'COMPLETE',best,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kind',choices=['beats'],required=True)
    p.add_argument('command',choices=['probe','train'])
    args=p.parse_args()
    try:
        probe(args.kind) if args.command=='probe' else train(args.kind)
    except Exception:
        out=RUN/args.kind;out.mkdir(parents=True,exist_ok=True)
        write(out/'ERROR.json',dict(at=now(),command=args.command,traceback=traceback.format_exc()))
        write(out/'STATUS.json',dict(stage='failed',kind=args.kind,at=now(),command=args.command))
        raise
