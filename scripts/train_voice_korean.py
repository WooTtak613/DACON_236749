"""Continue Korean adaptation with expanded dev and doubled epoch sampling."""
import argparse,csv,fcntl,itertools,json,math,os,time,traceback
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed.optim import ZeroRedundancyOptimizer
from torch.utils.data import DataLoader
from df_arena_music import load_model,RankBatches
from df_korean_training_data import TrainingAudio,EvaluationAudio,MixedBatches
from train_df_arena_separated_voice import evaluate,checkpoint,restore_rng
from training_state import cpu_state,atomic_save
from training_utils import seed,sha,write,csv_write,now

def select(candidate,baseline):
    a=candidate['by_corpus'];b=baseline['by_corpus']
    others=[k for k in a if k!='KDFC']
    macro=float(np.mean([a[k]['eer'] for k in others]))
    old=float(np.mean([b[k]['eer'] for k in others]))
    return dict(korean_eer=a['KDFC']['eer'],non_korean_macro_eer=macro,
        non_korean_macro_delta=macro-old,
        per_corpus_delta={k:a[k]['eer']-b[k]['eer'] for k in others})

def accepted(report,config):
    rule=config['selection']
    return (report['non_korean_macro_delta']<=rule['non_korean_macro_max_increase']+1e-12
        and all(v<=rule['per_non_korean_corpus_max_increase']+1e-12 for v in report['per_corpus_delta'].values()))

def run(args):
    out=Path(args.run_dir).resolve();c=json.loads((out/'config.json').read_text())
    rank,world=int(os.environ['RANK']),int(os.environ['WORLD_SIZE'])
    local=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(local)
    dist.init_process_group('nccl',device_id=torch.device('cuda',local));assert world==2
    torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(c['cuda_memory_fraction'])
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=False
    lock=None
    if rank==0:
        lock=(out/'RUN.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not (out/'COMPLETE.json').exists(),'Preserve completed run'
        assert not (out/'STOP_REQUESTED').exists(),'Explicit stop must be respected'
        for f,h in c['source_sha256'].items():assert sha(f)==h,f
        for split,h in c['manifest_sha256'].items():assert sha(out/'manifests'/f'{split}.csv')==h
        assert sha(Path(c['assets'])/'pytorch_model.bin')==c['original_model_sha256']
        write(out/'STATUS.json',dict(status='loading_models',probe=args.probe,updated_utc=now()))
    dist.barrier();seed(c['seed'])
    if args.probe:
        c['micro_batch_size']=args.micro_batch;c['global_batch_size']=2*args.micro_batch
    model,official=load_model(c['assets']);model.cuda()
    parity=None
    if args.probe:
        audio=TrainingAudio(out/'manifests/train.csv',42,1)[(rank,rank)][0].cuda()
        official.eval();model.eval()
        with torch.no_grad():
            parity=float((official(audio)['logits']-model(audio.unsqueeze(0))).abs().max())
            assert parity<1e-5,parity
        del audio
    del official
    teacher,teacher_wrapper=load_model(c['assets']);teacher.cuda().eval().requires_grad_(False);del teacher_wrapper
    last=48-c['train_last_ssl_layers']
    for name,p in model.named_parameters():
        if name.startswith('backbone.ssl_model.'):
            prefix='backbone.ssl_model.encoder.layers.'
            p.requires_grad_(name.startswith(prefix) and int(name[len(prefix):].split('.')[0])>=last)
    ssl=model.backbone.ssl_model
    ssl.feature_extractor._requires_grad=False
    ssl.config.layerdrop=0.;ssl.config.apply_spec_augment=False
    ssl.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    groups=[dict(params=[p for n,p in model.named_parameters() if p.requires_grad and n.startswith('backbone.ssl_model.')],lr=c['frontend_lr'],name='frontend'),
            dict(params=[p for n,p in model.named_parameters() if p.requires_grad and not n.startswith('backbone.ssl_model.')],lr=c['backend_lr'],name='backend')]
    frozen_names=[n for n,p in model.named_parameters() if not p.requires_grad]
    counts={g['name']:sum(p.numel() for p in g['params']) for g in groups}
    counts['frozen']=sum(p.numel() for p in model.parameters() if not p.requires_grad)
    model=DDP(model,device_ids=[local],gradient_as_bucket_view=True,find_unused_parameters=True,broadcast_buffers=False)
    opt=ZeroRedundancyOptimizer(groups,optimizer_class=torch.optim.AdamW,lr=c['backend_lr'],weight_decay=c['weight_decay'],foreach=False)
    progress=dict(epoch=1,step=0,optimizer_steps=0,best=None,bad_epochs=0,history=[],loss_sum=0.,seen=0,config_sha256=sha(out/'config.json'))
    migrating=not args.probe and not (out/'LATEST.json').exists()
    if not args.probe:
        cp=Path(c['resume_from']) if migrating else out/json.loads((out/'LATEST.json').read_text())['directory']
        progress=json.loads((cp/'progress.json').read_text())
        assert progress['config_sha256']==(c['parent_config_sha256'] if migrating else sha(out/'config.json'))
        receipt=json.loads((cp/'CHECKPOINT.json').read_text())
        for name in ('model.pt',f'rank{rank}.pt'):assert sha(cp/name)==receipt['files'][name]['sha256']
        model.module.load_state_dict(torch.load(cp/'model.pt',map_location='cpu',weights_only=True),strict=True)
        state=torch.load(cp/f'rank{rank}.pt',map_location='cpu',weights_only=False)
        opt.optim.load_state_dict(state['optimizer']);restore_rng(state['rng']);del state
        if migrating:
            progress.update(config_sha256=sha(out/'config.json'),history=[],best=None,bad_epochs=0,loss_sum=0.,seen=0)
            if rank==0:write(out/'RESUMED_FROM.json',dict(checkpoint=str(cp),epoch=progress['epoch'],step=progress['step'],optimizer_steps=progress['optimizer_steps'],optimizer_and_rng_restored=True,
                parent_config_sha256=c['parent_config_sha256'],new_config_sha256=sha(out/'config.json'),old_metrics_not_compared_to_new_dev=True))
    else:seed(c['seed']+rank)
    if rank==0 and not args.probe:
        write(out/'EXECUTION_ACTIVE.json',dict(started_utc=now(),pid=os.getpid(),parameter_counts=counts,
            frozen_ssl_layers=list(range(last)),trainable_ssl_layers=list(range(last,48)),config=c,
            teacher='Original DF-Arena; no gradients; distillation on replay only',batchnorm_statistics='frozen'))
    dev=EvaluationAudio(list(csv.DictReader((out/'manifests/dev.csv').open())))
    if not args.probe:
        if not (out/'baseline.json').exists():
            baseline,rows=evaluate(teacher,dev,c,rank,world,out,0)
            progress['best']=dict(epoch=0,dev=baseline,selection=select(baseline,baseline))
            if rank==0:
                write(out/'baseline.json',baseline);csv_write(out/'baseline_dev_scores.csv',rows)
                atomic_save(out/'best.pt',cpu_state(teacher));write(out/'best.json',progress['best'])
            dist.barrier()
        else:
            baseline=json.loads((out/'baseline.json').read_text())
            if progress['best'] is None:progress['best']=json.loads((out/'best.json').read_text())
        if migrating:
            # Compare the prior selected best on the SAME expanded dev, then
            # restore the interrupted training state with its optimizer intact.
            model.module.load_state_dict(torch.load(c['parent_best_checkpoint'],map_location='cpu',weights_only=True),strict=True)
            previous,rows=evaluate(model.module,dev,c,rank,world,out,c['parent_best_epoch'])
            report=select(previous,baseline)
            if accepted(report,c) and (report['korean_eer'],previous['by_corpus']['KDFC']['loss']) < (baseline['by_corpus']['KDFC']['eer'],baseline['by_corpus']['KDFC']['loss']):
                progress['best']=dict(epoch=c['parent_best_epoch'],dev=previous,selection=report,origin='previous_stage_revalidated')
                if rank==0:
                    atomic_save(out/'best.pt',cpu_state(model.module));write(out/'best.json',progress['best']);csv_write(out/'dev_scores.csv',rows)
            if rank==0:write(out/'PREVIOUS_BEST_REVALIDATED.json',dict(dev=previous,selection=report,eligible=accepted(report,c),selected_epoch=progress['best']['epoch']))
            model.module.load_state_dict(torch.load(cp/'model.pt',map_location='cpu',weights_only=True),strict=True)
            dist.barrier()
    stop_reason='user_stop';records=[];deadline_hit=False
    for epoch in itertools.count(progress['epoch']):
        stop_flag=[(out/'STOP_REQUESTED').exists() if rank==0 else None]
        dist.broadcast_object_list(stop_flag,src=0)
        if stop_flag[0]:break
        data=TrainingAudio(out/'manifests/train.csv',c['seed'],epoch)
        sampler=MixedBatches(data.rows,epoch,c['global_batch_size'],c['steps_per_epoch'],c['seed'])
        start=progress['step'] if epoch==progress['epoch'] else 0
        loader=DataLoader(data,batch_sampler=RankBatches(sampler,rank,world,start),num_workers=c['num_workers'],
            pin_memory=True,prefetch_factor=2,generator=torch.Generator().manual_seed(c['seed']+epoch+rank))
        model.train()
        # Frozen feature computation is deterministic; only the final SSL layers train.
        model.module.backbone.ssl_model.eval()
        for layer in model.module.backbone.ssl_model.encoder.layers[last:]:layer.train()
        for layer in model.modules():
            if isinstance(layer,torch.nn.modules.batchnorm._BatchNorm):layer.eval()
        started=time.monotonic()
        watch_names=['backbone.ssl_model.feature_extractor.conv_layers.0.conv.weight',
                     'backbone.ssl_model.encoder.layers.47.feed_forward.output_dense.weight','backbone.conformer.fc5.weight']
        params=dict(model.module.named_parameters())
        for step,(wave,labels,replay) in enumerate(loader,start+1):
            before={n:params[n].detach().clone() for n in watch_names} if args.probe or progress['optimizer_steps']==0 else None
            warm=min(1.,(progress['optimizer_steps']+1)/c['warmup_steps'])
            for g in opt.param_groups:g['lr']=c[g['name']+'_lr']*warm
            wave=wave.cuda(non_blocking=True);labels=labels.cuda(non_blocking=True);replay=replay.cuda(non_blocking=True)
            # Some local DDP shards can have no replay after global shuffling.
            teacher_logits=None
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                if replay.any():teacher_logits=teacher(wave[replay]).float()
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(wave).float()
            ce=F.cross_entropy(logits,1-labels)
            kd=logits.sum()*0.
            if teacher_logits is not None:
                t=c['distillation_temperature']
                kd=F.kl_div(F.log_softmax(logits[replay]/t,dim=-1),F.softmax(teacher_logits/t,dim=-1),reduction='sum')*t*t/len(labels)
            loss=ce+c['replay_teacher_weight']*kd
            assert torch.isfinite(loss)
            loss.backward()
            norm=float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],5.,error_if_nonfinite=True))
            opt.step()
            del teacher_logits
            changes=None
            if before is not None:
                changes={n:float((params[n].detach()-before[n]).abs().max()) for n in watch_names}
                assert changes[watch_names[0]]==0 and all(changes[n]>0 for n in watch_names[1:]),changes
                del before
            control=torch.tensor([float(loss.detach())*len(labels),len(labels),int((out/'STOP_REQUESTED').exists())],device='cuda')
            dist.all_reduce(control)
            progress.update(epoch=epoch,step=step,optimizer_steps=progress['optimizer_steps']+1)
            progress['loss_sum']+=float(control[0]);progress['seen']+=int(control[1])
            if rank==0 and (step==1 or step%10==0):
                write(out/'STATUS.json',dict(status='probe' if args.probe else 'training',updated_utc=now(),epoch=epoch,step=step,steps=len(sampler),
                    optimizer_steps=progress['optimizer_steps'],train_loss=progress['loss_sum']/progress['seen'],ce=float(ce.detach()),kd=float(kd.detach()),
                    gradient_norm=norm,seconds_per_step=(time.monotonic()-started)/(step-start),learning_rates={g['name']:g['lr'] for g in opt.param_groups},
                    max_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),parameter_deltas=changes))
            if args.probe:
                records.append(dict(loss=float(loss.detach()),ce=float(ce.detach()),kd=float(kd.detach()),parameter_deltas=changes))
                if step>=3:break
            elif step%c['checkpoint_every_steps']==0:checkpoint(out,model.module,opt,progress,rank)
            if not args.probe and control[2]>0:
                deadline_hit=True;stop_reason='user_stop'
                if step%c['checkpoint_every_steps']!=0:checkpoint(out,model.module,opt,progress,rank)
                break
        if args.probe:
            report=dict(rank=rank,parity_max_abs_error=parity,steps=records,parameter_counts=counts,
                max_allocated_bytes=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-started)
            gathered=[None]*world;dist.all_gather_object(gathered,report)
            if rank==0:write(out/f'PROBE_batch{args.micro_batch}.json',dict(status='passed',ranks=gathered,probe_weights_discarded=True))
            dist.destroy_process_group();return
        if deadline_hit:break
        result,rows=evaluate(model.module,dev,c,rank,world,out,epoch)
        report=select(result,baseline);eligible=accepted(report,c)
        old=progress['best'];key=(report['korean_eer'],result['by_corpus']['KDFC']['loss'])
        oldkey=(old['selection']['korean_eer'],old['dev']['by_corpus']['KDFC']['loss'])
        improved=eligible and key<oldkey
        progress['bad_epochs']=0 if improved else progress['bad_epochs']+1
        if improved:
            progress['best']=dict(epoch=epoch,dev=result,selection=report)
            if rank==0:
                atomic_save(out/'best.pt',cpu_state(model.module));write(out/'best.json',progress['best']);csv_write(out/'dev_scores.csv',rows)
        progress['history'].append(dict(epoch=epoch,dev=result,selection=report,eligible=eligible,improved=improved,
            seconds=time.monotonic()-started,partial_epoch=deadline_hit,steps_completed=progress['step']))
        progress.update(epoch=epoch+1,step=0,loss_sum=0.,seen=0)
        if rank==0:write(out/'metrics.json',progress['history'])
        checkpoint(out,model.module,opt,progress,rank)
        if deadline_hit:break
    # Final validation uses the saved best, never the last training state.
    dist.barrier();model.module.load_state_dict(torch.load(out/'best.pt',map_location='cpu',weights_only=True),strict=True)
    params=dict(model.module.named_parameters());original=dict(teacher.named_parameters())
    assert all(torch.equal(params[n],original[n]) for n in frozen_names)
    original_buffers=dict(teacher.named_buffers())
    assert all(torch.equal(v,original_buffers[n]) for n,v in model.module.named_buffers())
    final,rows=evaluate(model.module,dev,c,rank,world,out,progress['best']['epoch'])
    for corpus,m in final['by_corpus'].items():assert abs(m['eer']-progress['best']['dev']['by_corpus'][corpus]['eer'])<1e-12
    if rank==0:
        h=sha(out/'best.pt')
        assert sha(Path(c['assets'])/'pytorch_model.bin')==c['original_model_sha256']
        record=dict(status='complete',completed_utc=now(),stopped_by=stop_reason,best=progress['best'],
            best_checkpoint='best.pt',best_sha256=h,epochs_run=len(progress['history']),optimizer_steps=progress['optimizer_steps'],
            frozen_parameters_unchanged=True,batchnorm_statistics_unchanged=True,original_checkpoint_unchanged=True,
            original_fallback_selected=progress['best']['epoch']==0,manual_stop=True,
            submission_updated=False,official_evaluation_verified=False)
        write(out/'BEST_RELOADED.json',dict(status='passed',dev=final,checkpoint_sha256=h))
        csv_write(out/'selected_dev_scores.csv',rows)
        write(out/'SELECTED_MODEL.json',record);write(out/'COMPLETE.json',record);write(out/'STATUS.json',record)
    dist.destroy_process_group()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run-dir',required=True);p.add_argument('--probe',action='store_true');p.add_argument('--micro-batch',type=int,default=16);a=p.parse_args()
    try:run(a)
    except BaseException:
        if int(os.environ.get('RANK','0'))==0:
            write(Path(a.run_dir)/'FAILURE.json',dict(status='failed',updated_utc=now(),error=traceback.format_exc()))
        raise
