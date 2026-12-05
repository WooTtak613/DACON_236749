"""Two-GPU full DF-Arena separated-voice adaptation; preserve pure-voice original."""
import argparse
import collections
import csv
import fcntl
import itertools
import json
import os
from pathlib import Path
import random
import shutil
import time
import traceback
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed.optim import ZeroRedundancyOptimizer
from torch.utils.data import DataLoader
from df_arena_music import load_model, parameter_groups, RankBatches
from df_voice_training_data import TrainingAudio, EvaluationAudio
from training_state import atomic_save, cpu_state
from training_utils import seed, sha, write, csv_write, now
from dacon236749.training_metrics import BalancedBatches, aggregate_windows, metrics


def should_stop(progress, config):
    if config['max_epochs'] is not None and progress['epoch'] > config['max_epochs']:
        return True
    return (progress['epoch'] > config['min_epochs'] and progress['bad_epochs'] >= config['patience'])


def rng_state():
    # Only the owning GPU: do not create CUDA contexts on the other rank's GPU.
    return dict(python=random.getstate(), numpy=np.random.get_state(),
        torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state())


def restore_rng(state):
    random.setstate(state['python']); np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch']); torch.cuda.set_rng_state(state['cuda'])


def checkpoint(out, model, opt, progress, rank):
    """Commit a complete two-rank checkpoint, then retire this run's old checkpoint."""
    name = f"checkpoint_{progress['epoch']:05d}_{progress['step']:06d}"
    target = out/name
    target.mkdir(exist_ok=True)
    atomic_save(target/f'rank{rank}.pt', dict(optimizer=opt.optim.state_dict(), rng=rng_state()))
    if rank == 0:
        atomic_save(target/'model.pt', cpu_state(model))
        write(target/'progress.json', progress)
    dist.barrier()
    if rank == 0:
        files = {p.name:dict(bytes=p.stat().st_size, sha256=sha(p)) for p in sorted(target.iterdir())}
        write(target/'CHECKPOINT.json', dict(files=files, created_utc=now()))
        pointer = out/'LATEST.json'
        old = json.loads(pointer.read_text())['directory'] if pointer.exists() else None
        write(pointer, dict(directory=name, epoch=progress['epoch'], step=progress['step']))
        if old and old != name:
            assert Path(old).name == old and old.startswith('checkpoint_')
            shutil.rmtree(out/old)
    dist.barrier()


@torch.no_grad()
def evaluate(model, data, config, rank, world, out, epoch):
    model.eval()
    # SyncBN running statistics already agree; no DDP collectives for unequal dev shards.
    sampler = list(range(rank, len(data), world))
    loader = DataLoader(data, sampler=sampler, batch_size=config['micro_batch_size'],
        num_workers=config['num_workers'], pin_memory=True, prefetch_factor=2)
    local = []
    for step, (wave, indices) in enumerate(loader, 1):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(wave.cuda(non_blocking=True)).float()
        assert torch.isfinite(logits).all()
        local.extend(zip(indices.tolist(), (logits[:,0]-logits[:,1]).cpu().tolist()))
        if rank == 0 and (step == 1 or step % 100 == 0):
            write(out/'STATUS.json', dict(status='validating', epoch=epoch, step=step,
                steps=len(loader), updated_utc=now(), pid=os.getpid()))
    gathered = [None]*world
    dist.all_gather_object(gathered, local)
    result, rows = None, None
    if rank == 0:
        values = sorted(itertools.chain.from_iterable(gathered))
        assert [i for i,_ in values] == list(range(len(data)))
        rows = aggregate_windows([data.ids[i] for i,_ in values],
            [data.labels[i] for i,_ in values], [v for _,v in values], collections.Counter(data.ids))
        meta = {r['id']:r for r in data.rows}
        for row in rows:
            row.update(generator=meta[row['id']]['generator'], corpus=meta[row['id']]['corpus'], voice_fake=row.pop('music_fake'))
        result = metrics([dict(r, music_fake=r['voice_fake']) for r in rows])
        result['by_corpus'] = {}
        for corpus in sorted({r['corpus'] for r in rows}):
            subset = [dict(r, music_fake=r['voice_fake']) for r in rows if r['corpus']==corpus]
            result['by_corpus'][corpus] = metrics(subset)
    payload = [result]
    dist.broadcast_object_list(payload, src=0)
    return payload[0], rows


def run(args):
    out = Path(args.run_dir).resolve()
    config = json.loads((out/'config.json').read_text())
    rank, world = int(os.environ['RANK']), int(os.environ['WORLD_SIZE'])
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('nccl')
    assert world == config['world_size'] == 2
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(config['cuda_memory_fraction'])
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    lock = None
    if rank == 0:
        lock = (out/'RUN.lock').open('w')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out/'COMPLETE.json').exists():
            raise RuntimeError('Run is complete; preserve its outputs')
        for path, digest in config['source_sha256'].items():
            assert sha(path) == digest, f'Source changed: {path}'
        for split, digest in config['manifest_sha256'].items():
            assert sha(out/'manifests'/f'{split}.csv') == digest
    dist.barrier()
    if args.probe:
        config['micro_batch_size'] = args.micro_batch
        config['global_batch_size'] = args.micro_batch*world
    seed(config['seed'])
    if rank == 0:
        write(out/'STATUS.json', dict(status='loading_model', probe=args.probe, updated_utc=now()))
    model, official = load_model(config['assets'])
    model.cuda()
    parity = None
    if args.probe:
        audio = TrainingAudio(out/'manifests/train.csv', 42, 1, views=1, augment=False)
        wave = audio[rank][0].cuda()
        official.eval(); model.eval()
        with torch.no_grad():
            expected = official(wave)['logits']
            observed = model(wave.unsqueeze(0))
            parity = float((observed-expected).abs().max())
            assert parity < 1e-5, parity
        del wave, expected, observed
    del official
    # LayerDrop would randomly skip trainable layers and vary the DDP graph.
    model.backbone.ssl_model.config.layerdrop = 0.0
    model.backbone.ssl_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={'use_reentrant':False})
    model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    groups = parameter_groups(model, config['frontend_lr'])
    assert groups[0]['lr'] == groups[1]['lr'] == config['backend_lr'] == 1e-6
    counts = {g['name']:sum(p.numel() for p in g['params']) for g in groups}
    model = DDP(model, device_ids=[int(os.environ['LOCAL_RANK'])],
        gradient_as_bucket_view=True, find_unused_parameters=True, broadcast_buffers=False)
    opt = ZeroRedundancyOptimizer(groups, optimizer_class=torch.optim.AdamW,
        lr=1e-6, weight_decay=config['weight_decay'], foreach=False)
    progress = dict(epoch=1, step=0, optimizer_steps=0, best=None, bad_epochs=0,
        history=[], loss_sum=0., seen=0, config_sha256=sha(out/'config.json'))
    if not args.probe and (out/'LATEST.json').exists():
        directory = out/json.loads((out/'LATEST.json').read_text())['directory']
        progress = json.loads((directory/'progress.json').read_text())
        assert progress['config_sha256'] == sha(out/'config.json')
        receipt = json.loads((directory/'CHECKPOINT.json').read_text())
        for name in (f'rank{rank}.pt', 'model.pt'):
            assert sha(directory/name) == receipt['files'][name]['sha256']
        model.module.load_state_dict(torch.load(directory/'model.pt', map_location='cpu'), strict=True)
        state = torch.load(directory/f'rank{rank}.pt', map_location='cpu')
        opt.optim.load_state_dict(state['optimizer']); restore_rng(state['rng'])
        del state
    else:
        seed(config['seed']+rank)
    if rank == 0 and not args.probe:
        write(out/'EXECUTION_ACTIVE.json', dict(started_utc=now(), pid=os.getpid(),
            config_sha256=sha(out/'config.json'), parameter_counts=counts,
            global_batch_size=config['global_batch_size'], micro_batch_size=config['micro_batch_size'],
            frontend_lr=1e-6, backend_lr=1e-6, max_epochs=config['max_epochs'], patience=config['patience'],
            resume_epoch=progress['epoch'], resume_step=progress['step'], world_size=world,
            precision='BF16 autocast; FP32 weights, gradients and optimizer states'))
    dev = EvaluationAudio(list(csv.DictReader((out/'manifests/dev.csv').open())))
    if not args.probe and not progress['history'] and progress['optimizer_steps']==0:
        baseline, baseline_rows = evaluate(model.module, dev, config, rank, world, out, 0)
        progress['best'] = dict(epoch=0, dev=baseline)
        if rank==0:
            write(out/'baseline.json', baseline)
            csv_write(out/'baseline_dev_scores.csv',baseline_rows)
            atomic_save(out/'best.pt',cpu_state(model.module))
            write(out/'best.json',progress['best'])
    probe_records = []
    for epoch in itertools.count(progress['epoch']):
        if should_stop(progress, config):
            break
        data = TrainingAudio(out/'manifests/train.csv', config['seed'], epoch,
            views=config['train_views'], cache=config['codec_cache'])
        sampler = BalancedBatches(data.labels, config['global_batch_size'], config['seed'])
        sampler.epoch = epoch
        start = progress['step'] if epoch == progress['epoch'] else 0
        loader = DataLoader(data, batch_sampler=RankBatches(sampler, rank, world, start),
            num_workers=config['num_workers'], pin_memory=True,
            prefetch_factor=config['prefetch_factor'],
            generator=torch.Generator().manual_seed(config['seed']+epoch+rank))
        model.train()
        started = time.monotonic()
        # Representative tensors from the feature extractor, final SSL layer and classifier.
        watch_names = ['backbone.ssl_model.feature_extractor.conv_layers.0.conv.weight',
            'backbone.ssl_model.encoder.layers.47.feed_forward.output_dense.weight',
            'backbone.conformer.fc5.weight']
        watched = dict(model.module.named_parameters())
        for step, (wave, labels, _) in enumerate(loader, start+1):
            before = {n:watched[n].detach().clone() for n in watch_names} if args.probe or progress['optimizer_steps']==0 else None
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(wave.cuda(non_blocking=True))
                loss = torch.nn.functional.cross_entropy(logits.float(), 1-labels.cuda(non_blocking=True))
            assert torch.isfinite(loss)
            loss.backward()
            norms = {g['name']:float(torch.nn.utils.clip_grad_norm_(g['params'], 5., error_if_nonfinite=True)) for g in groups}
            opt.step()
            changes = None
            if before is not None:
                changes = {n:float((watched[n].detach()-before[n]).abs().max()) for n in watch_names}
                assert all(v > 0 for v in changes.values()), changes
                del before
            reduced = torch.tensor([float(loss.detach())*len(labels), len(labels)], device='cuda')
            dist.all_reduce(reduced)
            progress['loss_sum'] += float(reduced[0]); progress['seen'] += int(reduced[1])
            progress.update(epoch=epoch, step=step, optimizer_steps=progress['optimizer_steps']+1)
            if args.probe:
                probe_records.append(dict(loss=float(loss.detach()), norms=norms, parameter_deltas=changes))
                if step >= 3:
                    break
            elif rank == 0 and (step == 1 or step % 10 == 0):
                write(out/'STATUS.json', dict(status='training', updated_utc=now(), pid=os.getpid(),
                    epoch=epoch, step=step, steps=len(sampler), optimizer_steps=progress['optimizer_steps'],
                    train_loss=progress['loss_sum']/progress['seen'], frontend_lr=1e-6, backend_lr=1e-6,
                    global_batch_size=config['global_batch_size'], gradient_norms=norms,
                    seconds_per_step=(time.monotonic()-started)/(step-start),
                    max_gpu_allocated_bytes=torch.cuda.max_memory_allocated(), parameter_deltas=changes))
            saved_this_step = not args.probe and (step == 1 or step % config['checkpoint_every_steps'] == 0)
            if saved_this_step:
                checkpoint(out, model.module, opt, progress, rank)
            if not args.probe and (out/'STOP_REQUESTED').exists():
                if not saved_this_step:
                    checkpoint(out, model.module, opt, progress, rank)
                if rank == 0:
                    write(out/'STATUS.json', dict(status='paused', updated_utc=now(), epoch=epoch, step=step))
                dist.destroy_process_group()
                return
        if args.probe:
            local = dict(rank=rank, parity_max_abs_error=parity, steps=probe_records,
                max_allocated_bytes=torch.cuda.max_memory_allocated(),
                max_reserved_bytes=torch.cuda.max_memory_reserved(),
                seconds=time.monotonic()-started, parameter_counts=counts)
            records = [None]*world; dist.all_gather_object(records, local)
            if rank == 0:
                write(out/f'PROBE_batch{args.micro_batch}.json', dict(status='passed', ranks=records,
                    micro_batch_size=args.micro_batch, global_batch_size=args.micro_batch*world,
                    frontend_lr=1e-6, backend_lr=1e-6, probe_weights_discarded=True))
            dist.destroy_process_group()
            return
        result, rows = evaluate(model.module, dev, config, rank, world, out, epoch)
        best = progress['best']
        improved = best is None or (result['eer'],result['loss']) < (best['dev']['eer'],best['dev']['loss'])
        eer_improved = best is None or result['eer'] < best['dev']['eer']
        progress['bad_epochs'] = 0 if eer_improved else progress['bad_epochs']+1
        if improved:
            progress['best'] = dict(epoch=epoch, dev=result)
            if rank == 0:
                atomic_save(out/'best.pt', cpu_state(model.module))
                csv_write(out/'dev_scores.csv', rows)
                write(out/'best.json', progress['best'])
        progress['history'].append(dict(epoch=epoch, dev=result, frontend_lr=1e-6, backend_lr=1e-6,
            train_loss=progress['loss_sum']/progress['seen'], seconds=time.monotonic()-started))
        progress.update(epoch=epoch+1, step=0, loss_sum=0., seen=0)
        if rank == 0:
            write(out/'metrics.json', progress['history'])
        checkpoint(out, model.module, opt, progress, rank)
    model.module.load_state_dict(torch.load(out/'best.pt',map_location='cpu'),strict=True)
    verified, verified_rows = evaluate(model.module, dev, config, rank, world, out, progress['best']['epoch'])
    assert abs(verified['eer']-progress['best']['dev']['eer']) < 1e-12
    if rank==0:
        write(out/'BEST_RELOADED.json',dict(status='passed',dev=verified,checkpoint_sha256=sha(out/'best.pt')))
    if rank == 0:
        result = dict(status='complete', completed_utc=now(), best=progress['best'],
            epochs_run=len(progress['history']), optimizer_steps=progress['optimizer_steps'],
            stopped_by=('max_epochs' if config['max_epochs'] is not None and progress['epoch'] > config['max_epochs'] else 'dev_eer_early_stopping'), max_epochs=config['max_epochs'], test_used=False,
            best_checkpoint='best.pt', best_sha256=sha(out/'best.pt'),
            config_sha256=sha(out/'config.json'), manifest_sha256=config['manifest_sha256'])
        write(out/'COMPLETE.json', result)
        write(out/'STATUS.json', result)
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--micro-batch', type=int, default=2)
    args = parser.parse_args()
    try:
        run(args)
    except BaseException:
        if int(os.environ.get('RANK',0)) == 0:
            error = dict(status='failed', updated_utc=now(), error=traceback.format_exc())
            write(Path(args.run_dir)/(f'PROBE_FAILED_batch{args.micro_batch}.json' if args.probe else 'FAILED.json'), error)
            if not args.probe:
                write(Path(args.run_dir)/'STATUS.json', error)
        raise
