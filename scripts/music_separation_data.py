"""Group-safe music/voice pairing and resumable official HTDemucs rendering."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import numpy as np
import soundfile as sf
import torch
import torchaudio
from demucs.apply import apply_model
from music_finetune_data import codec

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'runs/music_separation'
DATA=RUN/'data'
CACHE=Path('data/music_separation')
BASE=ROOT/'runs/music_finetune'
BUNDLE=ROOT
FRAMES=192000


def now(): return datetime.now(timezone.utc).isoformat()


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def seed(value): return int.from_bytes(hashlib.sha256(str(value).encode()).digest()[:8],'little')


def read_csv(path): return list(csv.DictReader(Path(path).open()))


def read_plan():
    return [json.loads(line) for line in (DATA/'plan.jsonl').open()]


def audio_path(row):
    return CACHE/row['split']/hashlib.sha256(row['id'].encode()).hexdigest()[:2]/(row['id']+'.wav')


def prepare():
    DATA.mkdir(parents=True,exist_ok=True)
    if (DATA/'PLAN.json').exists(): raise FileExistsError('Existing plan preserved')
    voices=json.loads((ROOT/'data/source_mixtures/voices.json').read_text())
    music={s:read_csv(BASE/f'data/{s}.csv') for s in ('train','dev')}
    owners={}
    def own(identity,split):
        assert owners.setdefault(identity,split)==split,identity
    for v in voices:
        own('voice_group:'+v['group'],v['split']);own('sha:'+v['sha256'],v['split'])
    for split,rows in music.items():
        for r in rows:
            own('music_group:'+r['source_group'],split);own('sha:'+r['audio_sha256'],split)
    inputs=[(v['path'],v['sha256']) for v in voices]
    inputs.extend((r['audio_path'],r['audio_sha256']) for rows in music.values() for r in rows)
    def verify(pair):
        path,expected=pair
        assert sha(path)==expected,path
        info=sf.info(path);assert info.frames>0 and info.samplerate>0,path
    with ThreadPoolExecutor(max_workers=10) as pool:
        for i,_ in enumerate(pool.map(verify,inputs),1):
            if i%5000==0: print('Verified source audio',i,'/',len(inputs),flush=True)
    pools={}
    for split in music:
        for label in (0,1):
            for source in ('ASVspoof5','CtrSVDD'):
                pool=sorted([v for v in voices if (v['split'],v['fake'],v['source'])==(split,label,source)],key=lambda v:v['id'])
                assert pool;pools[split,label,source]=pool
    plan=[]
    for split in ('dev','train'):
        for r in music[split]:
            flip=seed('vocal_type/'+r['id'])%2
            for view in range(4 if split=='dev' else 2):
                vf=view%2
                typ=(view//2) if split=='dev' else (view+flip)%2
                source=('ASVspoof5','CtrSVDD')[typ]
                rng=np.random.default_rng(seed(f'sep27/{r["id"]}/{view}'))
                pool=pools[split,vf,source];v=pool[int(rng.integers(len(pool)))]
                plan.append(dict(id=r['id']+f'_sep{view}',music_id=r['id'],split=split,view=view,
                    voice_id=v['id'],voice_fake=vf,vocal_type=v['vocal_type'],
                    music_fake=int(r['target_fake']),voice_gain_db=int(rng.choice([-18,-12,-6,0,6,12,18])),
                    music_offset=int(rng.integers(max(1,int(r['frames'])-FRAMES+1))),
                    crop_seed=seed(f'voicecrop27/{r["id"]}/{view}'),
                    codec_kbps=int(rng.choice([64,96,128])) if rng.random()<.25 else 0,
                    frames=FRAMES))
    with (DATA/'plan.jsonl').open('x') as f:
        for row in plan: f.write(json.dumps(row)+'\n')
    for split in music: shutil.copyfile(BASE/f'data/{split}.csv',DATA/f'{split}.csv')
    shutil.copyfile(ROOT/'data/source_mixtures/voices.json',DATA/'voices.json')
    write(DATA/'PLAN.json',dict(status='source_verified',created_utc=now(),seed=42,
        music_files=sum(map(len,music.values())),train_music_files=len(music['train']),dev_music_files=len(music['dev']),
        voices=len(voices),views=dict(Counter(r['split'] for r in plan)),plan_sha256=sha(DATA/'plan.jsonl'),
        manifests_sha256={s:sha(DATA/f'{s}.csv') for s in music},voices_sha256=sha(DATA/'voices.json'),
        separator_sha256={str(p):sha(p) for p in (BUNDLE/'model/htdemucs').rglob('*') if p.is_file()},
        official_pipeline_sha256=sha(BUNDLE/'model/audio_runtime.py'),
        split_policy='Preserved source groups and existing voice speaker/singer splits',
        target='Original instrumental music label, independent of voice label',
        clean_music_retained=True,cache=str(CACHE),cache_format='16 kHz mono WAV FLOAT',
        source_hashes_verified=True,official_eval_used=False,
        adapted_audio_distribution='Internal training cache only; never included in submissions',
        license_policy=json.loads((ROOT/'data/source_mixtures/PREPARED.json').read_text())['license_policy']))
    print('PLAN READY',len(plan),'separated views',flush=True)


def official_module():
    spec=importlib.util.spec_from_file_location('separation_official',BUNDLE/'model/audio_runtime.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.HTDEMUCS_DIR=BUNDLE/'model/htdemucs'
    return module


class Mixer:
    def __init__(self):
        self.music={r['id']:r for s in ('train','dev') for r in read_csv(DATA/f'{s}.csv')}
        self.voices={r['id']:r for r in json.loads((DATA/'voices.json').read_text())}
        self.official=official_module()

    def __call__(self,row):
        m=self.music[row['music_id']];v=self.voices[row['voice_id']]
        music,sr=sf.read(m['audio_path'],start=row['music_offset'],frames=FRAMES,dtype='float32')
        assert sr==16000 and music.ndim==1
        music=np.resize(music,FRAMES)
        voice,rate=sf.read(v['path'],dtype='float32',always_2d=True)
        voice=torch.from_numpy(voice.mean(1).copy())
        if rate!=16000: voice=torchaudio.functional.resample(voice,rate,16000)
        voice=voice.numpy();rng=np.random.default_rng(row['crop_seed'])
        offset=int(rng.integers(max(1,len(voice)-FRAMES+1)))
        voice=np.resize(voice[offset:offset+FRAMES],FRAMES)
        mr=float(np.sqrt(np.mean(music.astype(np.float64)**2)));vr=float(np.sqrt(np.mean(voice.astype(np.float64)**2)))
        assert mr>1e-8 and vr>1e-8,(row['id'],mr,vr)
        voice=voice*np.float32(mr/vr*10**(row['voice_gain_db']/20))
        mixture=music+voice
        gain=min(1.,.95/max(float(np.abs(mixture).max()),1e-8));mixture*=np.float32(gain)
        if row['codec_kbps']: mixture=codec(mixture,row['codec_kbps'])
        # The input format is already known. Avoid ffprobe/temp WAV/temporary
        # decoded files; this FFmpeg resampling matches load_track bit-for-bit.
        result=subprocess.run(['ffmpeg','-nostdin','-v','error','-threads','1',
            '-f','f32le','-ar','16000','-ac','1','-i','pipe:0','-threads','1',
            '-f','f32le','-ar','44100','-ac','1','pipe:1'],
            input=mixture.astype('<f4').tobytes(),capture_output=True,check=True)
        wave=torch.from_numpy(np.frombuffer(result.stdout,dtype='<f4').copy()).unsqueeze(0).repeat(2,1)
        assert wave.shape==(2,529200) and torch.isfinite(wave).all()
        return wave


@torch.inference_mode()
def separate_batch(model,wave):
    mono=wave.mean(1);mean=mono.mean(1).view(-1,1,1);std=mono.std(1).view(-1,1,1)
    assert (std>1e-8).all()
    normalized=(wave-mean)/std
    sources=apply_model(model,normalized,device='cuda',shifts=0,split=True,overlap=.25,progress=False)
    sources=sources*std[:,None]+mean[:,None]
    keep=[i for i,name in enumerate(model.sources) if name!='vocals']
    music=sources[:,keep].sum(1).mean(1)
    audio=torchaudio.functional.resample(music,44100,16000).cpu().numpy().astype(np.float32)
    assert audio.shape==(len(wave),FRAMES) and np.isfinite(audio).all()
    return audio


def render_setup():
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.90)


def probe():
    render_setup();mix=Mixer();model=mix.official.load_htdemucs_model().cuda()
    rows=read_plan();chosen=[next(r for r in rows if r['music_fake']==m and r['voice_fake']==v and r['vocal_type']==typ)
                          for m in (0,1) for v in (0,1) for typ in ('speech','singing')]
    with ThreadPoolExecutor(max_workers=8) as pool: wave=torch.stack(list(pool.map(mix,chosen)))
    trials=[]
    for batch in (1,2,4,8,16,32,48):
        x=wave.repeat((max(1,(batch+len(wave)-1)//len(wave)),1,1))[:batch]
        torch.cuda.reset_peak_memory_stats();started=time.monotonic()
        try:
            audio=separate_batch(model,x);torch.cuda.synchronize()
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache();break
        elapsed=time.monotonic()-started
        trials.append(dict(batch=batch,examples_per_second=batch/elapsed,seconds=elapsed,
                           peak_cuda_MiB=torch.cuda.max_memory_allocated()/2**20))
        print('Separation capacity',trials[-1],flush=True)
    selected=max(trials,key=lambda x:x['examples_per_second'])
    batch_audio=separate_batch(model,wave)
    deltas=[]
    for i in range(len(chosen)):
        # Float stereo at 44.1 kHz makes official decoder output identical.
        with tempfile.TemporaryDirectory(prefix='sep27_parity_') as temp:
            path=Path(temp)/'input.wav';sf.write(path,wave[i].T.numpy(),44100,subtype='FLOAT')
            _,reference=mix.official.separate_voice_and_music(path,model,torch.device('cuda'))
        relative=float(np.sqrt(np.mean((batch_audio[i]-reference)**2))/max(np.sqrt(np.mean(reference**2)),1e-8))
        assert relative<1e-4,relative
        deltas.append(relative)
    # Keep actual small data for downstream backward/resume probes; not training caches.
    fixture=RUN/'probe_audio';fixture.mkdir(exist_ok=True)
    for i,row in enumerate(chosen): sf.write(fixture/(row['id']+'.wav'),batch_audio[i],16000,subtype='FLOAT')
    write(fixture/'rows.json',chosen)
    write(DATA/'RENDER_PREFLIGHT.json',dict(status='passed',trials=trials,selected=selected,
        official_separation_relative_rmse=deltas,probe_views=len(chosen),completed_utc=now()))


def render(shard):
    render_setup();plan_info=json.loads((DATA/'PLAN.json').read_text())
    assert sha(DATA/'plan.jsonl')==plan_info['plan_sha256']
    assert sha(BUNDLE/'model/audio_runtime.py')==plan_info['official_pipeline_sha256']
    for p,h in plan_info['separator_sha256'].items(): assert sha(p)==h,p
    preflight=json.loads((DATA/'RENDER_PREFLIGHT.json').read_text());assert preflight['status']=='passed'
    out=RUN/f'render_{shard}';out.mkdir(exist_ok=True)
    lock=(out/'RUN.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (out/'COMPLETE.json').exists(): return
    manifest=out/'cache.jsonl';done={}
    if manifest.exists():
        for line in manifest.read_text().splitlines():
            row=json.loads(line);assert sha(row['path'])==row['sha256'],row['path'];done[row['id']]=row
    all_rows=[r for i,r in enumerate(read_plan()) if i%2==shard]
    pending=[r for r in all_rows if r['id'] not in done]
    mix=Mixer();model=mix.official.load_htdemucs_model().cuda();batch=preflight['selected']['batch']
    started=time.monotonic()
    with ThreadPoolExecutor(max_workers=12) as pool, manifest.open('a') as output:
        # Bound prefetch to two batches; decode the next inputs while CUDA
        # separates the current batch. Never queue the entire audio corpus.
        ready={offset:[pool.submit(mix,row) for row in pending[offset:offset+batch]]
               for offset in (0,batch) if offset<len(pending)}
        for offset in range(0,len(pending),batch):
            batch_started=time.monotonic()
            rows=pending[offset:offset+batch]
            wave=torch.stack([future.result() for future in ready.pop(offset)])
            ahead=offset+2*batch
            if ahead<len(pending):
                ready[ahead]=[pool.submit(mix,row) for row in pending[ahead:ahead+batch]]
            prepared_at=time.monotonic()
            audio=separate_batch(model,wave)
            separated_at=time.monotonic()
            for row,x in zip(rows,audio):
                path=audio_path(row);path.parent.mkdir(parents=True,exist_ok=True)
                temporary=path.with_suffix('.tmp.wav');sf.write(temporary,x,16000,subtype='FLOAT');temporary.replace(path)
                y,sr=sf.read(path,dtype='float32');assert sr==16000 and np.array_equal(x,y)
                receipt=dict(id=row['id'],path=str(path),sha256=sha(path),frames=len(x),
                             rms=float(np.sqrt(np.mean(x.astype(float)**2))))
                output.write(json.dumps(receipt)+'\n');done[row['id']]=receipt
            output.flush()
            write(out/'STATUS.json',dict(stage='rendering',shard=shard,completed=len(done),total=len(all_rows),
                batch_size=batch,updated_utc=now(),elapsed_seconds=time.monotonic()-started,
                input_wait_seconds=prepared_at-batch_started,separation_seconds=separated_at-prepared_at,
                save_seconds=time.monotonic()-separated_at,
                current_examples_per_second=(offset+len(rows))/max(1,time.monotonic()-started)))
            if offset%(batch*25)==0: print('Rendered',shard,len(done),'/',len(all_rows),flush=True)
    assert len(done)==len(all_rows)
    write(out/'COMPLETE.json',dict(status='rendered',count=len(done),manifest_sha256=sha(manifest),
        plan_sha256=plan_info['plan_sha256'],completed_utc=now()))
    write(out/'STATUS.json',dict(stage='complete',completed=len(done),total=len(all_rows),updated_utc=now()))


def finalize():
    lock=(DATA/'FINALIZE.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX)
    if (DATA/'COMPLETE.json').exists(): return
    plan=read_plan();cache={}
    for shard in (0,1):
        out=RUN/f'render_{shard}';receipt=json.loads((out/'COMPLETE.json').read_text())
        assert sha(out/'cache.jsonl')==receipt['manifest_sha256']
        for line in (out/'cache.jsonl').open():
            row=json.loads(line);assert row['id'] not in cache;cache[row['id']]=row
    assert set(cache)=={r['id'] for r in plan}
    # Every emitted FLOAT file was read back bit-for-bit and hashed by its writer.
    write(DATA/'cache_index.json',cache)
    write(DATA/'COMPLETE.json',dict(status='verified',views=len(cache),completed_utc=now(),
        plan_sha256=sha(DATA/'plan.jsonl'),cache_index_sha256=sha(DATA/'cache_index.json'),
        all_original_music_used=True,readback_verified=True,shards=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','probe','render','finalize']);p.add_argument('--shard',type=int,choices=[0,1])
    args=p.parse_args()
    if args.command=='prepare': prepare()
    elif args.command=='probe': probe()
    elif args.command=='render': render(args.shard)
    else: finalize()
