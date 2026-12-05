"""Render mixed speech/singing with the submission's exact HTDemucs vocal path."""
import argparse, csv, json, shutil, tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import soundfile as sf
import torch, torchaudio
import music_separation_data as base
from prepare_df_arena_separated_voice import RUN, DATA, ROOT
base.RUN=RUN;base.DATA=DATA;base.CACHE=RUN/'separated_audio'
FRAMES=base.FRAMES

@torch.inference_mode()
def separated_vocals(model,wave):
    mono=wave.mean(1);mean=mono.mean(1).view(-1,1,1);std=mono.std(1).view(-1,1,1)
    assert (std>1e-8).all()
    sources=base.apply_model(model,(wave-mean)/std,device='cuda',shifts=0,split=True,overlap=.25,progress=False)
    sources=sources*std[:,None]+mean[:,None]
    voice=sources[:,model.sources.index('vocals')].mean(1)
    audio=torchaudio.functional.resample(voice,44100,16000).cpu().numpy().astype(np.float32)
    assert audio.shape==(len(wave),FRAMES) and np.isfinite(audio).all()
    return audio
base.separate_batch=separated_vocals

def prepare():
    if (DATA/'PLAN.json').exists(): return
    voices=json.loads((DATA/'voices.json').read_text())
    music={s:base.read_csv(base.BASE/f'data/{s}.csv') for s in ('train','dev')}
    owners={}
    for v in voices:
        assert base.sha(v['path'])==v['sha256']
        for k in ('group','sha256'): assert owners.setdefault((k,v[k]),v['split'])==v['split']
    for split,rows in music.items():
        for r in rows:
            for k in ('source_group','audio_sha256'): assert owners.setdefault((k,r[k]),split)==split
    pools={(s,y):[r for r in rows if int(r['target_fake'])==y] for s,rows in music.items() for y in (0,1)}
    plan=[];selected={}
    for v in sorted(voices,key=lambda r:(r['split'],r['id'])):
        for label in (0,1):
            rng=np.random.default_rng(base.seed(f'dfvoice28/{v["id"]}/{label}'))
            pool=pools[v['split'],label];m=pool[int(rng.integers(len(pool)))];selected[m['id']]=m
            plan.append(dict(id=v['id']+f'_music{label}',voice_id=v['id'],music_id=m['id'],split=v['split'],view=label,voice_fake=v['fake'],music_fake=label,vocal_type=v['vocal_type'],voice_gain_db=int(rng.choice([-12,-6,0,6,12,18])),music_offset=int(rng.integers(max(1,int(m['frames'])-FRAMES+1))),crop_seed=base.seed(f'crop28/{v["id"]}/{label}'),codec_kbps=int(rng.choice([64,96,128])) if rng.random()<.25 else 0,frames=FRAMES))
    def verify(r): assert base.sha(r['audio_path'])==r['audio_sha256'],r['id']
    with ThreadPoolExecutor(max_workers=8) as pool: list(pool.map(verify,selected.values()))
    with (DATA/'plan.jsonl').open('w') as f:
        for r in plan: f.write(json.dumps(r)+'\n')
    for s in music: shutil.copyfile(base.BASE/f'data/{s}.csv',DATA/f'{s}.csv')
    base.write(DATA/'PLAN.json',dict(status='source_verified',views=dict(Counter(r['split'] for r in plan)),voices=len(voices),plan_sha256=base.sha(DATA/'plan.jsonl'),official_pipeline_sha256=base.sha(base.BUNDLE/'model/audio_runtime.py'),separator_sha256={str(p):base.sha(p) for p in (base.BUNDLE/'model/htdemucs').rglob('*') if p.is_file()},target='VOICE fake independent of background MUSIC fake',split_policy='speaker/singer and music-source groups disjoint; no evaluation set',selected_music=len(selected)))

def probe():
    base.render_setup();mix=base.Mixer();model=mix.official.load_htdemucs_model().cuda()
    plan=base.read_plan();rows=[next(r for r in plan if (r['music_fake'],r['voice_fake'],r['vocal_type'])==(m,v,t)) for m in (0,1) for v in (0,1) for t in ('speech','singing')]
    with ThreadPoolExecutor(max_workers=8) as pool: wave=torch.stack(list(pool.map(mix,rows)))
    batch=separated_vocals(model,wave);errors=[]
    for i in (0,1):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'input.wav';sf.write(path,wave[i].T.numpy(),44100,subtype='FLOAT')
            expected,_=mix.official.separate_voice_and_music(path,model,torch.device('cuda'))
        err=float(np.sqrt(np.mean((batch[i]-expected)**2))/max(np.sqrt(np.mean(expected**2)),1e-8));assert err<1e-4,err;errors.append(err)
    base.write(DATA/'RENDER_PREFLIGHT.json',dict(status='passed',selected={'batch':8},official_vocals_relative_rmse=errors,probe_views=len(rows)))

def finalize():
    cache={}
    for shard in (0,1):
        folder=RUN/f'render_{shard}';receipt=json.loads((folder/'COMPLETE.json').read_text());assert base.sha(folder/'cache.jsonl')==receipt['manifest_sha256']
        for line in (folder/'cache.jsonl').open():
            r=json.loads(line);assert r['id'] not in cache;cache[r['id']]=r
    plan=base.read_plan();assert set(cache)=={r['id'] for r in plan}
    voices={r['id']:r for r in json.loads((DATA/'voices.json').read_text())}
    manifests=RUN/'manifests';manifests.mkdir(exist_ok=True)
    for split in ('train','dev'):
        rows=[]
        for r in plan:
            if r['split']!=split: continue
            c=cache[r['id']];v=voices[r['voice_id']]
            assert base.sha(c['path'])==c['sha256']
            rows.append(dict(id=r['id'],audio_path=c['path'],audio_sha256=c['sha256'],frames=c['frames'],target_fake=r['voice_fake'],generator=v['attack'],corpus=v['source'],vocal_type=v['vocal_type'],voice_id=v['id'],voice_group=v['group'],music_id=r['music_id'],music_fake=r['music_fake'],voice_gain_db=r['voice_gain_db']))
        with (manifests/f'{split}.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    base.write(DATA/'COMPLETE.json',dict(status='verified',views=len(plan),target='voice_fake',readback_verified=True,plan_sha256=base.sha(DATA/'plan.jsonl'),manifest_sha256={s:base.sha(manifests/f'{s}.csv') for s in ('train','dev')}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','probe','render','finalize']);p.add_argument('--shard',type=int,choices=[0,1]);a=p.parse_args()
    if a.command=='render':base.render(a.shard)
    else:globals()[a.command]()
