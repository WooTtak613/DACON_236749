"""Public, speaker-disjoint speech and singing for separated-voice adaptation."""
import argparse, csv, json, os, shutil
from collections import Counter
from pathlib import Path
import voice_source_io as source
ROOT=source.ROOT
RUN=ROOT/'runs/voice_separation'
DATA=RUN/'data'

def plan():
    existing=json.loads((ROOT/'data/source_mixtures/voices.json').read_text())
    selected=[r for r in existing if r['source']=='CtrSVDD']
    originals=list(csv.DictReader((ROOT/'data/voice_sources/manifests/accepted.csv').open()))
    indexes={}
    for p in (ROOT/'data/voice_sources/sources').glob('flac_T_*.tar.index.json'):
        for e in json.loads(p.read_text()): indexes[e['member']]=dict(e,archive=p.name.removesuffix('.index.json'))
    revision=json.loads((ROOT/'data/voice_sources/sources/jungjee_asvspoof5_repo.json').read_text())['sha']
    for split,count in [('train',2400),('dev',240)]:
        for label in (0,1):
            pool=[dict(r,fake=int(r['voice_fake'])) for r in originals if r['source']=='asvspoof5' and r['split']==split and int(r['voice_fake'])==label and float(r['duration_seconds'])>=4]
            rows=source.balanced(pool,count,['attack','speaker']);assert len(rows)==count
            for r in rows:
                e=indexes[r['member']]
                selected.append(dict(id=r['id'],kind='voice',fake=label,split=split,source='ASVspoof5',vocal_type='speech',speaker=r['speaker'],group=r['source_group'],attack=r['attack'],license=r['license'],source_url=r['source_url'],expected_sha256=r['raw_sha256'],url=f'https://huggingface.co/datasets/jungjee/asvspoof5/resolve/{revision}/{e["archive"]}',range_start=e['offset'],range_size=e['bytes']))
    owners={}
    for r in selected:
        assert owners.setdefault(r['group'],r['split'])==r['split']
    return selected

def acquire():
    DATA.mkdir(parents=True,exist_ok=True)
    planned=plan()
    # Reuse only verified originals; never overwrite original recordings.
    old={r['id']:r for r in json.loads((ROOT/'data/source_mixtures/voices.json').read_text())}
    for r in planned:
        if r['id'] not in old: continue
        prior=old[r['id']];assert source.digest(prior['path'])==prior['sha256']
        p=DATA/'voices'/r['source']/(r['id']+'.flac');p.parent.mkdir(parents=True,exist_ok=True)
        if not p.exists(): shutil.copy2(prior['path'],p)
        source.save(p.with_suffix('.json'),dict(prior,path=str(p)))
    source.DATA=DATA
    rows=source.download_voices(12, planned)
    owners={}
    for r in rows:
        for key in ('group','sha256'):
            assert owners.setdefault((key,r[key]),r['split'])==r['split'],r['id']
    source.save(DATA/'ACQUIRED.json',dict(status='verified',count=len(rows),counts={str(k):v for k,v in Counter((r['split'],r['source'],r['fake']) for r in rows).items()},split='Existing speaker/singer-disjoint train/dev; no eval data',source_policy='ASVspoof5 public pinned mirror; CtrSVDD published m4singer subset only; adapted audio internal only',voices_sha256=source.digest(DATA/'voices.json')))
    for name in ['asvspoof5_LICENSE.txt','asvspoof5_README.txt','license_evidence.json']:
        shutil.copyfile(ROOT/'data/voice_sources/sources'/name,DATA/'sources'/name)
    shutil.copyfile(ROOT/'data/source_mixtures/sources/ctrsvdd_record.json',DATA/'sources/ctrsvdd_record.json')

if __name__=='__main__': acquire()
