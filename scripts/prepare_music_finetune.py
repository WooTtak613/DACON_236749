"""Seal all accepted music and extend the existing grouped train/dev split."""
import collections
import concurrent.futures
import csv
import hashlib
import json
from pathlib import Path
import shutil
from datetime import datetime, timezone
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/music_finetune/data'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def read(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def write(path, value):
    tmp = Path(path).with_suffix('.json.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def verify_audio(row):
    p = Path(row['audio_path'])
    assert sha(p) == row['audio_sha256'], row['id']
    info = sf.info(p)
    assert info.samplerate == 16000 and info.channels == 1
    assert info.frames == int(row['frames']) and info.frames >= 64000, row['id']
    for start in [0, max(0, info.frames-64000)]:
        x, _ = sf.read(p, start=start, frames=64000, dtype='float32')
        assert np.isfinite(x).all(), row['id']
    return p.stat().st_size


def main():
    if OUT.exists():
        raise FileExistsError('Existing data snapshot preserved')
    OUT.mkdir(parents=True)
    prior = ROOT / 'data/music/manifests'
    extra = ROOT / 'data/music_expansion'
    sources = [prior/'accepted.csv', prior/'train.csv', prior/'dev.csv',
               extra/'manifests/accepted.csv', extra/'PARTIAL.json',
               prior/'ATTRIBUTION.csv', extra/'manifests/ATTRIBUTION.csv']
    hashes = {str(p): sha(p) for p in sources}
    receipt = json.loads((extra/'PARTIAL.json').read_text())
    assert hashes[str(extra/'manifests/accepted.csv')] == receipt['manifest_sha256'][str((extra/'manifests/accepted.csv').resolve())]
    old = {r['id']: r for s in ('train', 'dev') for r in read(prior/f'{s}.csv')}
    raw = read(prior/'accepted.csv') + read(extra/'manifests/accepted.csv')
    assert len(raw) == len({r['id'] for r in raw})
    rows = []
    for r in raw:
        prev = old.get(r['id'])
        if prev:
            assert prev['audio_sha256'] == r['output_sha256'] and prev['target_fake'] == r['music_fake']
        rows.append(dict(id=r['id'], audio_path=str(Path(r['audio_path']).resolve()),
            audio_sha256=r['output_sha256'], frames=int(r['output_frames']), sample_rate=16000,
            target_fake=int(r['music_fake']), source=r['source'], generator=r['generator'],
            source_group=r['source_group'], prior_group=prev['source_group'] if prev else '',
            track_group=r.get('track_group') or r['id'], raw_sha256=r.get('raw_sha256') or r.get('sha256',''),
            full_pcm_sha256=r.get('full_pcm_sha256',''), pcm_sha256=r['pcm_sha256'],
            prior_split=prev['split'] if prev else '', collection='existing' if prev else 'expanded',
            license=r.get('license_url') or r.get('output_license_url') or r.get('license_verbatim') or r.get('license_family'),
            source_url=r.get('source_url','')))
    assert len(old) == sum(r['collection']=='existing' for r in rows)
    for field in ['audio_sha256', 'pcm_sha256']:
        assert len({r[field] for r in rows}) == len(rows), 'Exact duplicate '+field
    parent = list(range(len(rows)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    owners = {}
    for i,r in enumerate(rows):
        identities = [('group', r['source_group'].replace('mtg_artist_', 'jamendo_artist_')),
                      ('prior_group',r['prior_group']), ('track',r['track_group']),
                      ('raw',r['raw_sha256']), ('full_pcm',r['full_pcm_sha256'])]
        if r['source'] in ('MTG','JamendoMaxCaps'):
            identities.append(('jamendo_track', r['id'].replace('mtg_track_','').replace('jamendo_','')))
        for kind,value in identities:
            if not value:
                continue
            if (kind,value) in owners:
                parent[find(i)] = find(owners[kind,value])
            else:
                owners[kind,value] = i
    groups = collections.defaultdict(list)
    for i,r in enumerate(rows):
        groups[find(i)].append(r)
    fixed, free = {}, []
    for key, group in groups.items():
        assigned = {r['prior_split'] for r in group if r['prior_split']}
        assert len(assigned) <= 1, ('Prior split conflicts with expanded identity', [r['id'] for r in group])
        if assigned:
            fixed[key] = assigned.pop()
        else:
            free.append(key)
    # Metadata-only allocation; never select a split using model performance.
    strata = lambda r: (r['target_fake'], r['source'].lower(), r['generator'].lower())
    total = collections.Counter(strata(r) for r in rows)
    target = {s:n*.05 for s,n in total.items()}
    label_target = {y: round(sum(r['target_fake']==y for r in rows)*.05) for y in (0,1)}
    observed = collections.Counter(strata(r) for k,g in groups.items() if fixed.get(k)=='dev' for r in g)
    label_seen = collections.Counter(r['target_fake'] for k,g in groups.items() if fixed.get(k)=='dev' for r in g)
    contributions = {k:collections.Counter(strata(r) for r in groups[k]) for k in free}
    rng = np.random.default_rng(42)
    rng.shuffle(free)
    chosen = set()
    def change_cost(k, sign):
        c=contributions[k]
        labels=collections.Counter()
        for s,n in c.items(): labels[s[0]] += n
        delta=sum(20*((label_seen[y]+sign*n-label_target[y])**2-(label_seen[y]-label_target[y])**2)/max(1,label_target[y]) for y,n in labels.items())
        delta += sum(((observed[s]+sign*n-target[s])**2-(observed[s]-target[s])**2)/max(1,target[s]) for s,n in c.items())
        return delta
    for _ in range(4):
        changed=0
        for k in free:
            sign=-1 if k in chosen else 1
            if change_cost(k,sign) < -1e-8:
                chosen.symmetric_difference_update([k]); changed+=1
                for s,n in contributions[k].items():
                    observed[s]+=sign*n; label_seen[s[0]]+=sign*n
        if not changed: break
    for k,g in groups.items():
        split=fixed.get(k, 'dev' if k in chosen else 'train')
        name='ft_group_'+hashlib.sha256('\n'.join(sorted(r['id'] for r in g)).encode()).hexdigest()[:20]
        for r in g:
            r['original_source_group']=r.pop('source_group')
            r['source_group']=name; r['split']=split
            assert not r['prior_split'] or r['prior_split']==split
    for split in ('train','dev'):
        selected=sorted((r for r in rows if r['split']==split),key=lambda r:r['id'])
        with (OUT/f'{split}.csv').open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(selected)
    (OUT/'provenance').mkdir()
    for i,p in enumerate(sources): shutil.copyfile(p,OUT/'provenance'/f'{i}_{p.name}')
    counts={s:dict(total=sum(r['split']==s for r in rows),
        real=sum(r['split']==s and r['target_fake']==0 for r in rows),
        fake=sum(r['split']==s and r['target_fake']==1 for r in rows),
        sources=dict(collections.Counter(r['source'] for r in rows if r['split']==s))) for s in ('train','dev')}
    write(OUT/'STATUS.json',dict(stage='verifying_all_audio',files=len(rows),counts=counts))
    print('Split',json.dumps(counts),flush=True)
    total_bytes=0
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        for i,size in enumerate(pool.map(verify_audio,rows),1):
            total_bytes+=size
            if i%2000==0 or i==len(rows):
                write(OUT/'STATUS.json',dict(stage='verifying_all_audio',verified=i,files=len(rows)))
                print('Verified',i,'/',len(rows),flush=True)
    for p,h in hashes.items(): assert sha(p)==h, 'Source changed during preparation: '+p
    write(OUT/'PREPARED.json',dict(status='verified',created_utc=datetime.now(timezone.utc).isoformat(),
        files=len(rows),counts=counts,audio_bytes=total_bytes,audio_hours=sum(r['frames'] for r in rows)/16000/3600,
        all_accepted_used=True,source_groups_disjoint=True,prior_split_preserved=True,
        exact_audio_sha256_verified=True,headers_and_boundary_samples_verified=True,
        seed=42,eval_set=False,near_duplicate_exhaustive_check=False,
        split_policy='Preserve every old train/dev assignment; link artist/work/track/hash identities, assign new groups near 95/5 by metadata only',
        source_sha256=hashes,manifest_sha256={s:sha(OUT/f'{s}.csv') for s in ('train','dev')}))
    write(OUT/'STATUS.json',dict(stage='complete',files=len(rows)))
    print('DATA READY',len(rows),total_bytes,flush=True)


if __name__=='__main__': main()
