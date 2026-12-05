"""Report the frozen task head on previously opened source regressions."""
import argparse
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from fit_panns_for_presence import ROOT,RUN,INPUT,save,sha,labels,baseline,report
from presence_feature_io import allocation_order,load_feature
from model.panns_for_presence import PANNsForPresence

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,default=RUN);a=parser.parse_args()
    rows=json.loads((INPUT/'FIT_ROWS.json').read_text())
    policy=PANNsForPresence.load(a.run/'policy_for_presence.json')
    fit_path=a.run/'FIT_ROWS.json';used=set()
    if fit_path.exists():
        for rr in json.loads(fit_path.read_text()).values():
            for r in rr:used.update(r.get('groups',[r['source_group']]))
    for split in ('test','regression'):
        rr=rows[split];cache=RUN/(split+'_inputs.npz')
        if cache.exists():
            with np.load(cache) as f:p=f['p'];e=f['e']
        else:
            p=np.empty((len(rr),527),np.float32);e=np.empty((len(rr),2048),np.float32)
            ordered=allocation_order(rr)
            with ThreadPoolExecutor(max_workers=8) as pool:
                for (i,_),(pp,ee,_) in zip(ordered,pool.map(load_feature,[r for _,r in ordered])):p[i]=pp;e[i]=ee
            np.savez(cache,p=p,e=e)
        keep=np.array([not used.intersection(r.get('groups',[r['source_group']])) for r in rr]);removed=int((~keep).sum())
        rr=[r for r,k in zip(rr,keep) if k];p=p[keep];e=e[keep]
        y=labels(rr);b=baseline(p,e);pred=policy.score_pooled(p,e)
        result=dict(role='previously opened regression, not an untouched test',rows=len(rr),
            removed_train_or_dev_group_overlap=removed,
            policy_sha256=sha(a.run/'policy_for_presence.json'),baseline=report(rr,y,b),candidate=report(rr,y,pred))
        save(a.run/(split.upper()+'_REPORT.json'),result)
        print(split,result['baseline']['all'],result['candidate']['all'],flush=True)

if __name__=='__main__':main()
