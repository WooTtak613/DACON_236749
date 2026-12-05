"""Fit PANNs for presence probabilities using frozen Cnn14 features and task labels."""
import os
os.environ['OMP_NUM_THREADS']='8';os.environ['OPENBLAS_NUM_THREADS']='8';os.environ['MKL_NUM_THREADS']='8'
import json,hashlib,time,shutil,pickle
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score,log_loss
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'runs/panns_for_presence'
INPUT=ROOT/'data/presence_features'
SRC=INPUT/'arrays'
BASE=INPUT/'policy_for_routing.json'
import sys
sys.path.insert(0,str(ROOT))
from model.panns_for_routing import PANNsForRouting

def save(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n');t.replace(p)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(8*1024**2):h.update(b)
 return h.hexdigest()
def logit(p):
 q=np.clip(np.asarray(p,dtype=np.float64),1e-6,1-1e-6);return np.log(q)-np.log1p(-q)
def sigmoid(z):return np.exp(-np.logaddexp(0.,-z))
def baseline(p,e):
 c=json.loads(BASE.read_text());z=((e-np.array(c['mean']))/np.array(c['scale']))@np.array(c['coef'])+c['intercept']-c['head_logit_offset']
 return np.stack([np.maximum(p[:,c['voice_indices']].max(1),sigmoid(z)),p[:,c['music_indices']].max(1)],1)
def labels(rows):
 y=np.array([[r.get(k) if r.get(k) is not None else -1 for k in ('voice_present','music_present')] for r in rows],dtype=np.int8)
 for i,r in enumerate(rows):
  if r['corpus']=='MedleySolosDB' and r['voice_present']==1:y[i,1]=0
 return y

def weights(rows,y,j):
 keys=[];reliability=[]
 for r,yy in zip(rows,y[:,j]):
  family=r['family'].split(':')[0] if r['corpus']=='legacy' else r['family'] if r['corpus']=='MedleySolosDB' else 'all'
  keys.append((r['corpus'],int(yy),family,r['source_group']))
  rr=r.get('label_reliability',[1,1])[j]
  if r['corpus']=='MedleySolosDB' and r['voice_present']==1 and j==1:rr=1.
  reliability.append(rr)
 valid=[k for k in keys if k[1]>=0];counts=Counter(valid);ng=Counter(k[:3] for k in counts);nf=Counter(k[:2] for k in ng)
 w=np.array([rel/(counts[k]*ng[k[:3]]*nf[k[:2]]) if k[1]>=0 else 0 for k,rel in zip(keys,reliability)])
 w*=np.count_nonzero(w)/w.sum();return w

def report(rows,y,p):
 result={}
 corpora=['all']+sorted({r['corpus'] for r in rows})
 for c in corpora:
  mask=np.ones(len(rows),bool) if c=='all' else np.array([r['corpus']==c for r in rows]);result[c]={}
  for j,name in enumerate(('voice','music')):
   ix=mask&(y[:,j]>=0);yy=y[ix,j];pp=p[ix,j]
   result[c][name]=dict(n=len(yy),auc=float(roc_auc_score(yy,pp)) if len(np.unique(yy))==2 else None,fpr=float((pp[yy==0]>=.5).mean()) if (yy==0).any() else None,recall=float((pp[yy==1]>=.5).mean()) if (yy==1).any() else None)
 return result

def export(model):
 trees=[]
 for predictors in model._predictors:
  n=predictors[0].nodes
  assert not n['is_categorical'].any()
  trees.append({k:n[k].tolist() for k in ('value','feature_idx','num_threshold','left','right','is_leaf')})
 return dict(initial=float(model._baseline_prediction[0,0]),trees=trees)

def predict_tree(config,x):
 result=np.full(len(x),config['initial'],dtype=np.float64);idx=np.arange(len(x))
 for tree in config['trees']:
  a={k:np.array(v) for k,v in tree.items()};node=np.zeros(len(x),dtype=int)
  for _ in range(32):
   active=~a['is_leaf'][node].astype(bool)
   if not active.any():break
   i=idx[active];n=node[active];left=x[i,a['feature_idx'][n]]<=a['num_threshold'][n];node[i]=np.where(left,a['left'][n],a['right'][n])
  assert a['is_leaf'][node].all();result+=a['value'][node]
 return result

def blend(base,head,alpha,limit):
 z=logit(base)
 return sigmoid(z+alpha*limit*np.tanh((head-z)/limit)) if alpha else np.asarray(base).copy()

def fit(external=None):
 RUN.mkdir(exist_ok=True)
 if (RUN/'SELECTED.json').exists():raise RuntimeError('Frozen selection preserved')
 fitrows=json.loads((INPUT/'FIT_ROWS.json').read_text());rows={s:fitrows[s] for s in ('train','dev')}
 group={}
 for split,rr in rows.items():
  for r in rr:
   for g in r.get('groups',[r['source_group']]):assert group.setdefault(g,split)==split,(g,split)
 data={};excluded={}
 for s in rows:
  data[s]=[np.load(SRC/f'{s}_{k}.npy',mmap_mode='r') for k in ('p','e')]
  assert len(data[s][0])==len(rows[s]);assert np.isfinite(data[s][0]).all() and np.isfinite(data[s][1]).all()
  if external:
   # The old research cache included restricted MUSDB tracks. Do not transfer
   # those to the competition candidate without an applicable public license.
   keep=np.array([r['corpus']!='MUSDB18' or r.get('metadata',{}).get('License','').startswith('CC') for r in rows[s]])
   excluded[s]=[r['id'] for r,k in zip(rows[s],keep) if not k]
   rows[s]=[r for r,k in zip(rows[s],keep) if k]
   data[s]=[np.asarray(a[keep]) for a in data[s]]
   extra=json.loads((external/'FEATURE_ROWS.json').read_text())[s]
   with np.load(external/f'{s}_features.npz') as f:
    data[s]=[np.concatenate([data[s][j],f[k]]) for j,k in enumerate(('p','e'))]
   rows[s]+=extra
 if external:
  groups={}
  for split,rr in rows.items():
   for r in rr:
    for g in r.get('groups',[r['source_group']]):assert groups.setdefault(g,split)==split,(g,split)
  save(RUN/'EXTERNAL_DATA.json',dict(root=str(external),feature_rows_sha256=sha(external/'FEATURE_ROWS.json'),excluded_restricted_rows=excluded))
 save(RUN/'FIT_ROWS.json',rows)
 y={s:labels(rows[s]) for s in rows};b={s:baseline(*data[s]) for s in rows}
 save(RUN/'PROTOCOL.json',dict(name='PANNs for presence probabilities',new_heads=True,seed=42,split='Preserve audited training and development groups; past opened test data remains regression evidence',counts={s:len(rows[s]) for s in rows},label_change='Explicitly monophonic Medley voice is voice=1,music=0; uncertain labels remain masked',feature_source_sha256=sha(INPUT/'FIT_ROWS.json'),baseline_policy_sha256=sha(BASE),backbone=json.loads((INPUT/'FEATURE_BACKBONE.json').read_text()),architecture='Cnn14 tags + 64D train-only PCA embedding + routing logits -> separate histogram gradient boosted heads',routing='Select separately from probability ranking; default gates 0.5; no competition data used'))
 save(RUN/'STATUS.json',dict(stage='fitting_projection'))
 # Equal corpus sample budgets keep repeated language/noise augmentation from dominating PCA.
 rng=np.random.default_rng(42);indices=[]
 for c in sorted({r['corpus'] for r in rows['train']}):
  ix=np.array([i for i,r in enumerate(rows['train']) if r['corpus']==c]);indices.extend(rng.choice(ix,min(4000,len(ix)),replace=False))
 pca=PCA(n_components=64,svd_solver='randomized',random_state=42).fit(np.asarray(data['train'][1][indices],dtype=np.float64))
 projection=dict(mean=pca.mean_.tolist(),components=pca.components_.tolist())
 save(RUN/'projection.json',projection)
 x={s:np.concatenate([logit(data[s][0]),(np.asarray(data[s][1],dtype=np.float64)-pca.mean_)@pca.components_.T,logit(b[s])],axis=1) for s in rows}
 np.savez(RUN/'dev_inputs.npz',features=x['dev'],baseline=b['dev'],labels=y['dev'])
 base_report=report(rows['dev'],y['dev'],b['dev']);save(RUN/'BASELINE_DEV.json',base_report)
 candidates=[];selected=[];output=b['dev'].copy()
 for j,name in enumerate(('voice','music')):
  w=weights(rows['train'],y['train'],j);use=w>0
  model=HistGradientBoostingClassifier(learning_rate=.05,max_leaf_nodes=15,max_depth=6,min_samples_leaf=100,l2_regularization=10.,early_stopping=False,max_iter=100,warm_start=True,random_state=42)
  cohort_masks={c:np.array([r['corpus']==c for r in rows['dev']])&(y['dev'][:,j]>=0) for c in sorted({r['corpus'] for r in rows['dev']})}
  cohort_masks={c:ix for c,ix in cohort_masks.items() if len(np.unique(y['dev'][ix,j]))==2}
  base_aucs={c:roc_auc_score(y['dev'][ix,j],b['dev'][ix,j]) for c,ix in cohort_masks.items()}
  best=dict(objective=0.,alpha=0.,limit=2.,iterations=0,head=None,dev_aucs=base_aucs)
  for iterations in (100,250,400):
   save(RUN/'STATUS.json',dict(stage='fitting_head',component=name,iterations=iterations))
   model.set_params(max_iter=iterations);started=time.monotonic();model.fit(x['train'][use],y['train'][use,j],sample_weight=w[use]);head=model.decision_function(x['dev'])
   config=export(model);check=predict_tree(config,x['dev'][:512]);assert np.max(np.abs(check-head[:512]))<1e-10
   save(RUN/f'{name}_{iterations}.json',config);np.save(RUN/f'{name}_{iterations}_dev_logits.npy',head)
   for alpha in (.25,.5,1.):
    for limit in (1.,2.,4.):
     pred=blend(b['dev'][:,j],head,alpha,limit)
     aucs={c:float(roc_auc_score(y['dev'][ix,j],pred[ix])) for c,ix in cohort_masks.items()}
     gains=np.array([aucs[c]-base_aucs[c] for c in aucs]);valid=y['dev'][:,j]>=0
     pooled=float(roc_auc_score(y['dev'][valid,j],pred[valid])-roc_auc_score(y['dev'][valid,j],b['dev'][valid,j]))
     # Average source improvement with an explicit penalty for the worst source loss.
     objective=float(.5*gains.mean()+.5*pooled+min(0.,gains.min()))
     item=dict(component=name,iterations=iterations,alpha=alpha,limit=limit,objective=objective,pooled_gain=pooled,dev_aucs=aucs)
     candidates.append(item)
     if objective>best['objective']+1e-7:best=dict(item,head=config)
   print(name,iterations,'seconds',round(time.monotonic()-started,1),'best',{k:v for k,v in best.items() if k!='head'},flush=True)
  selected.append(best)
  if best['alpha']:output[:,j]=blend(b['dev'][:,j],np.load(RUN/f'{name}_{best["iterations"]}_dev_logits.npy'),best['alpha'],best['limit'])
 save(RUN/'SEARCH.json',candidates);save(RUN/'SELECTED.json',[{k:v for k,v in s.items() if k!='head'} for s in selected]);np.save(RUN/'dev_candidate.npy',output)
 cfg=dict(version=3,generation='task_20260928',name='PANNs for presence probabilities',baseline_v2=json.loads(BASE.read_text()),projection=projection,heads=selected,voice_threshold=.5,music_threshold=.5,frozen_checkpoint_sha256=json.loads((INPUT/'FEATURE_BACKBONE.json').read_text())['frozen_checkpoint_sha256'],class_labels_sha256=json.loads((INPUT/'FEATURE_BACKBONE.json').read_text())['class_labels_sha256'],preprocessing=dict(window_samples=64600),selection='Train fitted heads; source-balanced dev selection only. Previously opened tests reserved for regression report.')
 save(RUN/'policy_for_presence.json',cfg);save(RUN/'DEV_REPORT.json',report(rows['dev'],y['dev'],output));save(RUN/'STATUS.json',dict(stage='heads_ready',policy_sha256=sha(RUN/'policy_for_presence.json')))
if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser();parser.add_argument('--external',type=Path);parser.add_argument('--run',type=Path,default=RUN);args=parser.parse_args()
 RUN=args.run
 fit(args.external)
