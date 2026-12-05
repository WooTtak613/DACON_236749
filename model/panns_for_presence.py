"""PANNs for submitted speech/singing and instrumental presence probabilities."""
import json
from pathlib import Path
import numpy as np
try:
 from .panns_for_routing import PANNsForRouting,score_files
except ImportError:
 from panns_for_routing import PANNsForRouting,score_files

def logit(x):
 q=np.clip(np.asarray(x,dtype=np.float64),1e-6,1-1e-6);return np.log(q)-np.log1p(-q)
def sigmoid(x):return np.exp(-np.logaddexp(0.,-x))

class PANNsForPresence:
 kind='embedding'
 temporal=None
 def __init__(self,config):
  self.config=config
  if config.get('generation')!='task_20260928' or config['version']!=3:raise ValueError('Wrong policy generation')
  # Serialized key retained solely to read the final policy asset.
  self.for_routing=PANNsForRouting(config['baseline_v2'])
  self.mean=np.asarray(config['projection']['mean'],dtype=np.float64)
  self.components=np.asarray(config['projection']['components'],dtype=np.float64)
  if self.mean.shape!=(2048,) or self.components.shape!=(64,2048):raise ValueError('Projection dimensions')
  if not np.isfinite(self.mean).all() or not np.isfinite(self.components).all():raise ValueError('Nonfinite projection')
  self.voice_threshold=float(config['voice_threshold']);self.music_threshold=float(config['music_threshold'])
  if not all(0<v<1 for v in (self.voice_threshold,self.music_threshold)):raise ValueError('Routing thresholds')
  self.heads=[]
  for h in config['heads']:
   h=dict(h)
   if not 0<=h['alpha']<=1 or not 0<h['limit']<=4:raise ValueError('Correction parameters')
   if h['alpha']:
    model=dict(h['head']);trees=[]
    for tree in model['trees']:
     t={k:np.asarray(v) for k,v in tree.items()};n=len(t['value'])
     if any(len(v)!=n for v in t.values()) or not np.isfinite(t['value']).all() or not np.isfinite(t['num_threshold']).all():raise ValueError('Invalid tree')
     if (t['feature_idx']>=593).any() or (t['left']>=n).any() or (t['right']>=n).any():raise ValueError('Invalid tree indices')
     trees.append(t)
    model['trees']=trees;h['head']=model
   self.heads.append(h)
  if len(self.heads)!=2:raise ValueError('Two component heads required')
 @classmethod
 def load(cls,path):return cls(json.loads(Path(path).read_text()))
 @staticmethod
 def tree_predict(model,x):
  result=np.full(len(x),model['initial'],dtype=np.float64);idx=np.arange(len(x))
  for t in model['trees']:
   node=np.zeros(len(x),dtype=np.int64)
   for _ in range(32):
    active=~t['is_leaf'][node].astype(bool)
    if not active.any():break
    i=idx[active];n=node[active];left=x[i,t['feature_idx'][n]]<=t['num_threshold'][n];node[i]=np.where(left,t['left'][n],t['right'][n])
   if not t['is_leaf'][node].all():raise ValueError('Invalid tree traversal')
   result+=t['value'][node]
  return result
 def score_pooled(self,p,e):
  p=np.asarray(p);e=np.asarray(e,dtype=np.float64)
  if p.ndim!=2 or p.shape[1]!=527 or e.shape!=(len(p),2048) or not np.isfinite(p).all() or not np.isfinite(e).all() or np.any((p<0)|(p>1)):raise ValueError('Invalid PANNs features')
  b=self.for_routing;z=((e-b.mean)/b.scale)@b.coef+b.intercept-b.head_logit_offset
  prior=np.stack([np.maximum(p[:,b.voice_indices].max(1),sigmoid(z)),p[:,b.music_indices].max(1)],axis=1)
  x=np.concatenate([logit(p),(e-self.mean)@self.components.T,logit(prior)],axis=1);out=prior.copy()
  for j,h in enumerate(self.heads):
   if h['alpha']:
    raw=self.tree_predict(h['head'],x);z=logit(prior[:,j]);out[:,j]=sigmoid(z+h['alpha']*h['limit']*np.tanh((raw-z)/h['limit']))
  if not np.isfinite(out).all():raise ValueError('Nonfinite probability')
  return out
 def score(self,clipwise,embeddings=None,legacy_mask=None):
  p=np.asarray(clipwise);e=np.asarray(embeddings)
  if p.ndim!=2 or e.ndim!=2 or len(p)==0 or len(p)!=len(e):raise ValueError('One file with aligned windows is required')
  # Float32 mean exactly matches training feature extraction.
  out=self.score_pooled(p.max(0)[None],e.mean(0)[None])[0]
  return float(out[0]),float(out[1])
 def choose_route(self,voice,music):
  if not all(np.isfinite(x) and 0<=x<=1 for x in (voice,music)):raise ValueError('Invalid component probability')
  if voice>=self.voice_threshold and music<self.music_threshold:return 'voice_only'
  if music>=self.music_threshold and voice<self.voice_threshold:return 'music_only'
  return 'mixed'
