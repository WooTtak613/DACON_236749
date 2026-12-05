"""Sampling and file-level scoring for the music-only AASIST baseline."""
import collections
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import Sampler


class BalancedBatches(Sampler):
    """Shuffle/cycle each class to cover all sources with balanced full batches."""
    def __init__(self, labels, batch_size=24, seed=42):
        if batch_size <= 0 or batch_size % 2:
            raise ValueError('Positive even batch size required')
        self.groups = [torch.tensor([i for i,y in enumerate(labels) if y==c]) for c in [0,1]]
        if any(len(g)==0 for g in self.groups):raise ValueError('Both classes required')
        self.batch_size,self.seed,self.epoch=batch_size,seed,0
        half=batch_size//2
        self.steps=(max(map(len,self.groups))+half-1)//half

    def __len__(self):return self.steps

    def __iter__(self):
        g=torch.Generator().manual_seed(self.seed+self.epoch)
        half=self.batch_size//2;need=self.steps*half;pools=[]
        for indices in self.groups:
            pieces=[];total=0
            while total<need:
                piece=indices[torch.randperm(len(indices),generator=g)]
                pieces.append(piece);total+=len(piece)
            pools.append(torch.cat(pieces)[:need])
        for i in range(0,need,half):
            batch=torch.cat([p[i:i+half] for p in pools])
            yield batch[torch.randperm(self.batch_size,generator=g)].tolist()


def aggregate_windows(ids, labels, margins, expected_counts):
    values, targets = collections.defaultdict(list), {}
    for ident, label, score in zip(ids, labels, margins):
        if ident in targets and targets[ident] != int(label):
            raise ValueError('Inconsistent labels for ' + ident)
        if not np.isfinite(score):
            raise ValueError('Nonfinite score')
        targets[ident] = int(label); values[ident].append(float(score))
    if set(values) != set(expected_counts):
        raise ValueError('Missing or extra evaluation file')
    output = []
    for ident in sorted(values):
        if len(values[ident]) != expected_counts[ident]:
            raise ValueError('Missing/duplicate evaluation window for ' + ident)
        margin = float(np.mean(values[ident]))
        probability = float(np.exp(-np.logaddexp(0., -margin)))
        output.append(dict(id=ident, music_fake=targets[ident], margin=margin,
                           fake_probability=probability, windows=len(values[ident])))
    return output


def metrics(rows):
    y=np.array([r['music_fake'] for r in rows]);s=np.array([r['margin'] for r in rows])
    if set(y.tolist()) != {0,1} or not np.isfinite(s).all():
        raise ValueError('Metrics require both classes and finite margins')
    fpr,tpr,_=roc_curve(y,s,pos_label=1,drop_intermediate=False)
    fnr=1-tpr;i=int(np.argmin(np.abs(fpr-fnr)))
    return dict(files=len(rows),eer=float((fpr[i]+fnr[i])/2),auc=float(roc_auc_score(y,s)),
                loss=float(np.mean(np.logaddexp(0.,s)-y*s)),
                accuracy_at_half=float(np.mean((s>=0)==y)))
