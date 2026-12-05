"""64600-sample DF-Arena input; deterministic epoch crops, separated-vocal labels."""
import csv, hashlib
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset
N=64600

def waveform(row,offset=0):
    x,sr=sf.read(row['audio_path'],start=offset,frames=N,dtype='float32')
    assert sr==16000 and x.ndim==1 and len(x)>0 and np.isfinite(x).all(),row['id']
    if len(x)<N:x=np.tile(x,(N+len(x)-1)//len(x))[:N]
    return x

class TrainingAudio(Dataset):
    def __init__(self,manifest,seed,epoch,views=1,augment=True,cache=None):
        self.rows=list(csv.DictReader(Path(manifest).open()));self.seed=seed;self.epoch=epoch;self.augment=augment
        # Each speech crop once, each singing crop six times with independent random crops.
        self.entries=[i for i,r in enumerate(self.rows) for _ in range(6 if r['vocal_type']=='singing' else 1)]
        self.labels=[int(self.rows[i]['target_fake']) for i in self.entries]
    def __len__(self):return len(self.entries)
    def __getitem__(self,index):
        row=self.rows[self.entries[index]]
        key=f'{self.seed}/{self.epoch}/{index}'.encode();rng=np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8],'little'))
        offset=int(rng.integers(max(1,int(row['frames'])-N+1))) if self.augment else 0
        x=waveform(row,offset)
        # Codec occurs BEFORE HTDemucs in the cached mix, matching the deployed input path.
        if self.augment:x*=np.float32(10**(rng.uniform(-3,3)/20))
        return torch.from_numpy(x),int(row['target_fake']),index

class EvaluationAudio(Dataset):
    def __init__(self,rows):
        self.rows=rows;self.entries=[]
        # Exact final submission windows, including its end-aligned final crop.
        for i,r in enumerate(rows):
            length=int(r['frames'])
            if length<=N: offsets=[0]
            else:
                last=length-N;offsets=list(range(0,last+1,N))
                if offsets[-1]!=last:offsets.append(last)
            self.entries.extend((i,offset) for offset in offsets)
        self.labels=[int(rows[i]['target_fake']) for i,_ in self.entries]
        self.ids=[rows[i]['id'] for i,_ in self.entries]
    def __len__(self):return len(self.entries)
    def __getitem__(self,index):
        i,offset=self.entries[index]
        return torch.from_numpy(waveform(self.rows[i],offset)),index
