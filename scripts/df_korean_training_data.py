"""Class-balanced 75% Korean / 25% replay with epoch-varying raw voice crops."""
import csv,hashlib,math
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from df_voice_training_data import waveform,N,EvaluationAudio

class TrainingAudio(Dataset):
    def __init__(self,manifest,seed,epoch):
        self.rows=list(csv.DictReader(Path(manifest).open()));self.seed=seed;self.epoch=epoch
    def __len__(self):return len(self.rows)
    def __getitem__(self,item):
        index,draw=item;r=self.rows[index]
        key=f'korean-raw/{self.seed}/{self.epoch}/{draw}/{r["id"]}'.encode()
        rng=np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8],'little'))
        offset=int(rng.integers(max(1,int(r['frames'])-N+1)))
        x=waveform(r,offset)*np.float32(10**(rng.uniform(-3,3)/20))
        return torch.from_numpy(x),int(r['target_fake']),r['corpus']!='KDFC'

class MixedBatches:
    def __init__(self,rows,epoch,batch,steps,seed):
        assert batch%8==0
        self.rows,self.epoch,self.batch,self.steps,self.seed=rows,epoch,batch,steps,seed
        self.batch_size=batch
    def __len__(self):return self.steps
    def __iter__(self):
        groups={}
        for i,r in enumerate(self.rows):groups.setdefault((r['corpus'],int(r['target_fake'])),[]).append(i)
        replay=sorted({r['corpus'] for r in self.rows if r['corpus']!='KDFC'})
        rng=np.random.default_rng(self.seed+self.epoch)
        pools={};positions={}
        # Rotating fixed permutations guarantee broad exposure across epochs.
        for key,indices in groups.items():
            seed=int.from_bytes(hashlib.sha256(f'{self.seed}/{key}'.encode()).digest()[:8],'little')
            pools[key]=np.random.default_rng(seed).permutation(indices)
            per_epoch=(self.batch*3//8*self.steps if key[0]=='KDFC' else self.batch//8*self.steps//len(replay))
            positions[key]=(self.epoch-1)*per_epoch
        def take(key):
            pool=pools[key];i=pool[positions[key]%len(pool)];positions[key]+=1;return int(i)
        for step in range(self.steps):
            batch=[]
            for label in (0,1):
                batch.extend(take(('KDFC',label)) for _ in range(self.batch*3//8))
                for j in range(self.batch//8):
                    corpus=replay[((self.epoch-1)*self.steps*(self.batch//8)+step*(self.batch//8)+j)%len(replay)]
                    batch.append(take((corpus,label)))
            rng.shuffle(batch)
            yield [(i,step*self.batch+j) for j,i in enumerate(batch)]
