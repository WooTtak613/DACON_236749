"""All-track epoch sampling, worker-side codecs/fbanks and track-level dev windows."""
import hashlib
import subprocess
import numpy as np
import soundfile as sf
import torch
import torchaudio
from torch.utils.data import Dataset, Sampler
from music_features import pad_window, starts


def encode_input(x, kind):
    wave=pad_window(torch.from_numpy(np.ascontiguousarray(x,dtype=np.float32)))
    if kind=='mert': return wave
    bank=torchaudio.compliance.kaldi.fbank(wave.unsqueeze(0)*2**15, num_mel_bins=128,
        sample_frequency=16000,frame_length=25,frame_shift=10)
    return (bank-15.41663)/(2*6.55582)


def codec(x, bitrate):
    encoded=subprocess.run(['ffmpeg','-nostdin','-v','error','-threads','1','-f','f32le',
        '-ar','16000','-ac','1','-i','pipe:0','-threads','1','-c:a','libmp3lame',
        '-b:a',f'{bitrate}k','-f','mp3','pipe:1'],input=x.astype('<f4').tobytes(),
        capture_output=True,check=True).stdout
    decoded=subprocess.run(['ffmpeg','-nostdin','-v','error','-threads','1','-i','pipe:0',
        '-threads','1','-f','f32le','-ac','1','-ar','16000','pipe:1'],input=encoded,
        capture_output=True,check=True).stdout
    y=np.frombuffer(decoded,dtype='<f4').copy()
    # Streaming MP3 lacks a seekable gapless header; trim the known LAME/decoder
    # startup delay (1105 samples) rather than introduce label-independent silence.
    if len(y)>=len(x)+1105: y=y[1105:1105+len(x)]
    else: y=y[:len(x)]
    if len(y)<len(x): y=np.pad(y,(0,len(x)-len(y)),mode='edge')
    assert len(y)==len(x) and np.isfinite(y).all()
    return y


class TrainAudio(Dataset):
    def __init__(self, rows, kind, weights, seed=42):
        self.rows,self.kind,self.weights,self.seed=rows,kind,weights,seed

    def __len__(self): return len(self.rows)

    def __getitem__(self, key):
        epoch,index=key
        row=self.rows[index]
        value=f"music_ft/{self.seed}/{epoch}/{row['id']}"
        rng=np.random.default_rng(int.from_bytes(hashlib.sha256(value.encode()).digest()[:8],'little'))
        length=64000 if rng.random()<.25 else 80000
        length=min(length,int(row['frames']))
        offset=int(rng.integers(0,int(row['frames'])-length+1))
        x,sr=sf.read(row['audio_path'],start=offset,frames=length,dtype='float32')
        assert sr==16000 and x.ndim==1 and len(x)==length and np.isfinite(x).all(),row['id']
        if rng.random()<.35:
            x=codec(x,int(rng.choice([64,96,128])))
        x*=np.float32(10**(rng.uniform(-6,6)/20))
        if rng.random()<.15:
            rms=float(np.sqrt(np.mean(x.astype(np.float64)**2)))
            noise=rng.standard_normal(len(x)).astype(np.float32)
            noise*=np.float32(rms/(10**(rng.uniform(30,40)/20)*max(float(np.std(noise)),1e-8)))
            x+=noise
        return encode_input(x,self.kind),int(row['target_fake']),float(self.weights[index])


class AllTrackBatches(Sampler):
    def __init__(self, size, batch_size, seed=42):
        self.size,self.batch_size,self.seed=size,batch_size,seed
        self.epoch,self.start_batch=1,0

    def batches(self):
        order=np.random.default_rng(self.seed+self.epoch).permutation(self.size).tolist()
        groups=[order[i:i+self.batch_size] for i in range(0,self.size,self.batch_size)]
        if len(groups)>1 and len(groups[-1])==1:
            groups[-1].insert(0,groups[-2].pop())
        return groups

    def __iter__(self):
        for group in self.batches()[self.start_batch:]:
            yield [(self.epoch,i) for i in group]

    def __len__(self): return len(self.batches())-self.start_batch


class DevAudio(Dataset):
    def __init__(self,rows,kind):
        self.rows,self.kind=rows,kind
        self.entries=[(i,start) for i,r in enumerate(rows) for start in starts(int(r['frames']))]

    def __len__(self): return len(self.entries)

    def __getitem__(self,index):
        track,start=self.entries[index];r=self.rows[track]
        x,sr=sf.read(r['audio_path'],start=start,frames=80000,dtype='float32')
        assert sr==16000 and x.ndim==1 and len(x)>=64000 and np.isfinite(x).all()
        return encode_input(x,self.kind),track


def worker_init(worker_id):
    torch.set_num_threads(1)
