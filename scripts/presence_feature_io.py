"""Read supplied per-file PANNs features in a stable I/O order."""
import os,io
from pathlib import Path
import numpy as np

def load_feature(row):
    with np.load(io.BytesIO(Path(row['feature_path']).read_bytes()),allow_pickle=False) as f:
        return f['probs'].copy(),f['embedding'].copy(),str(f['pcm_sha256']) if 'pcm_sha256' in f else None

def allocation_order(rows):
    paths=[(str(Path(r['feature_path']).parent),Path(r['feature_path']).name) for r in rows]
    needed={}
    for parent,name in paths:needed.setdefault(parent,set()).add(name)
    inodes={}
    for parent,names in needed.items():
        with os.scandir(parent) as entries:
            for entry in entries:
                if entry.name in names:inodes[(parent,entry.name)]=entry.inode()
        assert all((parent,name) in inodes for name in names),'Missing feature cache'
    return sorted(enumerate(rows),key=lambda item:(paths[item[0]][0],inodes[paths[item[0]]]))
