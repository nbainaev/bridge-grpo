"""Offline MNIST data; deterministic TRAIN fit/validation split, TEST untouched."""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import json
import numpy as np
import torch
from PIL import Image

ROOT=Path(__file__).resolve().parent
VENDOR=ROOT/'vendor/mnist_sb_light'
SPLIT_SEED=1501

@lru_cache(maxsize=2)
def _raw(split):
    with np.load(VENDOR/'data'/f'mnist_{split}.npz') as data:
        images=data['images'].copy()
        labels=data['labels'].astype(np.int64)
        original=data['original_indices'].copy()
    resized=np.stack([np.asarray(Image.fromarray(im).resize((32,32),Image.Resampling.BILINEAR),dtype=np.float32)/255. for im in images])
    return torch.from_numpy(resized)[:,None],torch.from_numpy(labels),torch.from_numpy(original)

@lru_cache(maxsize=1)
def split_indices():
    with np.load(VENDOR/'data/mnist_train.npz') as data: labels=data['labels']
    rng=np.random.default_rng(SPLIT_SEED);fit=[];val=[]
    for label in range(10):
        rows=np.flatnonzero(labels==label);rng.shuffle(rows)
        nv=int(round(.2*len(rows)))
        val.extend(rows[:nv].tolist());fit.extend(rows[nv:].tolist())
    return {'fit':np.array(sorted(fit),dtype=np.int64),'val':np.array(sorted(val),dtype=np.int64)}

def load_data(split='fit'):
    if split=='test': return _raw('test')
    x,y,index=_raw('train')
    if split=='train': return x,y,index
    rows=torch.from_numpy(split_indices()[split])
    return x[rows],y[rows],index[rows]

def save_split_manifest():
    ids=split_indices()
    obj=dict(seed=SPLIT_SEED,val_fraction=.2,source_split='MNIST TRAIN',
             test_policy='TEST evaluation only; previous scratch test peeks disclosed separately.',
             fit_rows=ids['fit'].tolist(),validation_rows=ids['val'].tolist())
    (ROOT/'configs').mkdir(exist_ok=True)
    (ROOT/'configs/data_split.json').write_text(json.dumps(obj,indent=2))
    return obj
