"""Prepared fourteen-group contract; no private filesystem dependencies."""
from pathlib import Path
import hashlib
import numpy as np
import torch

KEYS = ('features','climate_pair','p0','keep','observed','latent','kernel_base',
        'prior_cams','prior_climate','xs','xt','xc','extra','extra_climate')
CHANNELS = (10,2,1,1,1,24,9,1,1,8,26,9,3,3)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path, supervised=False):
    names = KEYS + (('y','miss') if supervised else ())
    with np.load(path, allow_pickle=False) as z:
        d = {k:z[k].copy() for k in names}
    shape = d['keep'].shape[-2:]
    for k,c in zip(KEYS, CHANNELS):
        a = d[k]
        if a.shape != (c,*shape) or a.dtype != np.float32:
            raise ValueError('Expected float32 CHW: '+k)
        if k != 'observed' and not np.isfinite(a).all():
            raise ValueError('Nonfinite input: '+k)
    keep = d['keep'].astype(bool)
    if not ((d['keep']==0)|(d['keep']==1)).all() or not keep.any():
        raise ValueError('Nonempty binary current mask required')
    if not np.isfinite(d['observed'][keep]).all():
        raise ValueError('Current observations must be finite on K')
    if not np.array_equal(d['xs'][1:2],d['keep']):
        raise ValueError('The xs current mask must agree with keep')
    if not ((d['xt'][19:26]==0)|(d['xt'][19:26]==1)).all():
        raise ValueError('Binary historical masks required')
    d['observed'] = np.where(keep,d['observed'],0).astype(np.float32)
    if supervised:
        q = d['miss'].astype(bool)
        if d['y'].shape != keep.shape or q.shape != keep.shape:
            raise ValueError('Target/mask shape mismatch')
        if not ((d['miss']==0)|(d['miss']==1)).all() or not q.any() or (q&keep).any():
            raise ValueError('Nonempty Q disjoint from K required')
        if not np.isfinite(d['y'][q]).all():
            raise ValueError('Finite query labels required')
    return d


def tensors(values, device):
    return {k:torch.from_numpy(np.stack([d[k] for d in values])).to(device,dtype=torch.float32)
            for k in values[0]}


def synthetic(seed=20261117, height=12, width=14):
    """Dummy prepared tensors, not a physical observation or teacher output."""
    g = np.random.default_rng(seed)
    d = {k:g.normal(.1,.05,(c,height,width)).astype(np.float32) for k,c in zip(KEYS,CHANNELS)}
    k = np.zeros((1,height,width),dtype=np.float32)
    k[...,::3,::3] = 1
    d['keep'] = k
    d['xs'][1:2] = k
    d['xt'][19:26] = (g.random((7,height,width))>.35).astype(np.float32)
    d['observed'] = np.where(k.astype(bool),d['observed'],np.float32(np.nan))
    return d
