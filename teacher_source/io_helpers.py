from pathlib import Path
import json, hashlib, random, pickle
import numpy as np
import torch

P=Path(__file__).resolve().parent
KEYS=('features','climate_pair','p0','keep','observed','latent','kernel_base','prior_cams','prior_climate','xs','xt','xc','extra','extra_climate')
CHANNELS=(10,2,1,1,1,24,9,1,1,8,26,9,3,3)
RAW_KEYS=KEYS[9:]

def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def resolve(p):
    result=(P/p).resolve();result.relative_to(P.resolve());return result
def check(a):
    p=resolve(a['path']);assert p.is_file() and p.stat().st_size==a['bytes'] and sha(p)==a['sha256'],a['path']
def setup():
    assert torch.cuda.is_available();torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
def state_digest(model):
    h=hashlib.sha256()
    for k,v in sorted(model.state_dict().items()):h.update(str((k,tuple(v.shape),str(v.dtype))).encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def rng_digest():
    return hashlib.sha256(pickle.dumps((random.getstate(),np.random.get_state(),torch.get_rng_state().numpy(),[v.cpu().numpy() for v in torch.cuda.get_rng_state_all()]))).hexdigest()
def raw_input(case):
    check(case['input'])
    with np.load(resolve(case['input']['path']),allow_pickle=False) as z:
        assert set(z.files)==set(RAW_KEYS)|{'lat','lon'}
        raw={k:z[k].copy() for k in RAW_KEYS};lat=z['lat'].copy();lon=z['lon'].copy()
    shape=raw['xs'].shape[-2:]
    for k,ch in zip(RAW_KEYS,CHANNELS[9:]):
        assert raw[k].shape==(ch,*shape) and raw[k].dtype==np.float32 and np.isfinite(raw[k]).all()
    assert lat.shape==(shape[0],) and lon.shape==(shape[1],) and np.isfinite(lat).all() and np.isfinite(lon).all()
    assert (np.diff(lat)>0).all() and (np.diff(lon)>0).all()
    return raw,lat,lon
def delivery(result):
    result={k:result[k].astype('float32') for k in KEYS}
    result['observed']=np.where(result['keep'].astype(bool),result['observed'],0).astype('float32')
    for k,ch in zip(KEYS,CHANNELS):
        assert result[k].shape==(ch,*result['keep'].shape[-2:]) and result[k].dtype==np.float32 and np.isfinite(result[k]).all()
    return result
