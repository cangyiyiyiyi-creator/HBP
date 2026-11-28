"""Validate external prepared covariates; no numerical feature transformation."""
from pathlib import Path
import numpy as np

RAW_KEYS=('xs','xt','xc','extra','extra_climate')
CHANNELS=(8,26,9,3,3)

def load(path):
    with np.load(Path(path),allow_pickle=False) as z:
        if set(z.files)!=set(RAW_KEYS)|{'lat','lon'}:
            raise ValueError('Exactly five prepared covariate groups plus lat/lon are required')
        data={k:z[k].copy() for k in z.files}
    shape=data['xs'].shape[-2:]
    if len(shape)!=2 or min(shape)<40:raise ValueError('Spatial dimensions must be at least 40')
    for key,ch in zip(RAW_KEYS,CHANNELS):
        a=data[key]
        if a.dtype!=np.float32 or a.shape!=(ch,*shape) or not np.isfinite(a).all():
            raise ValueError('Prepared input dtype/shape/finiteness: '+key)
    lat,lon=data['lat'],data['lon']
    if lat.shape!=(shape[0],) or lon.shape!=(shape[1],):raise ValueError('Coordinate shape mismatch')
    if not np.isfinite(lat).all() or not np.isfinite(lon).all():raise ValueError('Coordinates must be finite')
    if not (np.diff(lat)>0).all() or not (np.diff(lon)>0).all():raise ValueError('Coordinates must increase')
    keep=data['xs'][1:2]
    if not np.isin(keep,[0,1]).all() or not keep.any():raise ValueError('Nonempty binary K required')
    return {k:data[k] for k in RAW_KEYS},lat,lon
