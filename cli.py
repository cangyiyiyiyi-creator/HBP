"""Small runnable synthetic example and strict prepared-input inference."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from pathlib import Path
import argparse
import hashlib
import json
import sys
import numpy as np
import torch
from inputs import KEYS, load, tensors, synthetic

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'hbp_source'))
from model import Model


def identity():
    for row in json.loads((HERE/'SOURCE_IDENTITY.json').read_text())['files']:
        if hashlib.sha256((HERE/row['file']).read_bytes()).hexdigest()!=row['sha256']:
            raise ValueError('Production source changed: '+row['file'])


def configure(seed):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False


def cpu_demo():
    """The production historical operator is callable without the CUDA frontend."""
    configure(3)
    m = Model().double()
    base = torch.full((1,1,6,7),.1,dtype=torch.float64)
    history = torch.linspace(-.1,.5,7*6*7,dtype=torch.float64).reshape(1,7,6,7)
    masks = torch.ones_like(history,dtype=torch.bool)
    masks[...,1::3,1::3]=False
    history = torch.where(masks,history,torch.full_like(history,float('nan')))
    e,d,alpha,beta,den,center=m._historical_initial(base,history,masks)
    n,d=m._advance_history(e,d,e,masks,alpha,beta,den)
    if not torch.isfinite(n).all() or not torch.isfinite(d).all():
        raise ValueError('Nonfinite historical operator')
    if not torch.equal(n[masks],e[masks]) or not torch.equal(d[masks],torch.ones_like(d[masks])):
        raise ValueError('Historical boundary copy failed')
    return dict(mode='cpu_historical_operator',shape=list(n.shape),finite=True,
                historical_boundary_exact=True,trained_accuracy_example=False)


@torch.no_grad()
def infer(input_path, weights_path, output_path):
    if not torch.cuda.is_available():
        raise RuntimeError('The unchanged production frontend requires CUDA')
    output_path=Path(output_path)
    if output_path.exists():raise FileExistsError(output_path)
    configure(3)
    m=Model()
    m.load_state_dict(torch.load(weights_path,map_location='cpu',weights_only=True),strict=True)
    m=m.cuda().eval()
    b=tensors([load(input_path)],'cuda')
    p=m(*(b[k] for k in KEYS))
    if not torch.equal(p[b['keep'].bool()],b['observed'][b['keep'].bool()]):
        raise ValueError('Current boundary copy failed')
    with output_path.open('xb') as f:np.savez_compressed(f,prediction=p[0].cpu().numpy())
    return dict(mode='prepared_raw14_inference',shape=list(p.shape),current_boundary_exact=True)


@torch.no_grad()
def gpu_demo():
    if not torch.cuda.is_available():raise RuntimeError('CUDA required for full production forward')
    configure(3)
    m=Model().cuda().eval()
    d=synthetic()
    d['observed']=np.where(d['keep'].astype(bool),d['observed'],0).astype(np.float32)
    b=tensors([d],'cuda')
    p=m(*(b[k] for k in KEYS))
    if not torch.isfinite(p).all():raise ValueError('Nonfinite output')
    if not torch.equal(p[b['keep'].bool()],b['observed'][b['keep'].bool()]):
        raise ValueError('Current boundary copy failed')
    return dict(mode='cuda_full_production_forward',shape=list(p.shape),finite=True,
                current_boundary_exact=True,random_initialization=True,trained_accuracy_example=False)


def main():
    a=argparse.ArgumentParser(description=__doc__)
    s=a.add_subparsers(dest='command',required=True)
    q=s.add_parser('demo');q.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    q=s.add_parser('make-synthetic');q.add_argument('--output',required=True)
    q=s.add_parser('infer');q.add_argument('--input',required=True);q.add_argument('--weights',required=True);q.add_argument('--output',required=True)
    x=a.parse_args();identity()
    if x.command=='demo':r=cpu_demo() if x.device=='cpu' else gpu_demo()
    elif x.command=='make-synthetic':
        with Path(x.output).open('xb') as f:np.savez_compressed(f,**synthetic())
        r=dict(mode='synthetic_prepared_raw14',output=x.output,no_private_data=True)
    else:r=infer(x.input,x.weights,x.output)
    print(json.dumps(r),flush=True)


if __name__=='__main__':main()
