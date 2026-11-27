"""Portable HBP training on authorized, fully prepared raw14 cases."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from pathlib import Path
import argparse
import copy
import json
import math
import random
import sys
import numpy as np
import torch
from inputs import KEYS,load,tensors,sha
from cli import Model,configure,identity

REGIONS=('ncp','yrd','yinchuan_helan')


def write_json(path,data):
    tmp=Path(path).with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def save_torch(path,data):
    tmp=Path(path).with_suffix('.tmp')
    torch.save(data,tmp)
    tmp.replace(path)


class Sampler:
    """Same region/case draw order as production; model seed is independent."""
    def __init__(self,rows):
        self.groups=[[r for r in rows if r['region']==rg] for rg in REGIONS]
        if not all(self.groups):raise ValueError('Every training region needs cases')
        self.rng=np.random.default_rng(0)
        self.trace=[]

    def next(self):
        group=self.groups[int(self.rng.integers(3))]
        rows=[group[int(self.rng.integers(len(group)))] for _ in range(4)]
        self.trace.append([r['file'] for r in rows])
        return rows


def make_batch(rows):
    values=[]
    for r in rows:
        if sha(r['file'])!=r['sha256']:raise ValueError('Input hash changed')
        values.append(load(r['file'],supervised=True))
    return tensors(values,'cuda')


def update(model,opt,b):
    model.train()
    opt.zero_grad(set_to_none=True)
    p=model(*(b[k] for k in KEYS))
    loss=model.loss_for_batch(dict(b,pred=p))
    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
    loss.backward()
    grads=[p.grad for p in model.parameters() if p.grad is not None]
    if not grads or not all(torch.isfinite(g).all() for g in grads):
        raise FloatingPointError('Invalid gradient')
    opt.step()
    return float(loss.detach())


@torch.no_grad()
def evaluate(model,rows):
    modes=[(m,m.training) for m in model.modules()]
    model.eval()
    values=[]
    try:
        for r in rows:
            b=make_batch([r])
            p=model(*(b[k] for k in KEYS));q=b['miss'].bool()
            # Production evaluation casts each FP32 operand before subtraction.
            e=(p[q].double()-b['y'][q].double()).abs().cpu().numpy()
            values.append(dict(file=r['file'],mae=float(e.mean())))
    finally:
        for m,mode in modes:m.training=mode
    return float(np.mean([r['mae'] for r in values])),values


def main():
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument('--manifest',required=True);q.add_argument('--output',required=True)
    q.add_argument('--seed',type=int,choices=[0,2,3,4,6],default=3)
    q.add_argument('--steps',type=int,default=7200);q.add_argument('--interval',type=int,default=200)
    q.add_argument('--resume',action='store_true')
    x=q.parse_args();identity()
    if not torch.cuda.is_available():raise RuntimeError('CUDA production frontend required')
    if x.steps<=0 or x.interval<=0 or x.steps%x.interval:
        raise ValueError('Positive steps divisible by validation interval required')
    manifest=Path(x.manifest).resolve();meta=json.loads(manifest.read_text());rows=[]
    for raw in meta['records']:
        r=dict(raw,file=str((manifest.parent/raw['file']).resolve()))
        if r['region'] not in REGIONS:raise ValueError('Unexpected region')
        years={'train':{'2022','2023'},'dev':{'2024'}}
        if r['split'] not in years or r['date'][:4] not in years[r['split']]:
            raise ValueError('Only train2022/23 and development2024 accepted')
        rows.append(r)
    train=[r for r in rows if r['split']=='train'];dev=[r for r in rows if r['split']=='dev']
    if not train or not dev:raise ValueError('Both splits required')
    out=Path(x.output).resolve()
    out.mkdir(parents=True,exist_ok=x.resume)
    configure(x.seed);random.seed(x.seed);np.random.seed(x.seed);torch.cuda.manual_seed_all(x.seed)
    model=Model().cuda()
    opt=torch.optim.Adam(model.parameters(),lr=.001,betas=(.9,.999),eps=1e-8,weight_decay=0)
    sampler=Sampler(train);history=[];start=0
    binding=dict(manifest_sha256=sha(manifest),seed=x.seed,steps=x.steps,interval=x.interval,
                 source_identity_sha256=sha(Path(__file__).parent/'SOURCE_IDENTITY.json'))
    if x.resume:
        # Only resume this locally created optimizer state; weights-only inference
        # uses weights_only=True and accepts no serialized optimizer objects.
        saved=torch.load(out/'latest.pt',map_location='cpu',weights_only=False)
        if saved['binding']!=binding:raise ValueError('Resume identity mismatch')
        model.load_state_dict(saved['model'],strict=True);opt.load_state_dict(saved['optimizer'])
        sampler.rng.bit_generator.state=saved['sampler_rng'];sampler.trace=saved['trace']
        random.setstate(saved['python_rng']);np.random.set_state(saved['numpy_rng'])
        torch.set_rng_state(saved['torch_rng']);torch.cuda.set_rng_state_all(saved['cuda_rng'])
        history=saved['history'];start=saved['step']
    write_json(out/'RUN_CONTRACT.json',dict(binding,train_cases=len(train),dev_cases=len(dev),
        production_recipe=x.steps==7200 and x.interval==200,private_data_export_required=True))
    for step in range(start+1,x.steps+1):
        loss=update(model,opt,make_batch(sampler.next()))
        if step%x.interval:continue
        score,case=evaluate(model,dev)
        name=f'main_{step:04d}.pt'
        save_torch(out/name,{k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
        history.append(dict(step=step,overall=score,checkpoint=name,sha256=sha(out/name)))
        write_json(out/f'main_{step:04d}_metrics.json',case)
        write_json(out/'VALIDATION_HISTORY.json',history)
        if step in (2400,4800,7200) or step==x.steps:
            write_json(out/f'SELECTED_{step}.json',min(history,key=lambda r:(r['overall'],r['step'])))
        save_torch(out/'latest.pt',dict(binding=binding,step=step,
            model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
            optimizer=copy.deepcopy(opt.state_dict()),sampler_rng=sampler.rng.bit_generator.state,
            trace=sampler.trace,history=history,python_rng=random.getstate(),numpy_rng=np.random.get_state(),
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()))
        print(json.dumps(dict(step=step,loss=loss,dev_overall=score)),flush=True)
    write_json(out/'COMPLETION.json',dict(state='COMPLETE',binding=binding,
        selected=min(history,key=lambda r:(r['overall'],r['step'])),full_native_pipeline_reproduced=False))


if __name__=='__main__':main()
