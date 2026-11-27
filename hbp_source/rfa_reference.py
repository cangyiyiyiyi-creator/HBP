"""One mid-solve spatial feature reanalysis with residual reanchoring."""
import torch
from torch import nn
from links_reference import Model as Links, anchor_terms


class Model(Links):
    def __init__(self,control=False,**kwargs):
        if control or any(kwargs.get(k,v)!=v for k,v in [('iterations',32),('width',64),('depth',6)]):
            raise ValueError('RFA requires original width64/depth6 and32 rounds')
        super().__init__(control=False,**kwargs)
        self.reanalysis_first=nn.Conv2d(68,16,3,padding=1,bias=True)
        self.reanalysis_readout=nn.Conv2d(16,64,1,bias=True)
        nn.init.zeros_(self.reanalysis_readout.weight)
        nn.init.zeros_(self.reanalysis_readout.bias)
        self.mode='normal'
        self.diagnostic_sink=None

    def _coefficients(self,base,observed,keep,h):
        source=.25*torch.tanh(self.head_source(h))
        cond=.05+1.95*torch.sigmoid(self.head_cond(h))
        lam=.02+.18*torch.sigmoid(self.head_lam(h))
        masks=[torch.ones_like(cond) for _ in range(4)]
        masks[0][...,:,-1]=0.;masks[1][...,:,0]=0.
        masks[2][...,-1,:]=0.;masks[3][...,0,:]=0.
        shifts=(self._east,self._west,self._south,self._north)
        edges=tuple(.5*(cond+shift(cond))*mask for shift,mask in zip(shifts,masks))
        target=torch.where(keep,observed-base,torch.zeros_like(base))
        drive,degree=anchor_terms(h,cond,target,keep)
        ae,aw,ass,an=edges
        den=lam+ae+aw+ass+an+1.e-6
        den=den+degree
        return source,edges,target,drive,den

    def _block(self,r,coefficients,keep,count):
        source,edges,target,drive,den=coefficients
        for _ in range(count):
            numerator=source
            for weight,shift in zip(edges,(self._east,self._west,self._south,self._north)):
                numerator=numerator+weight*shift(r)
            proposal=(numerator+drive)/den
            r=torch.where(keep,target,proposal)
        return r,proposal

    def _mixed(self,base,observed,keep,h):
        c0=self._coefficients(base,observed,keep,h)
        r,proposal=self._block(c0[2],c0,keep,16)
        defect=torch.where(keep,c0[2]-proposal,torch.zeros_like(base))
        x=torch.cat((h,torch.tanh(r/.25),torch.tanh(defect/.25),keep.to(h.dtype),torch.tanh(base/.25)),1)
        delta=.25*torch.tanh(self.reanalysis_readout(torch.nn.functional.silu(self.reanalysis_first(x))))
        h1=h+delta
        base1=base+1.5*(torch.tanh(self.head_base(h1))-torch.tanh(self.head_base(h)))
        c1=self._coefficients(base1,observed,keep,h1)
        start=torch.where(keep,c1[2],r+(base-base1))
        out,_=self._block(start,c1,keep,16)
        if self.diagnostic_sink is not None:
            self.diagnostic_sink(dict(base0=base,base1=base1,r16=r,start1=start,h_delta=delta,
                defect=defect,physical_before=base+r,physical_after=base1+start))
        return base1+out

    def _solve_transport(self,base,observed,keep,h):
        if self.mode=='off':
            return super()._solve_transport(base,observed,keep,h)
        if self.mode!='normal':
            raise ValueError('Unknown RFA mode')
        pieces=[None]*len(base)
        mixed=[]
        for i in range(len(base)):
            b,o,k,hh=base[i:i+1],observed[i:i+1],keep[i:i+1],h[i:i+1]
            if not bool(k.any()):
                pieces[i]=super()._solve_transport(b,o,k,hh)
            elif bool(k.all()):
                pieces[i]=o
            else:
                mixed.append(i)
        if mixed:
            idx=torch.tensor(mixed,device=h.device)
            pred=self._mixed(base[idx],observed[idx],keep[idx],h[idx])
            for i,value in zip(mixed,pred.split(1)):
                pieces[i]=value
        return torch.cat(pieces)
