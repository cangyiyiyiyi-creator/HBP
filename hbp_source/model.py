"""Causal historical observation-boundary masses, current RFA coordinate preserved."""
import math
import torch
from torch import nn
from rfa_reference import Model as RFA


class Model(RFA):
    def __init__(self,control=False,**kwargs):
        super().__init__(control=control,**kwargs)
        self.history_space=nn.Parameter(torch.zeros(7))
        self.history_time=nn.Parameter(torch.zeros(6))
        self.history_gate=nn.Parameter(torch.tensor(-math.log(9.)))
        self._history=None
        self.history_mode='normal'
        self.history_sink=None

    def forward(self,*args):
        if len(args)!=14:return super().forward(*args)
        xt=args[10]
        if xt.ndim!=4 or xt.shape[1]!=26:raise ValueError('HBP requires original xt26')
        if not bool(((xt[:,19:26]==0)|(xt[:,19:26]==1)).all()):raise ValueError('History mask must be binary')
        if self._history is not None:raise RuntimeError('Reentrant HBP forward')
        self._history=(xt[:,12:19],xt[:,19:26].bool())
        try:return super().forward(*args)
        finally:self._history=None

    def _historical_initial(self,base,history,masks):
        safe=torch.where(masks,history,torch.zeros_like(history))
        raw=torch.where(masks,safe-base.detach(),torch.full_like(history,float('inf')))
        ordered=raw.flatten(2).sort(dim=-1).values
        counts=masks.flatten(2).sum(-1)
        indices=((counts-1).clamp_min(0)//2).unsqueeze(-1)
        center=ordered.gather(-1,indices).squeeze(-1)
        center=torch.where(counts>=32,center,torch.zeros_like(center)).detach()[...,None,None]
        boundary=torch.where(masks,safe-base-center,torch.zeros_like(history))
        degree=torch.zeros_like(base)
        ones=torch.ones_like(base)
        for shift in (self._east,self._west,self._south,self._north):degree=degree+shift(ones)
        alpha=(.05+1.95*self.history_space.sigmoid())[None,:,None,None]
        beta=torch.cat((self.history_time.new_zeros(1),.05+.95*self.history_time.sigmoid()))[None,:,None,None]
        den=.05+alpha*degree+beta
        return boundary,masks.to(base.dtype),alpha,beta,den,center

    def _advance_history(self,n,d,boundary,masks,alpha,beta,den):
        mass=torch.cat((n,d),1)
        neighbor=0.
        for shift in (self._east,self._west,self._south,self._north):neighbor=neighbor+shift(mass)
        previous=torch.cat((torch.zeros_like(n[:,:1]),n[:,:-1],torch.zeros_like(d[:,:1]),d[:,:-1]),1)
        result=(torch.cat((alpha,alpha),1)*neighbor+torch.cat((beta,beta),1)*previous)/torch.cat((den,den),1)
        nn,dd=result.split(7,1)
        return torch.where(masks,boundary,nn),torch.where(masks,torch.ones_like(dd),dd)

    def _coupled_block(self,r,n,d,coefficients,keep,base_shift,q,hist,count):
        source,edges,target,drive,den=coefficients
        boundary,masks,alpha,beta,hden=hist
        gamma=.5*self.history_gate.sigmoid()
        for _ in range(count):
            numerator=source
            for weight,shift in zip(edges,(self._east,self._west,self._south,self._north)):
                numerator=numerator+weight*shift(r)
            spatial=(numerator+drive)/den
            support=d[:,-1:]
            mass=n[:,-1:]+support*base_shift
            difference=(spatial-mass/support.clamp_min(1e-6))/.25
            risk=torch.rsqrt(1+difference.square())
            weight=gamma*q*risk
            proposal=spatial+weight*(mass-support*spatial)/(den+weight*support)
            r=torch.where(keep,target,proposal)
            n,d=self._advance_history(n,d,boundary,masks,alpha,beta,hden)
        return r,proposal,n,d

    def _mixed(self,base,observed,keep,h):
        if self.history_mode=='off' or self._history is None:
            return super()._mixed(base,observed,keep,h)
        if self.history_mode!='normal':raise ValueError('Unknown HBP history mode')
        history,masks=self._history
        # RFA batches all mixed samples. Public model has at least one K/sample;
        # all-K samples were removed before _mixed by the parent implementation.
        if len(history)!=len(base):
            eligible=((self._batch_keep.flatten(1).any(1))&(~self._batch_keep.flatten(1).all(1)))
            history,masks=history[eligible],masks[eligible]
        e,d,alpha,beta,hden,center=self._historical_initial(base,history,masks)
        hist=(e,masks,alpha,beta,hden)
        q=1/(1+torch.nn.functional.avg_pool2d(keep.to(base.dtype),3,1,1,count_include_pad=True)*9)
        c0=self._coefficients(base,observed,keep,h)
        r,proposal,n,d=self._coupled_block(c0[2],e,d,c0,keep,torch.zeros_like(base),q,hist,16)
        defect=torch.where(keep,c0[2]-proposal,torch.zeros_like(base))
        x=torch.cat((h,torch.tanh(r/.25),torch.tanh(defect/.25),keep.to(h.dtype),torch.tanh(base/.25)),1)
        delta=.25*torch.tanh(self.reanalysis_readout(torch.nn.functional.silu(self.reanalysis_first(x))))
        h1=h+delta
        base1=base+1.5*(torch.tanh(self.head_base(h1))-torch.tanh(self.head_base(h)))
        c1=self._coefficients(base1,observed,keep,h1)
        start=torch.where(keep,c1[2],r+(base-base1))
        out,_,n,d=self._coupled_block(start,n,d,c1,keep,base-base1,q,hist,16)
        if self.history_sink is not None:
            self.history_sink(dict(n=n,d=d,boundary=e,center=center,current_base_shift=base-base1,gamma=.5*self.history_gate.sigmoid()))
        return base1+out

    def _solve_transport(self,base,observed,keep,h):
        self._batch_keep=keep
        try:return super()._solve_transport(base,observed,keep,h)
        finally:self._batch_keep=None
