"""Conditioned resource readout with present utility/service alongside delayed effects."""
import torch
from torch import nn
from .coordination import ResourcePolicy, State, features, prices


def normalized(x,valid):
    v=x.detach().masked_fill(~valid,0.)
    return v/v.abs().amax(1,True).clamp_min(1.e-12)


class AlignedPolicy(ResourcePolicy):
    def __init__(self,width=24):
        super().__init__(width)
        last=nn.Linear(width,3)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.read[-1]=last

    def lift(self,old):
        state=old.state_dict()
        for k in ('read.2.weight','read.2.bias'):
            state[k]=torch.cat((state[k],torch.zeros_like(state[k]).expand(2,*state[k].shape[1:])))
        self.load_state_dict(state)

    def forward(self,f,state=None,*,ablation='full'):
        hidden=None if state is None else state.memory
        previous=torch.zeros_like(f.margin) if state is None else state.request
        now,prior=prices(f,previous)
        active=f.objects
        z=(-f.margin/.01).masked_fill(~active,-torch.inf)
        current=torch.where(active.any(1,True),z,0.).softmax(1)*active
        total=now+prior
        if ablation=='anonymous':
            mask=active/active.to(current).sum(1,True).clamp_min(1)
            total=total.sum(1,True)*mask
            current=mask
        elif ablation not in ('fixed','full','without_current'):
            raise ValueError(ablation)
        price=f.pull(total).masked_fill(~f.valid,0.)
        vec=features(f,price).flatten(0,1)
        h=self.memory(self.encode(vec),hidden)
        a,v,w=self.read(torch.cat((h,vec),1)).view(*price.shape,3).unbind(2)
        with torch.no_grad():
            d=normalized(f.cost_slope,f.valid)
            b=normalized(f.present(current),f.valid)
        if ablation=='fixed':
            a,v,w=0.,.125,.125
        if ablation=='without_current':
            w=0.
        use=(a+v*d-w*b).sigmoid().masked_fill(~f.valid,0.)
        y,factor=f.execute(use)
        req=f.request(factor*use*(-price).relu())
        return y,State(h,req),dict(price=price,use=use,now=now,prior=prior,d=d,b=b,v=v,w=w)
