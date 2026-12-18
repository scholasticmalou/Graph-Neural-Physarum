"""Finite-budget resource coordination. No task identifiers or domain-specific heads."""
from dataclasses import dataclass
from typing import Callable

import torch
from torch import Tensor, nn


@dataclass
class Frame:
    # One row per configuration; resources and objects need not be aligned.
    valid: Tensor
    objects: Tensor
    stock: Tensor
    local: Tensor       # five intrinsic signals: strength, load, output, retention, externality
    margin: Tensor
    unit: Tensor        # positive scale for relative relief
    deficit: Tensor     # nonnegative native service shortfall
    utility: Tensor     # graph level
    probe: Tensor       # proposed displacement in resource coordinates
    response: Tensor    # corresponding change in object margins
    pull: Callable[[Tensor],Tensor]       # matched object -> resource
    locate: Callable[[Tensor],tuple]     # incidence and local margin
    request: Callable[[Tensor],Tensor]    # willingness -> objects limiting the action
    execute: Callable[[Tensor],tuple]     # acceptance -> (new resources, common factor)


@dataclass
class State:
    memory: Tensor
    request: Tensor


def sat(x,scale):
    return x*torch.rsqrt(x.square()+scale*scale)


def prices(frame,previous):
    m,z,mask=frame.margin,frame.response,frame.objects
    # A padded all-invalid row means there is no service requirement.
    post=(-(m+z)/.01).masked_fill(~mask,-torch.inf)
    attention=torch.where(mask.any(1,True),post,0.).softmax(1)*mask
    debt,gain=(-m).relu(),z.relu()
    active=(gain>0)&(debt>0)&mask
    unit=torch.where(mask,frame.unit,1.)
    fraction=debt/torch.where(active,torch.maximum(gain,debt),1.)
    relief=torch.where(active,fraction,0.)/unit
    urgent=((debt/(debt+gain).clamp_min(1.e-14))*mask).amax(1,True)
    prior=urgent*previous/(1+unit*previous)
    return attention+relief,prior*mask


def features(f,b):
    mask=f.objects
    live=mask.any(1,True)
    low=f.margin.masked_fill(~mask,torch.inf).amin(1,True).masked_fill(~live,0.)
    short=f.deficit.masked_fill(~mask,0.)
    avg=short.sum(1,True)/mask.sum(1,True).clamp_min(1)
    mass=f.probe.abs().sum(1,True)/f.valid.sum(1,True).clamp_min(1)
    shared=(sat(low,.1),avg,short.amax(1,True),f.utility[:,None],mass)
    owner,own=f.locate(f.margin)
    return torch.stack([f.stock,owner.to(f.stock),*f.local.unbind(2),
        sat(own,.1),f.probe,sat(b,.02),torch.asinh(b*50)/6,sat(f.probe*b,.01),
        *(v.expand_as(f.stock) for v in shared)],2).masked_fill(~f.valid[:,:,None],0.)


class ResourcePolicy(nn.Module):
    """One shared state transition per resource and one environment settlement."""
    def __init__(self,width=24):
        super().__init__()
        self.encode=nn.Sequential(nn.Linear(17,width),nn.SiLU())
        self.memory=nn.GRUCell(width,width)
        self.read=nn.Sequential(nn.Linear(width+17,width),nn.SiLU(),nn.Linear(width,1))
        nn.init.zeros_(self.read[-1].weight)
        nn.init.zeros_(self.read[-1].bias)

    def forward(self,frame,state=None,*,ablation="full"):
        history=None if state is None else state.memory
        previous=torch.zeros_like(frame.margin) if state is None else state.request
        now,prior=prices(frame,previous)
        if ablation=="no_history":
            prior=prior*0
        w=now+prior
        if ablation=="anonymous":
            w=w.sum(1,True)/frame.objects.sum(1,True).clamp_min(1)*frame.objects
        elif ablation=="zero":
            w=w*0
        elif ablation not in ("no_history","full","fixed"):
            raise ValueError(ablation)
        b=frame.pull(w).masked_fill(~frame.valid,0.)
        vec=features(frame,b)
        flat=vec.flatten(0,1)
        hidden=self.memory(self.encode(flat),history)
        score=self.read(torch.cat((hidden,flat),1)).reshape_as(b)
        use=score.sigmoid()
        if ablation=="fixed":
            benefit=vec[:,:,5]
            cost=vec[:,:,6].expm1()
            share=cost/(cost+benefit).clamp_min(1e-15)
            scale=1/frame.objects.sum(1,True).clamp_min(1).to(b)
            use=share*(.5-.5*b/(b.abs()+scale))
        use=use.masked_fill(~frame.valid,0.)
        y,gamma=frame.execute(use)
        request=frame.request(gamma*use*(-b).relu())
        return y,State(hidden,request),dict(price=b,use=use,now=now,prior=prior)
