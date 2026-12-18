"""Native problem geometry for AlignedPolicy. No task selection inside the policy.

Call wireless/channels, lp/inequalities or transport/equilibrium at the actual
iterate. Only the task adapter settles resources and returns scored quantities.
"""

from dataclasses import dataclass
from typing import Callable

import torch
from ..box_softmax import box_softmax
from .coordination import Frame, sat


@dataclass
class ResourceFrame(Frame):
    cost_slope: torch.Tensor
    present: Callable[[torch.Tensor], torch.Tensor]


def mv(a,x):
    return torch.bmm(a,x.unsqueeze(-1)).squeeze(-1)


def wireless(h,x,count=50,target=1.5,budget=10.):
    """Normalized receiver-by-transmitter gain, unit noise, independent power boxes."""
    gain=h.diagonal(dim1=1,dim2=2)
    g=h-torch.diag_embed(gain)
    i=1+mv(g,x)
    rate=torch.log1p(gain*x/i)/0.6931471805599453
    own=torch.arange(x.shape[1],device=x.device)[None,:]<count
    own=own.expand_as(x)

    # The control and receiver incidence is explicit, not inferred from learned positions.
    u=(2.**target-1)/gain[:,:count]
    f=u[:,:,None]*g[:,:count]
    k=-f
    k.diagonal(dim1=1,dim2=2).fill_(1.)
    requirement=u*i[:,:count]
    m=x[:,:count]-requirement
    cap=torch.cat((m.relu(),x[:,count:]),1)
    def restrict(v):
        return budget/v.sum(1,True).clamp_min(budget)
    probe=-cap*restrict(cap)
    value=1-torch.log2(1+torch.exp2(-rate))
    cost=mv(g.transpose(1,2),value/i)
    local=torch.stack([gain.log1p()/8,i.log()/6,rate/4,gain/(gain+i),cost.log1p()],2)
    def settle(use):
        draft=cap*use
        room=(m+mv(f,draft)).relu().minimum(x[:,:count])
        raw=torch.cat((use[:,:count]*room,draft[:,count:]),1)
        factor=restrict(raw)
        return x-factor*raw,factor
    return ResourceFrame(torch.ones_like(own),torch.ones_like(m,dtype=torch.bool),x,local,m,requirement,
        (target-rate[:,:count]).relu(),rate.mean(1)/3,probe,mv(k,probe),
        lambda w:mv(k.transpose(1,2),w),
        lambda t:(own,torch.nn.functional.pad(t,(0,x.size(1)-count))),
        lambda v:v[:,:count],settle,
        mv(g.transpose(1,2),(gain*x/(i+gain*x))/i)-gain/(i+gain*x),
        lambda w:mv(k.transpose(1,2),w)),rate


def distribute(x,use,valid):
    # Entropic allocation. High release scores reduce the share.
    logx=x.masked_fill(~valid,1.).clamp_min(1e-30).log()
    return (logx-8*use).masked_fill(~valid,-torch.inf).softmax(1)


def lp(a,rows,cols,x,sign):
    """Unit RHS packing (+1) and covering (-1). x is a simplex direction.
    Along each ray the binding row determines the maximal/minimal feasible scale.
    """
    raw=mv(a,x)
    worst=(sign*raw).masked_fill(~rows,-torch.inf).amax(1,True)*sign
    scale=worst.clamp_min(1.e-14)
    m=(sign*(1-raw/scale)).masked_fill(~rows,0.)
    n=rows.sum(1,True)
    size=cols.sum(1,True)
    avg=a.sum(1)/n
    central=(avg*x).sum(1,True)
    # A symmetric equal-weight trial, followed by exact response on the same ray scale.
    drive=sign*(avg-central)/central.clamp_min(1e-12)
    step=distribute(x,.5+.125*drive,cols)-x
    z=-sign*mv(a,step)/scale
    def pull(w):
        t=mv(a.transpose(1,2),w)
        return -sign*(t-(x*t).sum(1,True))/scale
    def settle(use):
        return distribute(x,use,cols),torch.ones_like(scale)
    # Marginal opportunity versus cost; no owned row or exclusive controller.
    baseline=avg/central.clamp_min(1e-12)
    local=torch.stack([baseline.log1p(),(a.square().sum(1)/n).log1p(),
        sat(size*x,1.),torch.sigmoid(-drive),torch.sigmoid(drive).log1p()],2)
    valid=torch.zeros_like(cols)
    def request(v):
        # Route only to binding rows consuming the proposed release direction.
        cost=(sign*(raw[:,:,None]-a)).relu()*cols[:,None,:]
        t=mv(cost,v)/cost.sum(2).clamp_min(1e-14)
        return t*rows
    frame=ResourceFrame(cols,rows,sat(size*x,1.),local,m,torch.ones_like(m),
                (-m).relu(),-sign*scale.log().squeeze(1),step,z,pull,
                lambda t:(valid,torch.zeros_like(x)),request,settle,torch.zeros_like(x),pull)
    return frame,x/scale


def unit(v,mask):
    mean=v.abs().masked_fill(~mask,0).sum(1,True)/mask.sum(1,True)
    return v/mean.clamp_min(1e-15)


def transport(ds,x,eq):
    """Linear power, mixed power/potential, and fixed conductance laws.
    Supply task.policy_input(observation), not the unmodified observation.
    """
    state,r,obj,top=eq.state,eq.response,eq.service,eq.top
    valid=top.edge_mask
    q,drop=state.q,eq.transport.drop
    w=eq.transport.power_weight[:,None]
    power=(q*drop).sum(1,True).clamp_min(1e-20)
    # Direct and indirect variation of log power plus nodal cost.
    marginal=r.transpose(w*drop/power,w*r.net(q)/power+(1-w)*eq.cost_weights)
    grad=marginal*r.multiplier*r.positive
    centered=grad-(grad*x).sum(1,True)
    drive=unit(centered,valid)
    logx=x.masked_fill(~valid,1.).log()
    probe=box_softmax(logx-sat(drive,1.),ds.chart)-x
    delta,=r.forward(r.pulse(probe))
    predicted=eq.estimate(delta)
    m=obj.margin(state)
    z=obj.margin(predicted)-m
    def pull(weight):
        coefficient=obj.pull(r,weight,predicted,state)
        return coefficient*r.multiplier*r.positive*x
    def request(v):
        return obj.on_objects(top,v).masked_fill(~obj.mask,0.)
    def execute(use):
        return box_softmax(logx-8*use,ds.chart),torch.ones_like(power)
    stock=x/ds.initial.masked_fill(~valid,1.)
    density=q*drop/x.masked_fill(~valid,1.)
    local=torch.stack((unit(q.abs(),valid).log1p(),unit(drop.abs(),valid).log1p(),
                       sat(unit(density,valid),1.),torch.sigmoid(-drive),torch.sigmoid(drive).log1p()),2)
    def present(weight):
        a=obj.pull(r,weight,state,state)*r.multiplier*r.positive
        return a-(a*x).sum(1,True)
    return ResourceFrame(valid,obj.mask,sat(stock,1.),local,m,torch.ones_like(m),(-m).relu(),
                 sat((grad*x).sum(1),1.),probe/ds.initial.masked_fill(~valid,1.),z,pull,
                 lambda t:obj.on_edges(top,t),request,execute,centered,present),grad
