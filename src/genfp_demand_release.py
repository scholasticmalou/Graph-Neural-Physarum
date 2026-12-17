"""Bid/ask material normalization with a learned no-trade interval."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class _Settlement(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,b,p,lo,hi,mask):
        ask=b+p
        buy=mask & (x<hi)
        sell=mask & (x>lo)
        left=b.masked_fill(~buy,-torch.inf).amax(1,keepdim=True)
        right=ask.masked_fill(~sell,torch.inf).amin(1,keepdim=True)
        stop=left<=right
        a=b.masked_fill(~mask,torch.inf).amin(1,keepdim=True)
        z=ask.masked_fill(~mask,-torch.inf).amax(1,keepdim=True)
        def allocation(price):
            shift=(b-price).relu()-(price-ask).relu()
            return (x*shift.exp()).clamp(min=lo,max=hi)
        for _ in range(60):
            q=(a+z)*.5
            high=allocation(q).sum(1,keepdim=True)>1.
            a,z=torch.where(high,q,a),torch.where(high,z,q)
        q=torch.where(stop & torch.isfinite(left),left,.5*(a+z))
        y=torch.where(stop,x,allocation(q))
        held=mask & (b<=q) & (q<=ask)
        free=mask & ~stop & ~held & (lo<y) & (y<hi)
        # A held coordinate contributes to the price through its original mass.
        ctx.save_for_backward(x,y,free,held | (stop & mask),q>ask)
        ctx.mark_non_differentiable(q,held)
        return y,q,held

    @staticmethod
    def backward(ctx,dy,*_):
        x,y,free,held,sold=ctx.saved_tensors
        mass=y*free
        denom=mass.sum(1,keepdim=True)
        mean=(mass*dy).sum(1,keepdim=True)/torch.where(denom>0,denom,1.)
        db=mass*(dy-mean)
        dx=db/torch.where(free,x,1.)+held*(dy-mean)
        return dx,db,db*sold,None,None,None


def settle(x,b,p,chart):
    mask=chart.edge_mask
    if b.shape!=x.shape or p.shape!=x.shape or mask.shape!=x.shape:
        raise ValueError("Mismatched market shapes")
    if not (torch.isfinite(b[mask]).all() and torch.isfinite(p[mask]).all() and (p[mask]>=0).all()):
        raise ValueError("Invalid bid or interval")
    y,q,held=_Settlement.apply(x,b.masked_fill(~mask,0.),p.masked_fill(~mask,0.),
                               chart.lower,chart.upper.clamp_max(1.),mask)
    chart.require_feasible(y,atol=1e-11)
    return y,q,held


class DemandRelease(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.head=nn.Linear(width,2,dtype=torch.double)
        with torch.no_grad():
            self.head.weight.zero_()
            self.head.bias.copy_(torch.tensor([math.log(math.expm1(.1)),math.log(.01/2.99)],dtype=torch.double))

    def forward(self,base,h,obs,top):
        deficit=(-obs.node[...,0]).relu().masked_fill(~top.free,0.)
        u,v=top.edge_index.unbind(1)
        local=torch.maximum(deficit.gather(1,u),deficit.gather(1,v))
        k,r=self.head(h).unbind(-1)
        bid=base+3.*(F.softplus(k)*local).tanh()
        return bid.masked_fill(~top.edge_mask,0.),(3.*r.sigmoid()).masked_fill(~top.edge_mask,0.)
