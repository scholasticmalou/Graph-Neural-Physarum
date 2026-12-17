"""Execute an arbitrary feasible transport proposal using a shared neural feedback rule."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


class _Balance(torch.autograd.Function):
    """Implicit VJP for signed capacities. Degenerate zero directions stay put."""
    @staticmethod
    def forward(ctx, x, p, logits):
        d = p-x
        both = (d.amax(1,True)>0) & (d.amin(1,True)<0)
        sign = d.sign()
        extent = logits.abs().amax(1,True)+80.
        lo, hi = -extent, extent
        for _ in range(64):
            price = (lo+hi)/2
            z = logits-sign*price
            # Preserve the small tails when the entire exchange is almost accepted.
            base = (z>=0).to(d)
            residual = (d*base).sum(1,True)+(d*(1-2*base)*(-z.abs()).sigmoid()).sum(1,True)
            lo,hi = torch.where(residual>0,price,lo),torch.where(residual>0,hi,price)
        z = logits-sign*(lo+hi)/2
        rate = z.sigmoid().masked_fill(~both,0.)
        # Softmax normalization keeps the implicit derivative stable near saturation.
        log_slope = -F.softplus(z)-F.softplus(-z)
        log_mass = d.abs().masked_fill(d==0,1.).log()+log_slope
        weights = torch.where(both, log_mass.masked_fill(d==0,-torch.inf),0.).softmax(1)
        ctx.save_for_backward(d,rate,weights*both,log_slope.exp()*both)
        return x+d*rate

    @staticmethod
    def backward(ctx, grad):
        d,rate,weights,slope = ctx.saved_tensors
        centered = grad-(grad*weights).sum(1,True)
        gp = centered*rate
        return grad-gp,gp,centered*d*slope


@dataclass(frozen=True)
class Consequences:
    current: torch.Tensor
    preview: torch.Tensor
    targets: torch.Tensor
    slope: torch.Tensor
    effect: torch.Tensor


def exposure(predicted, valid):
    """Normalized over service objects only; a graph without targets has zero weight."""
    live=valid.any(1,True)
    logits=(-predicted/.02).masked_fill(~valid,-torch.inf)
    return torch.where(live,logits,0.).softmax(1)*valid


def bound(x,scale):
    return x/torch.hypot(x,x.new_tensor(scale))


def inputs(x,p,a,feedback,local):
    m, pred, valid = feedback.current, feedback.preview, feedback.targets
    if x.shape!=p.shape or x.shape!=feedback.effect.shape or a.shape!=x.shape[:1]:
        raise ValueError("Expected one executable displacement per edge and one prior per graph")
    if valid.shape!=m.shape or pred.shape!=m.shape or m.shape[0]!=len(x):
        raise ValueError("Margins must identify the same objects")
    current, after = (t.masked_fill(~valid,0.) for t in (m,pred))
    def worst(t):
        return t.masked_fill(~valid,torch.inf).amin(1).masked_fill(~valid.any(1),0.)
    risk=exposure(after,valid)
    global_state=torch.stack([
        bound(worst(current),.02),bound(worst(after),.02),
        (risk*bound(after-current,.02)).sum(1),a.sigmoid(),
        bound(.5*(p-x).abs().sum(1)*a.sigmoid(),.02),bound(feedback.slope,.02)
    ],1)
    signal=feedback.effect
    peak=signal.abs().amax(1,True)
    channel=signal/peak.clamp_min(1e-12) if local else torch.zeros_like(signal)
    return torch.cat([global_state[:,None].expand(-1,x.size(1),-1),channel[...,None]],-1)


class Execution(nn.Module):
    """One learned logit per edge, settled on the interval between x and p."""
    def __init__(self,local=True):
        super().__init__()
        self.local=local
        self.readout=nn.Sequential(nn.Linear(7,16),nn.SiLU(),nn.Linear(16,1))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self,x,p,a,feedback):
        z=inputs(x,p,a,feedback,self.local)
        delta=6*self.readout(z).squeeze(-1).tanh()
        return _Balance.apply(x,p,a[:,None]+delta)
