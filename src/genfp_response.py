"""Implicit transport response with explicit service objects, independent of the policy."""
from dataclasses import dataclass

import torch

from .genfp_functional import TransportPair
from .physical_observables import PreparedTopology


@dataclass(frozen=True)
class Objects:
    """Minimum absolute segment flow or oriented nodal potential requirements."""
    edge: bool
    mask: torch.Tensor
    limit: torch.Tensor
    scale: torch.Tensor
    direction: float = 1.
    tolerance: float = 0.

    def margin(self, state, scored=False):
        observable = state.q.abs() if self.edge else state.p
        gap = self.direction*(observable-self.limit)
        return ((gap+(self.tolerance if scored else 0.))/self.scale).masked_fill(~self.mask, 0.)

    def pull(self, response, weight, a, b):
        w = (weight*self.direction/self.scale).masked_fill(~self.mask, 0.)
        if self.edge:
            scale = a.q.abs()+b.q.abs()
            secant = (a.q+b.q)/torch.where(scale>0, scale, 1.)
            return response.transpose(w*secant)
        return response.transpose(torch.zeros_like(a.q), w)

    def on_edges(self, top, values):
        if self.edge:
            return self.mask, values
        u, v = top.edge_index.unbind(1)
        active = (self.mask.gather(1,u)|self.mask.gather(1,v)) & top.edge_mask
        z = values.masked_fill(~self.mask, torch.inf)
        return active, torch.minimum(z.gather(1,u),z.gather(1,v)).masked_fill(~active,0.)

    def on_objects(self, top, relative):
        if self.edge:
            return relative
        incidence = top.full_incidence(relative.dtype).abs()
        return (relative[:,None]@incidence).squeeze(1)/incidence.sum(1).clamp_min(1.)


@dataclass(frozen=True)
class Field:
    q: torch.Tensor
    p: torch.Tensor


@dataclass(frozen=True)
class Equilibrium:
    top: PreparedTopology
    service: Objects
    state: Field
    transport: TransportPair
    response: "Response"
    passive: torch.Tensor
    # Optional nodal cost coefficients; default cost is transport dissipation.
    cost_weights: torch.Tensor | None = None

    def estimate(self, delta):
        return Field(self.state.q+delta.q, self.state.p+delta.p)

    def slope(self, pulse, delta):
        if self.cost_weights is not None:
            return (delta.p*self.cost_weights).sum(1)
        power = (self.state.q*self.transport.drop).sum(1)
        # Only for homogeneous linear laws is Q d(drop) = drop (dQ - pulse).
        return ((delta.q*self.transport.drop+self.state.q*self.response.drop(delta.p))
                .sum(1)/power.clamp_min(1.e-20))


class Response:
    """Factor B^T K B + diag(leak) once. The free-node flux convention is B^T q."""
    def __init__(self, top, conductance, negative, positive, multiplier, leak=None):
        self.top, self.k = top, conductance.masked_fill(~top.edge_mask, 0.)
        self.u,self.v = top.edge_index.unbind(1)
        self.negative,self.positive,self.multiplier = negative,positive,multiplier
        batch = torch.arange(len(self.k),device=self.k.device)[:,None]
        n = top.free.size(1)
        mat = self.k.new_zeros(len(self.k),n,n)
        for start,end in ((self.u,self.v),(self.v,self.u)):
            mat.index_put_((batch,start,end),-self.k,accumulate=True)
        mat.masked_fill_(~(top.free[:,None]&top.free[:,:,None]),0.)
        degree = self.net(self.k, degree=True)
        if leak is not None:
            degree = degree+leak
        mat.diagonal(dim1=1,dim2=2).copy_(degree.masked_fill(~top.free,1.))
        self.L = torch.linalg.cholesky(mat)
        self.calls = dict(forward=0, transpose=0, reference=0)

    def net(self, z, degree=False):
        z = z.masked_fill(~self.top.edge_mask,0.)
        vec = z.new_zeros(self.top.free.shape)
        vec.scatter_add_(1,self.u,z).scatter_add_(1,self.v,z if degree else -z)
        return vec.masked_fill(~self.top.free,0.)

    def drop(self, p):
        return (p.gather(1,self.u)-p.gather(1,self.v)).masked_fill(~self.top.edge_mask,0.)

    def pulse(self, step):
        z = torch.where(step<0,self.negative,self.positive)*step*self.multiplier
        return z.masked_fill(~self.top.edge_mask,0.)

    def forward(self, *pulses):
        self.calls["forward"] += len(pulses)*len(self.k)
        rhs = torch.stack([self.net(b) for b in pulses],2)
        factors = torch.cholesky_solve(rhs,self.L).unbind(2)
        return [Field(b-self.k*self.drop(z),-z) for b,z in zip(pulses,factors,strict=True)]

    def transpose(self, edge, node=None):
        self.calls["transpose"] += len(self.k)
        rhs = self.net(self.k*edge)
        if node is not None:
            rhs = rhs+node.masked_fill(~self.top.free,0.)
        z = torch.cholesky_solve(rhs[...,None],self.L).squeeze(2)
        return edge-self.drop(z)

    def linear_reference(self, state, loads):
        top = self.top
        loads = loads.masked_fill(~top.free,0.)
        lo = state.p.masked_fill(~top.fixed,torch.inf).amin(1,True)
        hi = state.p.masked_fill(~top.fixed,-torch.inf).amax(1,True)
        driven,biased = (loads!=0).any(1,True), hi!=lo
        both = (driven & biased).flatten()
        dp = self.drop(state.p)
        d0 = torch.where(biased,dp,0.)
        if both.any():
            pf = torch.cholesky_solve(loads[both,:,None],self.L[both]).squeeze(2)
            self.calls["reference"] += len(pf)
            forced = torch.zeros_like(loads).index_copy(0,both.nonzero().flatten(),pf)
            d0 = d0-self.drop(forced)
        return TransportPair(state.q,dp,torch.where(driven,self.k*d0,state.q),d0)
