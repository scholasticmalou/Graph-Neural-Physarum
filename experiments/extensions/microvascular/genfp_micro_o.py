"""Microvascular adapter for the same 32-wide O decision used on water."""
from collections import namedtuple
from dataclasses import replace

import torch
from torch import nn
from torch.nn import functional as F

import microvascular_physics as physics
from src.box_softmax import box_softmax
from src.genfp_global_service import GlobalService
from src.genfp_receiver_gnn import ReceiverGNN
from src.genfp_service_paths import ServicePaths, route
from src.physical_observables import PreparedTopology, Observations, _relative_contrast


def feasible_anatomy(raw):
    chart=raw.coordinates()
    before=chart.to_shares(raw.d_init)
    x=box_softmax(before.masked_fill(~raw.edge_mask,1.).log(),chart)
    chart.require_feasible(x)
    return replace(raw,d_init=chart.to_native(x))


def project(x, action, chart):
    return box_softmax(x.masked_fill(~chart.edge_mask,1.).log()+action,chart)


def topology(g):
    return PreparedTopology(g.edge_index,g.edge_mask,g.node_mask,g.fixed_mask,torch.zeros_like(g.edge_mask))


def signal_sources(q, margin, cap, top):
    gap=(.02-margin).relu().masked_fill(~cap,0.)
    d=gap/torch.hypot(gap,gap.new_tensor(.02))
    u,v=top.edge_index.unbind(1)
    pos=(1+q.sign())*.5
    def deposit(frac):
        z=q.new_zeros(top.node_mask.shape)
        return z.scatter_add(1,u,d*frac).scatter_add(1,v,d*(1-frac))
    return deposit(pos),deposit(1-pos)


class CapillaryPaths(ServicePaths):
    """A flow service is located on the segment itself; the two ends feed opposite routes."""
    def forward(self,state,top):
        pressure,q,margin,cap=state
        up,down=signal_sources(q,margin,cap,top)
        local=up+down
        node=(local/(1+local))[...,None]
        paths=[]
        for start,forward in ((up,False),(down,True)):
            lam=route(start[:,None],q[:,None],pressure[:,None],top.edge_index,
                      top.edge_mask,top.free,downstream=forward)[:,0]
            paths.append(lam/(1+lam))
        return F.linear(node,self.node),F.linear(torch.stack(paths,2),self.edge)


class MicroO(ReceiverGNN):
    def __init__(self):
        super().__init__('mean',width=32)
        self.load_projection=nn.Linear(2,32,bias=False)
        self.head_projection=nn.Linear(1,32,bias=False)
        self.service_paths=CapillaryPaths('both',32)
        self.summary=GlobalService(32)

    def decide(self,g,top,chart,x,sol,h):
        q,dp,p=sol['Q'],sol['dP'],sol['P']
        em,nm=top.edge_mask,top.node_mask
        cap=g.capillary_mask&em
        margin=((q.abs()-g.q_min_capillary)/g.q_min_capillary.clamp_min(.1)).masked_fill(~cap,0.)
        pressure_center=(p*nm).sum(1,keepdim=True)/nm.sum(1,keepdim=True)
        z=(p-pressure_center).masked_fill(~nm,0.)
        z=z/z.abs().amax(1,keepdim=True).clamp_min(1e-12)
        net=(q[:,None]@top.full_incidence(q.dtype)).squeeze(1)
        ref=(q.abs().sum(1,keepdim=True)/em.sum(1,keepdim=True)).clamp_min(1e-12)
        node=torch.stack((z,net/torch.hypot(net,ref),_relative_contrast(net.abs(),nm),top.fixed.to(x)),2)
        density=(q*dp).abs()/x.masked_fill(~em,1.)
        edge=torch.stack((_relative_contrast(x,em),(x-chart.lower)/(chart.upper-chart.lower).clamp_min(1e-12),
                          _relative_contrast(q.abs(),em),_relative_contrast(dp.abs(),em),
                          _relative_contrast(density,em)),2)
        # The nominal water O interface retains inactive disturbance slots with weight zero.
        obs=Observations(F.pad(edge,(0,5)),F.pad(node,(0,2)),q.abs(),None,
                         service_state=(p,q,margin,cap))
        local=torch.stack((cap.to(x),margin/torch.hypot(margin,torch.ones_like(margin))),2)
        return self(obs,top,h,x.new_zeros((len(x),1,1)),None,context=self.summary(margin,cap),
                    nominal_edge_context=self.load_projection(local),
                    nominal_node_context=self.head_projection((z*top.fixed)[...,None]))


def metric(sol,g):
    power=sol['dissipation']*physics.POWER_NW_PER_NL_MMHG_MIN
    rel=(g.q_min_capillary-sol['Q'].abs())/g.q_min_capillary.clamp_min(.1)
    pen=(.05*F.softplus(rel/.05)).square().masked_fill(~(g.capillary_mask&g.edge_mask),0.).sum(1)
    return power, power+500*pen


def solve(g,co,x,occ=None):
    return physics.solve_microvascular_flow(co.to_native(x),g,occluded_edge_mask=occ)


Record=namedtuple('Record','x sol power obj')


def rollout(m,g,occ=None):
    co=g.coordinates()
    tp=topology(g)
    x=co.to_shares(g.d_init)
    x=x/x.sum(1,keepdim=True)
    co.require_feasible(x)
    h=None
    for t in range(16):
        sol=solve(g,co,x,occ)
        yield Record(x,sol,*metric(sol,g))
        if t<15:
            act,h=m.decide(g,tp,co,x,sol,h)
            x=project(x,act,co)
