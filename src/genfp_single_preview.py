"""A single recurrent material decision with either current or preview readout slots."""
from dataclasses import dataclass

import torch
from torch import nn

from src.box_softmax import box_softmax
from src.genfp_conditional import correction
from src.hanoi_hydraulics import HW_ALPHA, HW_KAPPA


def candidate(x, action, chart):
    return box_softmax(x.masked_fill(~chart.edge_mask, 1.).log() + action, chart)


def local_water_change(flow, log_move, exponent):
    """Hold the current head drop, not Q, fixed. Invert the scalar smoothed HW law."""
    log_factor = (HW_KAPPA / exponent) * log_move[:, None]
    w = log_factor / HW_ALPHA
    q2 = flow.square()
    # For Q far from zero the power law is already accurate. These scalar
    # corrections handle the solver's 1e-14 smoothing without a graph solve.
    for _ in range(5):
        scaled = q2 * (2*w).exp()
        ratio = (scaled + 1e-28) / (q2 + 1e-28)
        gap = w + (.5*(HW_ALPHA-1))*ratio.log() - log_factor
        w = w - gap / (1 + (HW_ALPHA-1)*scaled/(scaled+1e-28))
    return flow * w.expm1()


def bound(z):
    return z / torch.hypot(z, z.new_tensor(1.))


def proposal_slots(x, y, chart, top, flow, change):
    """Five slots. 'change' returns signed per-scenario flow changes at fixed potential."""
    mask = chart.edge_mask
    move = (y.masked_fill(~mask, 1.) / x.masked_fill(~mask, 1.)).log()
    position = (y-chart.lower)/(chart.upper-chart.lower).clamp_min(1e-15)
    q = flow.masked_fill(~mask[:, None], 0.)
    dq = change(q, move, chart.exponent).masked_fill(~mask[:, None], 0.)
    scale = (q.abs().sum(2,keepdim=True)/mask.sum(1)[:,None,None]).clamp_min(1e-14)
    u,v = [i[:, None].expand_as(q) for i in top.edge_index.unbind(1)]
    residual = q.new_zeros((*q.shape[:2], top.free.size(1)))
    residual = residual.scatter_add(2,u,dq).scatter_add(2,v,-dq)
    residual = residual.masked_fill(~top.free[:,None], 0.)
    ru,rv = residual.gather(2,u),residual.gather(2,v)
    center = .5*(ru+rv)
    offset = .5*(ru-rv)*q.sign()
    slots = torch.stack([bound(move), position, bound(dq*q.sign()/scale).mean(1),
                         bound((center+offset)/scale).mean(1), bound((center-offset)/scale).mean(1)],2)
    return slots.masked_fill(~mask[...,None],0.), dq, residual


class SingleReadout(nn.Module):
    def __init__(self, mode, width=32):
        super().__init__()
        if mode not in ('plain','preview'):
            raise ValueError(mode)
        self.mode = mode
        self.net = nn.Sequential(nn.Linear(width+5,6),nn.SiLU(),nn.Linear(6,1,bias=False))
        nn.init.zeros_(self.net[-1].weight)

    def forward(self, h, act, current, x, chart, top, flow, change=local_water_change):
        if self.mode == 'preview':
            y = candidate(x,act,chart)
            slots = proposal_slots(x,y,chart,top,flow,change)[0]
        else:
            slots = current
        v = self.net(torch.cat((h,slots.to(h)),2)).squeeze(-1)
        return (act + correction(v,act)).masked_fill(~top.edge_mask,0.)


@dataclass(frozen=True)
class BoundDecision:
    load: object
    head: SingleReadout

    uses_perturbation = True
    observation_encoding = 'bounded'
    pressure = 'tangent'

    @property
    def reads_load_probe(self):
        return self.load.reads_load_probe

    def __call__(self, obs, top, hidden, chart, x, initial):
        act,h = self.load(obs,top,hidden,chart,x,initial)
        return self.head(h,act,obs.edge[...,:5],x,chart,top,obs.service_state[1]), h


class SingleWater(nn.Module):
    def __init__(self, actor, mode):
        super().__init__()
        self.body = actor
        self.head = SingleReadout(mode, actor.memory.hidden_size).to(actor.readout.weight)

    def bind_graph(self, graph, topology, weight=0.):
        return BoundDecision(self.body.bind_graph(graph,topology,weight), self.head)
