"""Frozen water policy with an independently recurrent service correction."""
from copy import deepcopy
from dataclasses import dataclass
import torch
from torch import nn

from .genfp_global_service import GlobalService, service_features
from .genfp_service_paths import ServicePaths
from .physical_observables import NODE_DIM, STATE_DIM


def stimulus(m):
    band = m.new_tensor(.02)
    unit = m.new_tensor(1.)
    u = (1 - (m / torch.hypot(m, unit)) / (band / torch.hypot(band, unit))).clamp(0, 1)
    return torch.where(m >= band, 0., u.square() * (3 - 2*u))


def service_gates(alpha, last, rho, q=None):
    level = alpha + (1-alpha)*rho*last
    # An alarm takes precedence on every re-entry, even with a nonzero history.
    authority = level if q is None else alpha + (1-alpha)*q*last
    return level, authority


def correction(v, base):
    # At exactly +3 and v=0 choose the inward derivative (the -3 case is symmetric).
    positive = (v > 0) | ((v == 0) & (base < 3))
    room = torch.where(positive, 3-base, 3+base)
    return room * (v / room.masked_fill(room == 0, 1.)).tanh()


@dataclass(frozen=True)
class Bound:
    policy: nn.Module
    load: object

    @property
    def reads_load_probe(self):
        return self.load.reads_load_probe

    def __call__(self, obs, top, hidden, chart, x, initial):
        slots = self.load.physical_slots(obs, chart, x)
        return self.policy(obs, top, hidden, slots, self.load.base)


class Conditional(nn.Module):
    def __init__(self, base, initial, arm, *, direct=False):
        super().__init__()
        if arm not in ('up', 'both') or initial is base:
            raise ValueError('Expected independent W1 and M and one of up/both')
        self.base = base.requires_grad_(False).eval()
        self.body = nn.ModuleDict({k:getattr(initial,k) for k in
            ('edge_nom','node_nom','load_projection','layers','memory')})
        w = base.memory.hidden_size
        self.w = w
        self.direct = direct
        self.authority = None
        self.paths = ServicePaths(arm,w)
        self.global_service = GlobalService(w)
        self.project = nn.Linear(1,w,bias=False)
        self.retention = nn.Linear(4,1)
        self.output = initial.readout if direct else nn.Linear(w,1,bias=False)
        for mod in (self.project,self.retention) if direct else (self.project,self.retention,self.output):
            for param in mod.parameters():
                nn.init.zeros_(param)
        self.sink = None

    def fit_gates_only(self, *, separate):
        if not self.direct or self.authority is not None:
            raise ValueError("Start from the unmodified direct readout")
        self.requires_grad_(False)
        self.retention.requires_grad_(True)
        if separate:
            self.authority = deepcopy(self.retention)
        return self

    def bind_graph(self, graph, topology, weight=0.):
        return Bound(self,self.base.bind_graph(graph,topology,weight))

    def forward(self, obs, top, hidden, slots, bound):
        w = self.w
        hb = None if hidden is None else hidden[...,:w].contiguous()
        base,hb = self.base(obs,top,hb,bound.weight,None,nominal_node_context=bound.node_context,
                            nominal_edge_context=self.base.load_projection(slots))
        # Pack both memories and broadcast the scalar state for the existing trajectory API.
        hs = torch.zeros_like(hb) if hidden is None else hidden[...,w:2*w].contiguous()
        last = base.new_zeros(len(base)) if hidden is None else hidden[:,0,-1]
        margin = obs.service_margin.masked_fill(~top.free,torch.inf).amin(1)
        alpha = stimulus(margin)
        g = service_features(obs.service_margin,top.free)
        rho = self.retention(g).squeeze(1).sigmoid()
        q = None if self.authority is None else self.authority(g).squeeze(1).sigmoid()
        level, authority = service_gates(alpha,last,rho,q)
        node,edge = self.paths(obs.service_state,top)
        node = node + self.body.node_nom(obs.node[...,:NODE_DIM])
        edge = edge + self.body.edge_nom(obs.edge[...,:STATE_DIM]) + self.body.load_projection(slots)
        node = node.masked_fill(~top.node_mask[...,None],0.)
        edge = edge.masked_fill(~top.edge_mask[...,None],0.)
        for layer in self.body.layers:
            edge,node = layer(edge,node,top)
        v = edge + self.global_service.net(g)[:,None,:] + self.project(base[...,None]/3)
        candidate = self.body.memory(v.flatten(0,1),hs.flatten(0,1)).reshape_as(hb)
        candidate = candidate.masked_fill(~top.edge_mask[...,None],0.)
        raw = self.output(candidate).squeeze(-1)
        if self.direct:
            # Read the candidate before attenuation. The memory and action each get one gate.
            service = (3.*raw.tanh()).masked_fill(~top.edge_mask,0.)
            gate = authority[:,None]
            action = torch.where(gate==0,base,(1-gate)*base+gate*service)
            delta = action-base
        else:
            delta = level[:,None]*correction(raw,base)
            action = torch.where(level[:,None]==0,base,base+delta)
        memory = torch.cat((hb,level[:,None,None]*candidate,level[:,None,None].expand_as(hb[...,:1])),2)
        if self.sink is not None:
            self.sink(dict(m=margin.detach(),l=level.detach(),rho=rho.detach(),alpha=alpha.detach(),
                           gate=authority.detach(),q=(rho if q is None else q).detach(),last=last.detach(),
                           base=base.detach(),delta=delta.detach(),raw=raw.detach()))
        return action,memory
