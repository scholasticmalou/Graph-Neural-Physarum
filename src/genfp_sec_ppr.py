"""A single real GRU update, paired current-state or finite-response readout."""
from dataclasses import dataclass
from time import perf_counter

import torch
from torch import nn

from src.genfp_conditional import correction
from src.genfp_global_service import service_features
from src.genfp_service_paths import route
from src.hanoi_hydraulics import HW_KAPPA, _compute_resistance_coeff, _headloss_and_deriv_q

if __package__:
    from .genfp_single_preview import bound, candidate, local_water_change
else:  # Flat experiment bundle on lab.
    from genfp_single_preview import bound, candidate, local_water_change


def raw_scale(g, top):
    hi = g.effective_res_heads().masked_fill(~top.fixed, -torch.inf).amax(1)
    lo = g.effective_h_min().masked_fill(~top.free, torch.inf).amin(1)
    return (hi-lo).abs().clamp_min(1e-6)[:, None, None]


def paired_routes(sources, q, p, top):
    """Stack independent nonnegative stimuli on the scenario axis, not the node axis."""
    n = len(sources)
    stim = torch.cat(sources, 1).masked_fill(~top.free[:, None], 0.)
    stim = stim / torch.hypot(stim, stim.new_tensor(.02))
    channels = []
    flow, head = q.repeat(1,n,1), p.repeat(1,n,1)
    for down in (False, True):
        r = route(stim, flow, head, top.edge_index.masked_fill(~top.edge_mask[:, None], 0),
                  top.edge_mask, top.free, downstream=down)
        r = r.unflatten(1, (n, q.size(1))).amax(2)
        channels.append(r/(1+r))
    return torch.stack(channels, -1).transpose(1,2).flatten(2)


def assembly(g, top, chart, x, y, q):
    em = top.edge_mask
    move = (y.masked_fill(~em,1.) / x.masked_fill(~em,1.)).log()
    resistance = _compute_resistance_coeff(chart.to_native(x),g.lengths,g.roughness,em)
    h, _, old = _headloss_and_deriv_q(q,resistance,em)
    lr = -(HW_KAPPA/chart.exponent)*move[:,None]
    delta = h*lr.expm1()
    u = local_water_change(q,move,chart.exponent)
    # At a common anchor the limiting slope belongs to the proposed pipe.
    split = (delta != 0) & (lr.abs() > 1e-10)
    sec = torch.where(split, -u/delta.masked_fill(~split,1.), old*(-lr).exp())
    B = top.incidence(x.dtype)[:,None]
    T = B.transpose(-1,-2)
    scale = sec.amax(2,keepdim=True).clamp_min(1e-30)
    lhs = T @ ((sec/scale)[...,None]*B) + torch.diag_embed((~top.free).to(x))[:,None]
    rhs = -(T @ (u/scale)[...,None])
    return lhs, rhs, B, sec, u, move


def endpoint_slots(m, q, top):
    a,b = top.edge_index.masked_fill(~top.edge_mask[:,None],0).unbind(1)
    level = m.masked_fill(~top.free[:,None],0.)
    l = level.gather(2,a[:,None].expand_as(q))
    r = level.gather(2,b[:,None].expand_as(q))
    mid, side = .5*(l+r), .5*(l-r)*q.sign()
    return (mid+side).amin(1), (mid-side).amin(1)


@torch.no_grad()
def read_slots(mode, obs, top, g, chart, x, act, sink=None):
    p,q,m = (z.detach() for z in obs.service_state)
    em = top.edge_mask
    upstream,downstream = endpoint_slots(m,q,top)
    missing = (-m).relu()
    if mode == 'plain':
        paths = paired_routes([missing],q,p,top)
        global_obs = service_features(obs.service_margin,top.free)
        extra = torch.cat((obs.edge[...,:5],global_obs[:,None].expand(-1,x.size(1),-1)),2)
    elif mode == 'sec':
        tic = perf_counter()
        y = candidate(x,act,chart)
        t0 = perf_counter()
        lhs,rhs,B,sec,u,move = assembly(g,top,chart,x,y,q)
        t1 = perf_counter()
        dp = torch.linalg.solve(lhs,rhs)
        t2 = perf_counter()
        dh = (B@dp).squeeze(-1)
        dq = u+sec*dh
        ds = missing - (-m-dp.squeeze(-1)/raw_scale(g,top)).relu()
        t3 = perf_counter()
        paths = paired_routes([missing,ds.relu(),(-ds).relu()],q,p,top)
        t4 = perf_counter()
        h = obs.hydraulic_pair[1]
        power = (q*h).sum((1,2)).clamp_min(1e-16)
        pred = ((q+dq)*(h+dh)).sum((1,2))
        efficiency = bound((pred-power)/power)[:,None].expand_as(x)

        def aligned(d,v):
            ref = v.abs().sum(2,keepdim=True)/em.sum(1)[:,None,None]
            return bound(q.sign()*d/ref.clamp_min(1e-14)).mean(1)

        pos = (y-chart.lower)/(chart.upper-chart.lower).clamp_min(1e-15)
        extra = torch.stack((efficiency,aligned(dq,q),aligned(dh,h),bound(move),pos),2)
        if sink is not None:
            sink(dict(y=y,dp=dp.squeeze(-1),dq=dq,dh=dh,change=ds,paths=paths,
                      power=pred/power,anti=((q+dq)*(h+dh)<-1e-10).sum((1,2)),
                      timings=(t0-tic,t1-t0,t2-t1,t3-t2,t4-t3,perf_counter()-t4)))
    else:
        raise ValueError(mode)
    current = torch.stack((upstream,downstream,act/3.),2)
    return torch.cat((current,paths,extra),2).masked_fill(~em[...,None],0.)


@dataclass(frozen=True)
class Decision:
    owner: nn.Module
    load: object
    graph: object

    uses_perturbation = True
    observation_encoding = 'bounded'
    pressure = 'tangent'

    @property
    def reads_load_probe(self):
        return self.load.reads_load_probe

    def __call__(self,obs,top,hidden,chart,x,initial):
        a,h = self.load(obs,top,hidden,chart,x,initial)
        net = self.owner
        slots = read_slots(net.mode,obs,top,self.graph,chart,x,a,net.monitor)
        v = net.head(torch.cat((h,slots.to(h)),2)).squeeze(-1)
        final = (a+correction(v,a)).masked_fill(~top.edge_mask,0.)
        if net.observer is not None:
            net.observer(obs,x,a,final,slots)
        return final,h


class SecReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(46,6),nn.SiLU(),nn.Linear(6,1,bias=False))
        nn.init.zeros_(self.net[-1].weight)

    def forward(self, z):
        return self.net(z)


class SecWater(nn.Module):
    def __init__(self,actor,mode):
        super().__init__()
        self.body = actor
        self.mode = mode
        self.head = SecReadout().to(actor.readout.weight)
        self.monitor = self.observer = None

    def bind_graph(self,graph,topology,weight=0.):
        return Decision(self,self.body.bind_graph(graph,topology,weight),graph)
