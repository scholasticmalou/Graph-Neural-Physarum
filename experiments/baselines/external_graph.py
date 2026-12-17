"""Public-input incidence graph for U15. No historical parameters, score labels or policy internals."""
import torch
from torch import nn

from experiments.baselines.external_learning import MultiplierSamples, PolynomialBlock, Reading
from experiments.baselines.fsnet_water import (chart_second_order, hydraulic_heads_jet, water_shares)
from experiments.transport_adapters import Microvascular, Thermal, Water
from src.genfp import Goal


def squash(x):
    return x/(1.+x.abs())


def scaled(x,mask):
    y = x.masked_fill(~mask,0.)
    size = (y.abs().sum(1,True)/mask.sum(1,True).clamp_min(1)).clamp_min(1.e-12)
    return squash(y/size)


class DesignGraph(MultiplierSamples):
    """One vertex per node and per material coordinate. Only public initial conditions."""
    @torch.no_grad()
    def __init__(self,ds,task):
        self.ds, self.task = ds, task
        top,chart,x = ds.top,ds.chart,ds.initial
        chart.require_feasible(x)
        self.origin = ds.observe(x,reference=False)
        self.bills = 1
        eq = self.origin.equilibrium
        f,obj = eq.state,eq.service
        self.obj = obj
        self.n = top.node_mask.shape[1]
        nm,em = top.node_mask,top.edge_mask
        self.valid = torch.cat((nm,em),1)
        self.edges = self.lift(em,True)
        self.constraint = self.lift(obj.mask,obj.edge)
        self.threshold = self.lift((obj.limit/obj.scale).masked_fill(~obj.mask,0.),obj.edge)
        self.log0 = x.masked_fill(~em,1.).log()
        inc = top.full_incidence(x.dtype)
        v = self.valid.shape[1]
        shift = x.new_zeros(len(x),v,v)
        shift[:,self.n:,:self.n] = inc.abs()
        shift[:,:self.n,self.n:] = inc.mT.abs()
        deg = shift.sum(-1).clamp_min(1.).rsqrt()
        self.shift = deg[...,None]*shift*deg[:,None,:]
        visible = (f.q.abs() if obj.edge else f.p)/obj.scale
        self.origin_service = self.lift(visible.masked_fill(~obj.mask,0.),obj.edge)
        boundary = self.lift(top.fixed,False)
        q = f.q.abs()
        j = (inc.mT@f.q[...,None]).squeeze(-1)
        w = task.power_weight
        if w is None:
            w = x.new_full((len(x),),float(task.goal==Goal.POWER))
        coeff = eq.cost_weights
        if coeff is None:
            coeff = torch.zeros_like(f.p)
        damaged = torch.zeros_like(em)
        prop = eq.response.k
        source = j
        if isinstance(ds,Microvascular):
            if ds.occlusion is not None:
                damaged = ds.occlusion
            prop = ds.batch.hematocrit
        if isinstance(ds,Water):
            prop = ds.batch.roughness
        if isinstance(ds,Thermal):
            source = ds.hot.heat[None]
        self.static = torch.stack((
            self.edges,boundary,self.constraint,self.lift(damaged,True),
            self.lift(scaled(f.p,nm),False),self.lift(scaled(source,nm),False),
            self.lift(scaled(coeff,nm),False),self.lift(scaled(q,em),True),
            self.lift(scaled(eq.response.drop(f.p).abs(),em),True),
            self.lift(scaled(chart.lengths,em),True),self.lift(scaled(prop,em),True),
            self.lift(scaled(x,em),True),self.lift(squash(chart.lower/x.clamp_min(1.e-20)),True),
            self.lift(squash(chart.upper/x.clamp_min(1.e-20)),True),
            squash(self.threshold),squash(self.origin_service),
            squash(self.lift(obj.margin(f),obj.edge)),
            self.constraint*obj.direction,w[:,None].expand(-1,v),x.new_full((len(x),v),chart.exponent),
        ),-1).to(x).masked_fill(~self.valid[...,None],0.)
        assert self.static.isfinite().all() and self.threshold.isfinite().all()

    def lift(self,value,edge):
        e = self.ds.initial.shape[1]
        pad = (self.n,0) if edge else (0,e)
        return nn.functional.pad(value,pad)

    def activate(self,z):
        return (3.*torch.tanh(z/3.)).masked_fill(~self.edges,0.)

    def shares(self,z,second=False):
        mapping = chart_second_order if second else water_shares
        return mapping(self.log0+z[:,self.n:],self.ds.chart)

    def measure(self,z):
        x = self.shares(z)
        self.ds.chart.require_feasible(x)
        self.bills += 1
        obs = self.ds.observe(x,reference=False)
        field,obj = obs.equilibrium.state,self.obj
        observed = (field.q.abs() if obj.edge else field.p)/obj.scale
        service = self.lift(observed.masked_fill(~obj.mask,0.),obj.edge)
        gap = -self.lift(obj.margin(field),obj.edge)
        cost = self.task.score(obs,self.origin)[0]
        if self.task.goal==Goal.POWER:
            cost = (cost/self.origin.power).log()
        elif self.task.goal==Goal.TEMPERATURE:
            cost = cost/10.
        return Reading(cost,service,gap)


class Predictor(nn.Module):
    def __init__(self,channels):
        super().__init__()
        self.layer = PolynomialBlock(channels,32)

    def forward(self,g):
        return g.activate(self.layer(g,g.static))


def thermal_jet(s,x):
    """Two Newton maps recover the implicit second derivative at the certified root."""
    k = s.chart.to_native(x)[0]/s.chart.lengths[0]
    t = s._equilibrate(k)[0]
    ref = t
    for _ in range(2):
        step = torch.linalg.solve(s.jacobian(t,k),s.balance(t,k))
        t = t.masked_scatter(s.free,t[s.free]-step)
    return (ref+(t-t.detach()))[None]


class Repair:
    """FSNet authors' problem interface. Count every line search and duplicate evaluation."""
    def __init__(self,g,second):
        self.graph,self.second = g,second
        self.trials = []
        self.derivatives = 0

    def eq_resid(self,_,y):
        return y[:,:0]

    def ineq_resid(self,_,y):
        g = self.graph
        ds,obj = g.ds,g.obj
        x = (chart_second_order if self.second else water_shares)(y,ds.chart)
        ds.chart.require_feasible(x)
        g.bills += 1
        if self.second and isinstance(ds,Water):
            value = hydraulic_heads_jet(ds.chart.to_native(x),ds.batch,ds.top)[:,0]
        elif self.second and isinstance(ds,Thermal):
            value = thermal_jet(ds.hot,x)
        else:
            state = ds.observe(x,reference=False).equilibrium.state
            value = state.q.abs() if obj.edge else state.p
        gap = (-obj.direction*(value-obj.limit)/obj.scale).masked_fill(~obj.mask,0.)
        if not gap.isfinite().all():
            raise FloatingPointError("Nonfinite service residual")
        if not self.second:
            self.trials.append(x.detach().clone())
        if y.requires_grad and gap.requires_grad:
            def count(v):
                self.derivatives += 1
                return v
            gap.register_hook(count)
        return gap.relu()


def repair(g,z,author,*,training):
    from experiments.baselines.fsnet_water import SOLVER, DIFF_ITERS, DISTANCE_WEIGHT
    if not g.constraint.any(1).all():
        raise ValueError("Use predictor alone on a service-free problem")
    problem = Repair(g,training)
    y = g.log0+z[:,g.n:]
    cfg = author.LBFGSConfig(**SOLVER)
    if training:
        out = author.hybrid_lbfgs_solve(None,y,problem,max_diff_iter=DIFF_ITERS,config=cfg)
        penalty = DISTANCE_WEIGHT*(out-y).square().sum(1).mean()
        pre = problem.ineq_resid(None,y).square().sum(1).mean()
        if pre.detach()>=1.e3:
            penalty = penalty+10.*pre
    else:
        out = author.nondiff_lbfgs_solve(None,y,problem,config=cfg)
        penalty = 0.
    return g.lift(out-g.log0,True),penalty,problem
