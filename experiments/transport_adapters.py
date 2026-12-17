"""Single-state transport adapters. No historical checkpoints, data generation or model code."""
from dataclasses import replace
import math

import torch

from src import hanoi_hydraulics as hw
from src.genfp import Observation
from src.genfp_functional import TransportPair
from src.genfp_response import Equilibrium, Field, Objects, Response
from src.physical_observables import PreparedTopology, prepare_topology

from .extensions.microvascular import microvascular_physics as mv
from .extensions.microvascular.p2_passive import passive_mask
from .extensions.thermal.thermal_physics import ThermalSystem, SERVICE_TOL


def single_state(scenarios, failure_weight=0.):
    if scenarios != 1:
        raise ValueError("Expected one state per graph; multi-demand aggregation is not implemented")
    if failure_weight != 0.:
        raise ValueError("Expected a fixed state, not an N-1 failure ensemble")


def _topology(edges, edge_mask, nodes, fixed):
    return PreparedTopology(edges.masked_fill(~edge_mask[:, None], 0), edge_mask,
                            nodes, fixed, torch.zeros_like(edge_mask))


def _match_chart(chart, batch):
    if not (torch.equal(chart.edge_mask, batch.edge_mask)
            and torch.equal(chart.lengths[batch.edge_mask], batch.lengths[batch.edge_mask])
            and torch.equal(chart.budget, batch.budget)):
        raise ValueError("Physical geometry or material budget mismatch")


class Linear:
    """Linear transport at fixed potentials and/or specified injections."""

    @classmethod
    def from_batch(cls, batch, chart, initial, *, failure_weight=0.):
        single_state(batch.demands.shape[2], failure_weight)
        _match_chart(chart,batch)
        loads = batch.demands[:,:,0].double()
        return cls(chart,initial,prepare_topology(batch),torch.zeros_like(loads),loads)

    def __init__(self, chart, initial, topology, fixed_values, loads, *, service=None, nodal=None):
        self.chart, self.initial, self.top = chart, initial, topology
        if (loads.shape != topology.node_mask.shape or fixed_values.shape != loads.shape
                or not torch.equal(topology.edge_mask,chart.edge_mask)):
            raise ValueError("Expected one nodal field and matching edge support per graph")
        if (fixed_values.masked_select(~topology.fixed)!=0).any():
            raise ValueError("Only fixed nodes can supply boundary potentials")
        self.base, self.loads, self.nodal = fixed_values, loads, nodal
        self.service = service if service is not None else Objects(
            True, torch.zeros_like(chart.edge_mask), torch.zeros_like(initial), torch.ones_like(initial))

    def observe(self, x, *, reference):
        top, co = self.top, self.chart
        k = co.to_native(x).masked_fill(~top.edge_mask,0.)/co.lengths.masked_fill(~top.edge_mask,1.)
        a = k/(co.exponent*x.masked_fill(~top.edge_mask,1.))
        r = Response(top,k,a,a,None)
        rhs = self.loads.masked_fill(~top.free,0.) - r.net(k*r.drop(self.base))
        p = self.base + torch.cholesky_solve(rhs[...,None],r.L).squeeze(2)
        r.multiplier = dp = r.drop(p)
        q = k*dp
        field = Field(q,p)
        pair = r.linear_reference(field,self.loads) if reference else TransportPair(q,dp,q,dp)
        eq = Equilibrium(top,self.service,field,pair,r,torch.zeros_like(top.edge_mask),self.nodal)
        potential = None if self.nodal is None else (p*self.nodal).sum(1)*10
        return Observation(eq,(q*dp).sum(1),potential)


class Water:
    """One demand condition, possibly multiple fixed heads and elevation-dependent service."""
    def __init__(self, batch, chart, initial, *, head_scale, failure_weight=0.):
        single_state(batch.num_scenarios,failure_weight)
        _match_chart(chart,batch)
        if not math.isfinite(head_scale) or head_scale<=0:
            raise ValueError("A positive head scale in meters is required")
        self.batch,self.chart,self.initial = batch,chart,initial
        fixed = batch.effective_res_mask()
        self.top = _topology(batch.edge_index,batch.edge_mask,batch.node_mask,fixed)
        heads = batch.effective_res_heads(dtype=torch.float64)
        different = heads.masked_fill(~fixed,-torch.inf).amax(1) != heads.masked_fill(~fixed,torch.inf).amin(1)
        self.empty = replace(batch,demands=torch.zeros_like(batch.demands)) if different.any() else None
        limit = batch.effective_h_min(dtype=torch.float64)
        self.service = Objects(False,self.top.free,limit,torch.full_like(limit,head_scale),1.,1.e-4)

    def observe(self,x,*,reference):
        g = self.batch
        d = self.chart.to_native(x)
        sol = hw.solve_hazen_williams(d,g)
        p,q,dp = [sol[k][:,0] for k in ("H","Q","dH")]
        count = 0
        if reference and self.empty is not None:
            ref = hw.solve_hazen_williams(d,self.empty)
            q0,dp0 = ref["Q"][:,0],ref["dH"][:,0]
            count = len(x)
        else:
            q0,dp0 = torch.zeros_like(q),torch.zeros_like(dp)
        resistance = hw._compute_resistance_coeff(d,g.lengths,g.roughness,g.edge_mask)
        loss,_,k = hw._headloss_and_deriv_q(sol["Q"],resistance,g.edge_mask)
        a = k[:,0]*hw.HW_KAPPA/(self.chart.exponent*x.masked_fill(~g.edge_mask,1.))
        r = Response(self.top,k[:,0],a,a,loss[:,0])
        eq = Equilibrium(self.top,self.service,Field(q,p),TransportPair(q,dp,q0,dp0),
                         r,torch.zeros_like(g.edge_mask))
        return Observation(eq,sol["diss_kw"][:,0],reference_solves=count)


class Microvascular:
    """The fixed damaged state may be specified; it is not a forecast of future faults."""
    def __init__(self,batch,initial,*,occlusion=None):
        self.chart,self.initial,self.batch = batch.coordinates(),initial,batch
        if occlusion is not None and (occlusion.shape!=batch.edge_mask.shape or
                                      occlusion.dtype!=torch.bool or (occlusion & ~batch.edge_mask).any()):
            raise ValueError("Invalid persistent occlusion mask")
        self.occlusion = occlusion
        self.top = _topology(batch.edge_index,batch.edge_mask,batch.node_mask,batch.fixed_mask)
        self.passive = passive_mask(batch)
        self.service = Objects(True,batch.edge_mask & batch.capillary_mask,batch.q_min_capillary,
                               batch.q_min_capillary.clamp_min(.1),1.,1.e-6)

    def _slopes(self,d,g,x):
        # The two one-sided diameter derivatives differ at occlusion and viscosity cutoffs.
        mask = self.batch.edge_mask
        raw = d if self.occlusion is None else d*torch.ones_like(d).masked_fill(self.occlusion,.05)
        dia = raw.clamp_min(1.5)
        def viscosity(v):
            return mv.apparent_viscosity_cp(v,self.batch.hematocrit,in_vivo=self.batch.in_vivo)
        mu,dm = torch.func.jvp(viscosity,(dia,),(torch.ones_like(dia),))
        base = g/(2*x.masked_fill(~mask,1.))
        right = base*(4-dia*dm/mu)
        left = torch.where(dia==2.,4*base,right)
        return left.masked_fill(raw<=1.5,0.),right.masked_fill(raw<1.5,0.)

    def observe(self,x,*,reference):
        d = self.chart.to_native(x)
        sol = mv.solve_microvascular_flow(d,self.batch,occluded_edge_mask=self.occlusion)
        q,dp = sol["Q"],sol["dP"]
        field = Field(q,sol["P"])
        r = Response(self.top,sol["G"],*self._slopes(d,sol["G"],x),dp)
        pair = r.linear_reference(field,self.batch.node_inflow) if reference else TransportPair(q,dp,q,dp)
        eq = Equilibrium(self.top,self.service,field,pair,r,self.passive)
        return Observation(eq,sol["dissipation"]*mv.POWER_NW_PER_NL_MMHG_MIN)


class Thermal:
    """One steady conduction-radiation graph with a heat-weighted mean temperature rise."""
    def __init__(self,network,initial):
        self.initial = initial
        n = len(network.heat)
        if sum(network.heat)<=0:
            raise ValueError("Positive source power required for the temperature task")
        self.hot = ThermalSystem(network,device=initial.device)
        self.cold = ThermalSystem(replace(network,heat=(0.,)*n),device=initial.device)
        self.chart = self.hot.chart
        fixed = ~self.hot.free[None]
        edges = torch.as_tensor(network.edges,device=initial.device).T[None]
        self.top = _topology(edges,self.chart.edge_mask,torch.ones_like(fixed),fixed)
        valid = self.hot.limit.isfinite()[None]
        limit = self.hot.limit[None].masked_fill(~valid,0.)
        self.service = Objects(False,valid,limit,torch.full_like(limit,10.),-1.,SERVICE_TOL)

    def observe(self,x,*,reference):
        s = self.hot
        hot = s.solve(x[0])
        q,p = hot.conduction[None],hot.temperature[None]
        k = self.chart.to_native(x)/self.chart.lengths
        r = Response(self.top,k,k/x,k/x,(s.A@p[0])[None],4*s.rad*p.pow(3))
        dp = r.drop(p)
        if reference:
            cold = self.cold.solve(x[0])
            pair = TransportPair(q,dp,cold.conduction[None],r.drop(cold.temperature[None]))
        else:
            pair = TransportPair(q,dp,q,dp)
        coef = (s.heat/s.heat.sum())[None]/10.
        eq = Equilibrium(self.top,self.service,Field(q,p),pair,r,torch.zeros_like(q,dtype=torch.bool),coef)
        return Observation(eq,(q*dp).sum(1),hot.mean_rise[None],int(reference))
