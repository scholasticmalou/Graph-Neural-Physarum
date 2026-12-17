"""Public physical adapters for the synthetic U3 study. No model selection here."""
from dataclasses import replace
from collections import Counter
import hashlib
import csv
import os
from pathlib import Path
import sys

import torch
import networkx as nx

HERE=Path(__file__).resolve().parent
if not (HERE/"src").exists():
    sys.path.insert(0,str(HERE.parents[1]))
from src.genfp_response import Response, Field, Objects, Equilibrium
from src.genfp_functional import TransportPair
from src.physical_observables import PreparedTopology
from src.material_coordinates import MaterialCoordinates
from src.datasets import generate_delaunay_dataset
from src import hanoi_hydraulics as hw


def tensor(a):
    return torch.as_tensor(a,dtype=torch.float64)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def topology(edges,em,nm,fixed):
    return PreparedTopology(edges.masked_fill(~em[:,None],0),em,nm,fixed,torch.zeros_like(em))


class Electrical:
    def __init__(self,n,gamma,mode):
        g=generate_delaunay_dataset(32,n,n,num_scenarios=2,seed=16129000+n,dtype=torch.float64)
        self.n,self.mode,self.label=n,mode,f"{mode}_{gamma}"
        self.keys=[f"e{n}_{i}" for i in range(32)]
        em=g.edge_mask
        length=g.lengths.masked_fill(~em,1.)
        self.co=MaterialCoordinates(length,(length*em).sum(1),em,gamma,.25,2.)
        self.x=self.co.to_shares(torch.ones_like(length))
        bc=torch.zeros((32,n),dtype=torch.float64)
        bc[:,:2]=1.
        self.top=topology(g.edge_index,em,g.node_mask,torch.zeros_like(g.node_mask))
        self.A=self.top.full_incidence(torch.float64)
        self.loads=torch.zeros_like(bc)
        self.count=Counter()
        def set_bc(ids):
            fixed=torch.zeros_like(g.node_mask)
            fixed[:,ids]=True
            self.top=replace(self.top,fixed=fixed)
            self.base=bc.masked_fill(~fixed,0.)
        set_bc([0,1,2,3])
        initial=self.solve(self.x,False)[0].state
        self.loads=(self.A.transpose(1,2)@initial.q[:,:,None]).squeeze(2)
        self.loads[:,4:]=0.
        self.count.clear()
        set_bc(dict(D=[0,1,2,3],M=[0,3],N=[0])[mode])
        torch.testing.assert_close(self.solve(self.x,False)[0].state.q,initial.q,atol=1e-9,rtol=1e-9)
        self.count.clear()

    def solve(self,x,reference):
        self.co.require_feasible(x)
        k=self.co.to_native(x).masked_fill(~self.top.edge_mask,0.)/self.co.lengths
        slope=k/(self.co.exponent*x.masked_fill(~self.top.edge_mask,1.))
        r=Response(self.top,k,slope,slope,None)
        rhs=self.loads.masked_fill(~self.top.free,0.)-r.net(k*r.drop(self.base))
        p=self.base+torch.cholesky_solve(rhs[:,:,None],r.L).squeeze(2)
        dp=r.drop(p)
        r.multiplier=dp
        q=k*dp
        torch.testing.assert_close(r.net(q),self.loads.masked_fill(~self.top.free,0.),atol=1e-9,rtol=1e-9)
        self.count["loaded"]+=len(x)
        z=Field(q,p)
        pair=r.linear_reference(z,self.loads) if reference else TransportPair(q,dp,q,dp)
        self.count["ref_col"]+=r.calls["reference"]
        obj=Objects(True,torch.zeros_like(self.top.edge_mask),torch.zeros_like(q),torch.ones_like(q))
        return Equilibrium(self.top,obj,z,pair,r,self.top.admissible_closure),(q*dp).sum(1)


class Water:
    def __init__(self,n,head):
        self.n,self.label=n,f"head{head}"
        self.keys=[f"w{n}_{i}" for i in range(16)]
        g=hw.generate_synthetic_water_dataset(16,n,n,num_scenarios=1,seed=16134000+n,dtype=torch.float64)
        fixed=g.effective_res_mask()
        bc=fixed.double()*100
        for i in range(16):
            graph=nx.Graph()
            graph.add_edges_from(g.edge_index[i,:,g.edge_mask[i]].T.tolist())
            dist=nx.single_source_shortest_path_length(graph,int(g.res_idx[i]))
            farthest=max(range(n),key=lambda j:(dist[j],-j))
            fixed[i,farthest]=True
            bc[i,farthest]=head
        self.g=replace(g,res_mask=fixed,res_heads_node=bc,demands=g.demands.masked_fill(fixed[:,None],0.))
        self.empty=replace(self.g,demands=torch.zeros_like(g.demands)) if head!=100 else None
        self.co=MaterialCoordinates(g.lengths,g.budget,g.edge_mask,hw.HANOI_COST_GAMMA,hw.HANOI_D_MIN,
                                    hw.HANOI_D_MAX,coefficient=hw.HANOI_COST_COEFF)
        lengths=g.lengths.masked_fill(~g.edge_mask,0.)
        self.x=lengths/lengths.sum(1,True)
        self.top=topology(g.edge_index,g.edge_mask,g.node_mask,fixed)
        self.count=Counter()

    def solve(self,x,reference):
        self.co.require_feasible(x)
        d=self.co.to_native(x)
        g=self.g
        sol=hw.solve_hazen_williams(d,g)
        p,q,dp=[sol[k][:,0] for k in ("H","Q","dH")]
        self.count["loaded"]+=len(x)
        if self.empty is not None and reference:
            ref=hw.solve_hazen_williams(d,self.empty)
            q0,dp0=ref["Q"][:,0],ref["dH"][:,0]
            self.count["ref_full"]+=len(x)
        else:
            q0,dp0=torch.zeros_like(q),torch.zeros_like(dp)
        resist=hw._compute_resistance_coeff(d,g.lengths,g.roughness,g.edge_mask)
        loss,_,k=hw._headloss_and_deriv_q(sol["Q"],resist,g.edge_mask)
        denom=x.masked_fill(~g.edge_mask,1.)
        a=k[:,0]*hw.HW_KAPPA/(self.co.exponent*denom)
        r=Response(self.top,k[:,0],a,a,loss[:,0])
        torch.testing.assert_close(loss[:,0],dp,atol=1e-7,rtol=1e-7)
        torch.testing.assert_close(r.drop(p),dp,atol=1e-7,rtol=1e-7)
        torch.testing.assert_close(r.net(q),-g.demands[:,0],atol=1e-8,rtol=1e-7)
        obj=Objects(False,self.top.free,torch.full_like(p,30.),torch.full_like(p,70.),1.,1.e-4)
        pair=TransportPair(q,dp,q0,dp0)
        return Equilibrium(self.top,obj,Field(q,p),pair,r,self.top.admissible_closure),sol["diss_kw"][:,0]


class Thermal:
    def __init__(self,net,graph,condition,load,node):
        from panel import ThermalSystem
        self.n,self.label=len(net.heat),f"{condition}_{load}"
        self.keys=[graph]
        self.node=node
        self.system=ThermalSystem(net)
        self.empty=ThermalSystem(replace(net,heat=(0.,)*self.n))
        self.co=self.system.chart
        self.x=tensor(net.lengths)[None]/net.budget
        nm=torch.ones((1,self.n),dtype=torch.bool)
        self.top=topology(torch.tensor(net.edges).T[None],self.co.edge_mask,nm,~self.system.free[None])
        self.count=Counter()

    def solve(self,x,reference):
        model=self.system
        z=model.solve(x[0])
        q,p=z.conduction[None],z.temperature[None]
        k=self.co.to_native(x)/self.co.lengths
        slope=k/x
        r=Response(self.top,k,slope,slope,(model.A@p[0])[None],4*model.rad*p.pow(3))
        self.count.update(loaded=1,newton=z.iterations)
        if reference:
            cold=self.empty.solve(x[0])
            self.count.update(ref_full=1,ref_newton=cold.iterations)
            pair=TransportPair(q,r.drop(p),cold.conduction[None],r.drop(cold.temperature[None]))
        else:
            pair=TransportPair(q,r.drop(p),q,r.drop(p))
        valid=model.limit.isfinite()[None]
        limit=model.limit[None].masked_fill(~valid,0.)
        obj=Objects(False,valid,limit,torch.full_like(p,10.),-1.,1.e-6)
        assert z.ok==bool((obj.margin(Field(q,p),True)>=0).all())
        coef=(model.heat/model.heat.sum())[None]/10.
        return Equilibrium(self.top,obj,Field(q,p),pair,r,self.top.admissible_closure,coef),z.mean_rise[None]


def thermal_inputs():
    base=Path(os.environ["THERMAL_DATA"])
    sys.path.insert(0,str(base/"experiments/extensions/thermal"))
    from panel import encode, generate, sha
    loc=Path(os.environ["THERMAL_WITNESS"])/"report/GENFP_THERMAL_CONFLICT_2026-12-16_LOCATIONS.csv"
    with loc.open() as fh:
        ids={v["graph"]:int(v["node"]) for v in csv.DictReader(fh)}
    manifest=base/"output/input_manifest.csv"
    assert digest(manifest)=="5c369dc70f1b256c81721e2bc6ffe5ccc8c9886cb9322681eae14a308648811a"
    with manifest.open() as fh:
        dev=[r for r in csv.DictReader(fh) if r["split"]=="dev"]
    assert len(dev)==96 and len(ids)==24
    for row in dev:
        key,cond=row["graph_id"],row["condition_id"]
        wl,_,data,net=next(t for t in generate(int(row["seed"]),int(row["n"])) if t[1]==cond)
        assert wl==row["wl"] and sha(encode(data))==row["sha256"]
        j=ids[key]
        limit=list(net.limit)
        limit[j]=305.
        for watts in (36,72):
            case=replace(net,heat=tuple(watts*q/36 for q in net.heat),limit=tuple(limit))
            yield case,key,cond,watts,j
