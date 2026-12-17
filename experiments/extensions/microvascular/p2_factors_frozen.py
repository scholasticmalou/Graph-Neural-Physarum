"""Portable X3 numerical definitions. Checked against pinned historical sources by verify_sources.

The archived executables import absolute lab paths at load time. Only their pure
numerics are bound here; none of the old dispatch, training or holdout entry points.
"""
import hashlib
import json
from collections import Counter
from contextlib import contextmanager
from dataclasses import fields, replace
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import run_micro_o as old
from genfp_micro_o import physics, topology, solve, metric, project
from p2_x_exchange import Flow, sign_secant, tv

TOL=1.e-6
DELTA=.02
POWER=physics.POWER_NW_PER_NL_MMHG_MIN
SOURCES={
    "p2_check": "meter injections flow_boundary pressure",
    "p2_policy": "boundary ContrastReadout control combine paired",
    "p2_gate_fit": "GatedReadout",
    "p2_x_core": "count nominal propose reorder",
    "p2_x_run": "compress solved exact_state",
    "p2_x2": "dose targets EntropicSide soft_side allocate check_mass",
    "p2_learn": "Acceptance head objects check_ledger",
    "p2_assess": "sample_keys write_packet",
    "p2_certify": "validate"
}


@contextmanager
def meter():
    # Count actual direct solves, including those reached through the old rollout.
    stats=Counter()
    native=physics.solve_microvascular_flow
    def counted(diam,g,*args,**kwargs):
        stats["calls"]+=1
        stats["systems"]+=g.batch_size
        result=native(diam,g,*args,**kwargs)
        assert torch.isfinite(result["P"]).all() and result["mass_residual"].max()<1.e-8
        stats["mass_max"]=max(stats["mass_max"],float(result["mass_residual"].detach().max()))
        return result
    with patch.object(physics,"solve_microvascular_flow",counted):
        yield stats


def injections(g,sol):
    return (sol["Q"][:,None] @ topology(g).full_incidence(torch.float64)).squeeze(1)


def flow_boundary(g,initial,anchor=0):
    """Prescribe x0 terminal currents once. Never recompute after a proposed move."""
    assert not g.node_inflow.any() and g.fixed_mask[:,anchor].all()
    flow=injections(g,initial).detach()
    assert flow.masked_fill(g.fixed_mask,0.).abs().max()<1e-8
    fixed=torch.zeros_like(g.fixed_mask)
    fixed[:,anchor]=True
    return replace(g,fixed_mask=fixed,bc_pressure=g.bc_pressure.masked_fill(~fixed,0.),
                   node_inflow=flow.masked_fill(~g.fixed_mask | fixed,0.))


def pressure(g,sol):
    cap=g.edge_mask & g.capillary_mask
    short=(g.q_min_capillary-sol["Q"].abs()-TOL).relu()
    r=(short/g.q_min_capillary.clamp_min(.1)).masked_fill(~cap,0.)
    return torch.log1p(r.amax(1))


@torch.no_grad()
def boundary(g,sol):
    b=injections(g,sol)
    fixed=b.masked_fill(~g.fixed_mask,0.)
    total=b.relu().sum(1)
    governed=torch.minimum(fixed.relu().sum(1),(-fixed).relu().sum(1))
    beta=2*governed/total.clamp_min(1.e-15)-1
    return torch.where(total>1.e-15,beta.clamp(-1.,1.),0.)


class ContrastReadout(nn.Module):
    def __init__(self,base):
        super().__init__()
        self.base=base
        self.delta=nn.Parameter(base.weight.new_zeros(33))
        self.beta=None

    @property
    def weight(self):
        return self.base.weight

    def forward(self,h):
        assert self.beta is not None
        common=self.base(h)
        change=F.linear(h,self.delta[:32][None],self.delta[32:])
        return common+self.beta[:,None,None]*change


def control(g,initial,ids):
    """Multiple pressure terminals; the others keep their initial external injection."""
    fixed=torch.zeros_like(g.fixed_mask)
    fixed[:,list(ids)]=True
    assert (g.fixed_mask | ~fixed).all() and len(ids)>0
    return replace(g,fixed_mask=fixed,bc_pressure=g.bc_pressure.masked_fill(~fixed,0.),
                   node_inflow=injections(g,initial).detach().masked_fill(~g.fixed_mask | fixed,0.))


def combine(a,b):
    return replace(a,**{f.name:torch.cat((getattr(a,f.name),getattr(b,f.name)))
                        for f in fields(a) if isinstance(getattr(a,f.name),torch.Tensor)})


def paired(g,initial,repeat=False):
    n=flow_boundary(g,initial)
    return combine(g,g if repeat else n)


class GatedReadout(ContrastReadout):
    def __init__(self,previous):
        super().__init__(previous.base)
        self.delta=previous.delta
        self.gate=nn.Parameter(torch.zeros_like(self.delta))
        self.capture=None

    def forward(self,h):
        w=self.base(h)
        raw=self.beta[:,None,None]*F.linear(h,self.delta[None,:32],self.delta[32:])
        openness=torch.sigmoid(F.linear(h,self.gate[None,:32],self.gate[32:]))
        if self.capture is not None:
            self.capture(w,raw,openness)
        return w+openness*raw


@contextmanager
def count():
    native=torch.linalg.solve
    total=Counter()
    def counted(a,b,*args,**kw):
        assert a.ndim==b.ndim==3 and b.size(2)==1 and a.size(0)==b.size(0)
        total["all_systems"]+=a.size(0)
        return native(a,b,*args,**kw)
    with patch.object(torch.linalg,"solve",counted),meter() as states:
        yield total
    total["equilibria"]=states["systems"]
    total["adjoints"]=total["all_systems"]-total["equilibria"]
    total["peak_mass"]=states["mass_max"]


def nominal(g,co,x):
    return physics.conductance_nl_min_mmhg(co.to_native(x),g.lengths,g.hematocrit,
                                               g.edge_mask,in_vivo=g.in_vivo)[0]


def propose(m,g,top,co,x,sol,h):
    a,h=m.decide(g,top,co,x,sol,h)
    w=m.core.readout.base(h).squeeze(-1)
    shared=(3*w.tanh()).masked_fill(~g.edge_mask,0.)
    return project(x,shared,co),project(x,a,co),h


def reorder(g,idx):
    names=("lengths","edge_mask","hematocrit","capillary_mask","q_min_capillary","d_init")
    return replace(g,edge_index=g.edge_index[:,:,idx],**{k:getattr(g,k)[:,idx] for k in names})


def compress(items):
    return {k:torch.stack([r[k] for r in items]) for k in items[0]}


def solved(g,co,occ,y):
    co.require_feasible(y)
    return solve(g,co,y,occ)


def exact_state(d,t,flow):
    z={k:d[k][t] for k in ("P","Q","G")}
    z["dP"]=flow.drop(z["P"])
    z["dissipation"]=(z["Q"]*z["dP"]).sum(1)
    torch.testing.assert_close(z["dissipation"]*POWER,d["power"][t],atol=1.e-10,rtol=1.e-10)
    return z


def dose(current,shared,full):
    a=(DELTA-torch.minimum(current,full))/DELTA
    rho=torch.sigmoid(a)
    return (torch.sigmoid(-a)+rho*torch.sigmoid((full-shared)/DELTA)).clamp(0.,1.),rho


def targets(flow,q0,qs,qf):
    margins=torch.stack([(q.abs()-flow.min)/flow.scale for q in (q0,qs,qf)],dim=1)
    masked=margins.masked_fill(~flow.cap[:,None],torch.inf)
    low=masked.amin(2)
    theta,rho=dose(*low.unbind(1))
    # Include the entire second-place tie. Sorting cannot silently name a preferred pipe.
    cutoff=masked.sort(2).values[:,:,min(1,masked.size(2)-1)]
    u=margins.amin(1)
    selected=flow.cap&((u<0)|(masked<=cutoff[:,:,None]+1.e-12).any(1))
    x=-u/DELTA
    logw=torch.where(x < -32.,x,F.softplus(x.clamp_min(-32.),threshold=40.).log())
    weight=logw.masked_fill(~selected,-torch.inf).softmax(1)
    assert selected.any(1).all() and torch.isfinite(weight).all()
    return theta,weight,dict(rho=rho,m0=low[:,0],ms=low[:,1],mf=low[:,2],
                              members=selected,neff=weight.square().sum(1).reciprocal())


class EntropicSide(torch.autograd.Function):
    """One water level per sign and graph. VJP includes the moving mass target."""
    @staticmethod
    def forward(ctx,b,u,theta):
        total=b.sum(1,keepdim=True)
        t=theta[:,None]
        active=(total>0)&(t>0)&(t<1)
        # Solve for the smaller of selected and rejected mass to avoid loss of precision.
        complement=t>.5
        v=torch.where(complement,-u,u)
        frac=torch.where(active,torch.minimum(t,1.-t),.5)
        shift=frac.log()-torch.log1p(-frac)
        left=v.amin(1,keepdim=True)-shift
        right=v.amax(1,keepdim=True)-shift
        for _ in range(72):
            mid=.5*(left+right)
            high=(b*torch.sigmoid(v-mid)).sum(1,keepdim=True)>frac*total
            left=torch.where(high,mid,left)
            right=torch.where(high,right,mid)
        a=v-(left+right)*.5
        logit=torch.where(complement,-a,a)
        p=torch.where(active,torch.sigmoid(logit),t)
        ctx.save_for_backward(b,p,t,active,logit)
        return b*p

    @staticmethod
    def backward(ctx,grad):
        b,p,t,active,logit=ctx.saved_tensors
        # Normalized derivatives remain well defined even when endpoint tails round to 0/1.
        log_slope=-F.softplus(logit)-F.softplus(-logit)
        logmass=torch.where(b>0,b,1.).log().masked_fill(b<=0,-torch.inf)
        weights=torch.where(active,logmass+log_slope,0.).softmax(1)
        avg=torch.where(active,(grad*weights).sum(1,keepdim=True),0.)
        db=grad*p-(p-t)*avg
        du=torch.where(active,b*log_slope.exp()*(grad-avg),0.)
        dt=avg*b.sum(1,keepdim=True)
        return db,du,dt[:,0]


def soft_side(b,score,theta):
    total=b.sum(1,keepdim=True)
    norm=torch.where(total>0,total,1.)
    mean=(b*score).sum(1,keepdim=True)/norm
    centered=(score-mean).masked_fill(b<=0,0.)
    tau=.1*((centered.square()*b).sum(1,keepdim=True)/norm+1.e-16).sqrt()
    return EntropicSide.apply(b,centered/tau,theta)


def allocate(s,f,credit,theta,soft=False):
    assert s.shape==f.shape==credit.shape and theta.shape==(s.size(0),)
    assert ((theta>=0)&(theta<=1)).all() and torch.isfinite(credit).all()
    assert all((v>=0).all() and (v.sum(1)-1).abs().max()<1.e-12 for v in (s,f))
    d=f-s
    score=credit/torch.where(d!=0,d.abs(),1.)
    assert soft
    fn=soft_side
    pos=fn(d.relu(),score,theta)
    neg=fn((-d).relu(),score,theta)
    y=s+pos-neg
    y=torch.where(theta[:,None]==0,s,torch.where(theta[:,None]==1,f,y))
    # At exactly zero exchange, no ranking or arbitrary score should enter the answer.
    return torch.where(tv(s,f)[:,None]==0,s,y)


def check_mass(y,s,f,theta):
    total=tv(s,f)
    assert torch.isfinite(y).all() and (y.sum(1)-1.).abs().max()<3.e-12
    assert (y>=torch.minimum(s,f)-1.e-13).all() and (y<=torch.maximum(s,f)+1.e-13).all()
    err=torch.maximum((tv(y,s)-theta*total).abs(),(tv(y,f)-(1-theta)*total).abs())
    u=2*theta*(1-theta)*total
    dist=tv(y,s+(f-s)*theta[:,None])
    assert err.max()<3.e-12 and (dist<=u+3.e-12).all()
    return dict(B=total,theta=theta,dist=dist,room=u,err=err)


class Acceptance(nn.Module):
    def __init__(self):
        super().__init__()
        self.object = nn.Sequential(nn.Linear(6, 16), nn.SiLU())
        self.merge = nn.Sequential(nn.Linear(18, 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.merge[-1].weight)
        nn.init.zeros_(self.merge[-1].bias)
        self.register_buffer("scales", torch.tensor([.20, .05, .20, .20, .05, .05],
                                                     dtype=torch.double))
        assert sum(p.numel() for p in self.parameters()) == 433

    def encode(self, items, weights, gain, mass):
        assert items.shape == (*weights.shape, 6) and gain.shape == mass.shape == weights.shape[:1]
        latent = self.object(items / torch.hypot(items, self.scales))
        pooled = (latent * weights[..., None]).sum(1)
        pair = torch.stack((gain, mass), 1)
        return torch.cat((pooled, pair / torch.hypot(pair, pair.new_tensor([.05, .01]))), 1)

    def forward(self, items, weights, gain, mass):
        return self.merge(self.encode(items, weights, gain, mass)).squeeze(1).sigmoid()


def head(seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(121500 + seed)
        return Acceptance().double()


def objects(flow, current, qs, qf, previous):
    m, ms, mf = [((q.abs() - flow.min) / flow.scale).masked_fill(~flow.cap, 0.)
                 for q in (current, qs, qf)]
    trend = torch.zeros_like(m) if previous is None else m - previous
    return torch.stack((m, trend, ms, mf, mf - ms, mf - m), -1)


def check_ledger(ledger, n):
    assert ledger["all_systems"] == ledger["equilibria"] == 16 * n
    assert ledger["adjoints"] == 0 and ledger["peak_mass"] < 1.e-8


def sample_keys(g):
    keys=[]
    for i in range(g.batch_size):
        h=hashlib.sha256()
        nodes=g.node_mask[i]
        edges=g.edge_mask[i]
        for t in (g.coords[i,nodes],g.edge_index[i,:,edges],g.lengths[i,edges]):
            h.update(t.contiguous().numpy().tobytes())
        keys.append(h.hexdigest())
    return keys


def write_packet(path,data,info):
    tmp=path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,meta=json.dumps(info,allow_nan=False),
                        **{k:v.detach().numpy() for k,v in data.items()})
    tmp.replace(path)


def validate(packet,g,occ,side,meta):
    def tensor(key):
        return torch.from_numpy(packet[("" if side=="real" else side+"_")+key])
    x,p,q,conductance,cost,power,beta,short,targets=map(tensor,
        ("x","P","Q","G","obj","power","beta","cap_deficit","tgt"))
    c=g.coordinates()
    assert x.size(0)==16 and x.size(1)==g.batch_size
    torch.testing.assert_close(x[0],old.start(g),rtol=0,atol=1e-12)
    assert torch.equal(targets,g.capillary_mask&g.edge_mask)
    for row in x:
        c.require_feasible(row)
    native=torch.stack([c.to_native(v) for v in x])
    if occ is not None:
        native=torch.where(occ,(native*.05).clamp_min(1.5),native)
    law,_=physics.conductance_nl_min_mmhg(native,g.lengths,g.hematocrit,g.edge_mask,in_vivo=g.in_vivo)
    torch.testing.assert_close(law,conductance,rtol=1e-10,atol=1e-11)
    u,v=(ij[None].expand(16,-1,-1) for ij in g.edge_index.unbind(1))
    dp=p.gather(2,u)-p.gather(2,v)
    torch.testing.assert_close(q,dp*law,rtol=1e-10,atol=1e-11)
    net=torch.zeros_like(p).scatter_add(2,u,q).scatter_add(2,v,-q)
    fixed=g.fixed_mask.clone()
    if side in ("N","M"):
        fixed[:,1:]=False
        if side=="M":
            fixed[:,3]=True
        injection=net[0].masked_fill(~g.fixed_mask,0.)
    else:
        injection=g.node_inflow
    torch.testing.assert_close(p[:,fixed],g.bc_pressure[fixed].expand(16,-1),rtol=1e-10,atol=1e-9)
    err=(net-injection).masked_fill(fixed[None],0.).abs().max()
    assert err<1.e-7
    f=net.masked_fill(~fixed[None],0.)
    b=2*(torch.minimum(f.relu().sum(2),(-f).relu().sum(2))/net.relu().sum(2))-1
    torch.testing.assert_close(b,beta,rtol=0,atol=1e-9)
    demand=g.q_min_capillary-q.abs()
    torch.testing.assert_close(demand.relu().masked_fill(~targets[None],0.),short)
    physical=(p*net).sum(2)*physics.POWER_NW_PER_NL_MMHG_MIN
    torch.testing.assert_close(physical,power,rtol=1e-9,atol=1e-9)
    d=demand/g.q_min_capillary.clamp_min(.1)
    rawpen=(.05*torch.logaddexp(torch.zeros_like(d),d/.05)).square().masked_fill(~targets[None],0.).sum(2)
    torch.testing.assert_close(power+500*rawpen,cost,atol=1e-6,rtol=1e-9)
    assert meta["calls"]["systems"]==16*g.batch_size
    return float(err)


def verify_sources():
    """Confirm every copied numerical definition, allowing only the local bindings."""
    import ast
    root=Path(__file__).resolve().parent
    def blocks(text):
        return {n.name:ast.dump(n) for n in ast.parse(text).body
                if isinstance(n,(ast.ClassDef,ast.FunctionDef))}
    current=blocks(Path(__file__).read_text(encoding="utf8"))
    sig={}
    for module,items in SOURCES.items():
        raw=(root/(module+".py")).read_bytes()
        text=raw.decode("utf8").replace("base.ContrastReadout","ContrastReadout")
        text=text.replace("base.physics.","physics.")
        text=text.replace("fn=soft_side if soft else hard_side","assert soft\n    fn=soft_side")
        previous=blocks(text)
        assert all(previous[k]==current[k] for k in items.split()),module
        sig[module]=hashlib.sha256(raw).hexdigest()
    return sig
