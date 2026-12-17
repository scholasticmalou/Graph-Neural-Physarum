"""P2 training-only wrapper around the immutable MicroO graph and pressure/flow solver."""
import csv
import json
import math
from dataclasses import fields, replace
from pathlib import Path
from statistics import median
import sys
import torch
from torch import nn
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parent
PRE=Path("/mnt/data01/Zhangxuheng/bioai_p2audit_20261214_ZjvDrH")
sys.path.insert(0,str(PRE))
from p2_check import (BASE, SEAL, old, data, model, metric, solve, topology, project,
    meter, pressure, injections, flow_boundary, state, sha, read, save, physics, TOL, gates)

PLAN=ROOT/"GENFP_MICRO_P2_TRAIN_2026-12-14.md"
GRAD=ROOT/"GENFP_MICRO_P2_PRECHECK_2026-12-14_GRAD.csv"
assert sha(GRAD)=="34bf7dc4405f18640450c63b5e1e20a752f4763429f87b59b25a7682c0d5d0a5"
with GRAD.open(encoding="utf8") as fp:
    ratios=[float(v["e"])/float(v["p"]) for v in csv.DictReader(fp)
            if v["side"]=="D" and float(v["p"])>0]
SCALE=median(ratios)
assert len(ratios)==35 and abs(SCALE-8.53475510259025)<1.e-12
STAGES={"A":("anchor","absolute"),"B":("repeat","joint","contrast"),
        "C":("damage","damage_cond")}
ARMS=sum(STAGES.values(),())
COND=("contrast","damage_cond")
OCC=("damage","damage_cond")
SEEDS=(0,1)
PHASE={arm:k for k,arms in STAGES.items() for arm in arms}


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


class Policy(nn.Module):
    def __init__(self,arm,s):
        super().__init__()
        self.core=old.init(s)
        self.initial=state(self.core.state_dict())
        assert self.initial==SEAL[str(s)]["initial"]
        self.conditional=arm in COND
        if self.conditional:
            self.core.readout=ContrastReadout(self.core.readout)
        self.silent=False
        assert sum(t.numel() for t in self.parameters())==26641+33*self.conditional

    def decide(self,g,top,co,x,sol,h):
        if self.conditional:
            beta=boundary(g,sol)
            self.core.readout.beta=beta if not self.silent else torch.zeros_like(beta)
        return self.core.decide(g,top,co,x,sol,h)

    def readout(self):
        r=self.core.readout
        return (r.base.weight,r.base.bias,r.delta) if self.conditional else (r.weight,r.bias)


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


def costs(m,g,occ=None,anchors=False):
    hist=list(old.rollout(m,g,occ))
    steps=(5,10,15) if anchors else range(1,16)
    base=hist[0].power.detach()
    e=torch.stack([(hist[t].power/base).log() for t in steps])
    p=torch.stack([pressure(g,hist[t].sol) for t in steps])
    ok=torch.stack([hist[t].sol["cap_feasible"] for t in steps])
    assert torch.equal(p==0,ok) and torch.isfinite(e).all() and torch.isfinite(p).all()
    return e.mean(0),p.mean(0),ok[-1],hist


def batch_plan(seed,arm):
    prior=read(BASE/f"o{seed}"/"history.json")
    ordered=[]
    for ep in range(24):
        if PHASE[arm]=="A":
            idx=prior[ep]["order"]
            width=8
        else:
            perm=prior[ep-ep%2]["order"]
            idx=perm[32*(ep%2):32*(ep%2+1)]
            width=4
        for step,ids in enumerate(torch.tensor(idx).split(width)):
            ordered.append((ids,prior[ep]["updates"][step]["lr"]))
    assert len(ordered)==192
    return ordered


def material_batch(train,cache,arm,i,ids,device="cpu"):
    g=train.slice(ids)
    if PHASE[arm]=="A":
        return g.to(device),None
    # Index zero is intact. Each event record carries its own start-state currents.
    slot=torch.zeros_like(ids)
    if arm in OCC:
        cycle=i//16
        count=cache["count"][ids]
        active=((cycle+ids)%2==1)&(count>0)
        slot[active]=1+(cycle//2)%count[active]
    occ=cache["occ"][slot,ids]
    init={"Q":cache["flow"][slot,ids]}
    pair=paired(g,init,arm=="repeat").to(device)
    return pair,torch.cat((occ,occ)).to(device) if occ.any() else None


def signatures():
    assert sha(PRE/"p2_check.py")=="53c8f78a53d4e4025730a9728041cbefcafba5b9e1344d4a2563215ce481d4a5"
    gates()
    sources=[Path(__file__),ROOT/"p2_fit.py",PLAN,GRAD,PRE/"p2_check.py",BASE/"sealed.json",
             BASE/"o0"/"e24.pt",BASE/"o1"/"e24.pt"]
    return {str(f):sha(f) for f in sources}


@torch.no_grad()
def setup_events():
    import networkx as nx
    folder=ROOT/"events.pt"
    assert not folder.exists()
    g=data()
    co=g.coordinates()
    x=old.start(g)
    count=torch.zeros(64,dtype=torch.long)
    occ=torch.zeros((4,*g.edge_mask.shape),dtype=torch.bool)
    with meter() as prep:
        rows=physics.select_thrombosis_events(g,top_k_per_graph=3)
        for row in rows:
            j,k=row["graph_idx"],row["occluded_edge"]
            a,b=g.edge_index[j,:,k].tolist()
            net=nx.Graph(g.edge_index[j,:,g.edge_mask[j]].T.tolist())
            net.remove_edge(a,b)
            assert nx.is_connected(net) and g.edge_mask[j,k] and not g.capillary_mask[j,k]
            count[j]+=1
            occ[count[j],j,k]=True
        flow=[]
        for i,mask in enumerate(occ):
            sol=solve(g,co,x,mask if i else None)
            n=flow_boundary(g,sol)
            other=solve(n,co,x,mask if i else None)
            for key in ("P","Q","dissipation","cap_deficit"):
                torch.testing.assert_close(sol[key],other[key],atol=1e-8,rtol=1e-9)
            assert torch.equal(~sol["cap_feasible"],mask.any(1))
            assert (sol["max_cap_deficit"][mask.any(1)]>1e-3).all()
            flow.append(sol["Q"])
    assert len(rows)==int(count.sum()) and len(rows)>0
    assert len({(v["graph_idx"],v["occluded_edge"]) for v in rows})==len(rows)
    assert torch.equal(occ.sum(2).sum(0),count)
    torch.save(dict(occ=occ,count=count,flow=torch.stack(flow)),folder)
    save(ROOT/"events.json",dict(rows=rows,counts=count.tolist(),calls=prep,
             cache=sha(folder),source=signatures(),scale=SCALE,version=str(torch.__version__)))
    print("TRAIN EVENTS",len(rows),torch.bincount(count).tolist(),prep,flush=True)


def events():
    summary=read(ROOT/"events.json")
    assert summary["source"]==signatures() and summary["cache"]==sha(ROOT/"events.pt")
    return torch.load(ROOT/"events.pt",weights_only=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    setup_events()
