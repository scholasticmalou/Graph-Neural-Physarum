"""P2-X synthetic receipt. All proposals use the sealed P2-G readout once per state."""
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
import json
from multiprocessing import get_context
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
GATE=ROOT.parent/"bioai_micro_gate_20261215_zG0kiG"
sys.path.insert(0,str(GATE))
from p2_gate_fit import base,old,verified,load,sha,state,read,save,MATCH,SEEDS,project,solve,meter
import p2_assess as frozen
from p2_certify import validate
from p2_x_exchange import Flow,choose,tv,equal_move,sign_secant

PLAN=ROOT/"GENFP_MICRO_EXCHANGE_2026-12-15.md"
SPLITS=(*frozen.SPLITS,*frozen.EVENTS)
METHODS=("shared","half","sparse","exact")
POWER=base.physics.POWER_NW_PER_NL_MMHG_MIN
SOURCE={"sealed.json":"f889385103b32aadc55bde940e3d3847e8db63033d95247980bec6212f7d87ca",
        "synthetic.json":"9948dd2806645789f1a0f74dab2309aba4f8e45100b7ca054c23afdf46f7f807",
        "p2_gate_fit.py":"54c99294e332f1978ed834efd1c56c2bb9cda4875801d07c883c01125cc05ae5"}


def signature():
    assert verified()==read(GATE/"sealed.json")["lock"]
    for k,v in SOURCE.items():
        assert sha(GATE/k)==v
    assert frozen.signature()==read(base.ROOT/"synthetic.json")["signature"]
    return dict(previous=SOURCE,protocol=sha(PLAN),code=sha(Path(__file__)),
                exchange=sha(ROOT/"p2_x_exchange.py"),validate=sha(base.ROOT/"p2_certify.py"))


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
    return base.physics.conductance_nl_min_mmhg(co.to_native(x),g.lengths,g.hematocrit,
                                               g.edge_mask,in_vivo=g.in_vivo)[0]


def preview(flow,g,co,x,sol,s,f):
    return flow.sparse(s,f,sol,nominal(g,co,x),nominal(g,co,s),nominal(g,co,f))


def propose(m,g,top,co,x,sol,h):
    a,h=m.decide(g,top,co,x,sol,h)
    w=m.core.readout.base(h).squeeze(-1)
    shared=(3*w.tanh()).masked_fill(~g.edge_mask,0.)
    return project(x,shared,co),project(x,a,co),h


def raises(fn):
    try:
        fn()
    except (ValueError,AssertionError):
        return
    raise AssertionError("invalid control passed")


def sanity(device):
    def arr(v):
        return torch.tensor([v],dtype=torch.float64,device=device)
    s=arr([.1,.1,.4,.4])
    f=arr([.3,.3,.2,.2])
    c=arr([.2,-.2,-.5,.1])
    raises(lambda:choose(s+.01,f,c))
    raises(lambda:choose(s,arr([.4,.4,.3,-.1]),c))
    raises(lambda:choose(s,f,c*torch.nan))
    y,gain=choose(s,f,c)
    torch.testing.assert_close(y,arr([.3,.1,.4,.2]))
    torch.testing.assert_close(gain,arr([.5])[0])
    torch.testing.assert_close(choose(s,f,-c)[0],s+f-y)
    torch.testing.assert_close(choose(s,f,c*0)[0],(s+f)/2)
    torch.testing.assert_close(choose(s,s,c*0)[0],s)
    f2=arr([.2,.4,.1,.3])
    torch.testing.assert_close(choose(s,f2,c)[0],arr([.2,.2,.3,.3]))
    z,_=equal_move(s,f,(s+f)*.5)
    torch.testing.assert_close(z,(s+f)*.5)
    z,_=equal_move(s,f,s)
    torch.testing.assert_close(z,s)
    q0,q1=arr([1,0,-2,-2,-1]),arr([-2,0,2,-2,-3])
    torch.testing.assert_close(sign_secant(q1,q0)*(q1-q0),q1.abs()-q0.abs())
    def toy(a,b):
        return SimpleNamespace(node_mask=arr([1,1]).bool(),edge_mask=arr([1,0]).bool(),
             edge_index=torch.tensor([[[0,0],[1,0]]],device=device),fixed_mask=arr([a,b]).bool(),
             capillary_mask=arr([1,0]).bool(),q_min_capillary=arr([.2,0]))
    raises(lambda:Flow(toy(0,0)))
    for both in (0,1):
        fl=Flow(toy(1,both))
        z=fl.transpose(arr([2,0]),arr([1.,0]),True)
        torch.testing.assert_close(z,arr([both,0]))


def reorder(g,idx):
    names=("lengths","edge_mask","hematocrit","capillary_mask","q_min_capillary","d_init")
    return replace(g,edge_index=g.edge_index[:,:,idx],**{k:getattr(g,k)[:,idx] for k in names})


@torch.no_grad()
def gate(device):
    stamp=signature()
    sanity(device)
    training=base.data()
    tr,occ=base.material_batch(training,base.events(),"damage_cond",0,base.batch_plan(0,"damage_cond")[0][0],device)
    assert occ is not None and occ.any()
    cases=[]
    m=load("damage_gated",0).to(device)
    with count() as costs:
        for g in (tr,base.control(training.slice(torch.arange(4)).to(device),
                     solve0(training.slice(torch.arange(4)).to(device)),(0,3))):
            mask=occ if g is tr else None
            co=g.coordinates()
            x=old.start(g)
            cm=Flow(g)
            now=solve(g,co,x,mask)
            s,f,_=propose(m,g,base.topology(g),co,x,now,None)
            ss,sf=[solve(g,co,r,mask) for r in (s,f)]
            y,z=cm.full(s,f,ss,sf)
            with patch.object(torch.linalg,"solve",side_effect=AssertionError("R queried a solve")):
                yc,w=preview(cm,g,co,x,now,s,f)
            for value in (y,yc,(s+f)*.5,s+f-y):
                co.require_feasible(value)
                assert not value[~g.edge_mask].any()
            assert tv(y,(s+f)*.5).max()>1.e-8
            index=torch.arange(x.shape[1]-1,-1,-1,device=device)
            g2=reorder(replace(g,edge_index=g.edge_index.flip(1)),index)
            oc2=None if mask is None else mask[:,index]
            co2=g2.coordinates()
            cm2=Flow(g2)
            a,b,c=[solve(g2,co2,value[:,index],oc2) for value in (x,s,f)]
            y2,z2=cm2.full(s[:,index],f[:,index],b,c)
            yc2,w2=preview(cm2,g2,co2,x[:,index],a,s[:,index],f[:,index])
            for v1,v2 in ((y,y2),(yc,yc2),(z["credit"],z2["credit"]),(w["credit"],w2["credit"])):
                torch.testing.assert_close(v1[:,index],v2,rtol=1.e-6,atol=1.e-9)
            cases.append(dict(n=g.batch_size,exact=y.cpu().tolist(),sparse=yc.cpu().tolist(),
                              residual=float(z["residual"].max()),approx_residual=float(w["residual"].max())))
    assert costs["equilibria"]==4+12*6 and costs["adjoints"]==24
    costs["toy_adjoints"]=2
    save(ROOT/f"gate_{device}.json",dict(signature=stamp,cases=cases,costs=costs,device=device,
                                        torch=str(torch.__version__)))
    print("PASS",device,costs,flush=True)


def solve0(g):
    return solve(g,g.coordinates(),old.start(g))


def ready():
    a,b=[read(ROOT/f"gate_{d}.json") for d in ("cpu","cuda")]
    assert a["signature"]==b["signature"]==signature()
    for p,q in zip(a["cases"],b["cases"],strict=True):
        for k in ("exact","sparse"):
            np.testing.assert_allclose(p[k],q[k],atol=1.e-9,rtol=1.e-6)
    return dict(signature=a["signature"],tests=[sha(ROOT/f"gate_{d}.json") for d in ("cpu","cuda")])

if __name__=="__main__":
    torch.set_num_threads(1)
    if sys.argv[1]=="check":
        print("VERIFIED",ready())
    else:
        assert sys.argv[1] in ("cpu","cuda")
        gate(sys.argv[1])
