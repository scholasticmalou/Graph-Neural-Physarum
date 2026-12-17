"""Frozen U12 controllers. One equilibrium per state; exact gradients only on hybrid arms."""
import ctypes
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
U11 = Path(os.environ["GENFP_U11"])
sys.path.insert(0, str(U11))
import budget_physics as old
from budget_physics import (tv, batches, tasks, Micro, Thermal, ops, core, U10,
                            digest, read, save, box_softmax, probe)
from budget_gate import seal
from budget_travel import shared
from fields_eval import load
from src.genfp_goal import condition
from src.genfp_response import Equilibrium
from src.genfp_unified import History

SPEC = "GENFP_U12_SWAP_2026-12-16.md"
LIB = ctypes.CDLL(str(HERE/"swap_price.so"))
LIB.invert.argtypes = [ctypes.c_int]*2 + [ctypes.c_void_p]*7
LIB.invert.restype = ctypes.c_int


def exchange(co, x, scores, target, verify=False, native=None):
    args = [v.contiguous() for v in (x,scores,co.lower,co.upper.clamp_max(1.),target)]
    assert all(t.dtype==torch.float64 and t.device.type=="cpu" and t.isfinite().all() for t in args)
    assert target.shape==(len(x),) and (target>=0).all()
    assert x.ndim==2 and all(z.shape==x.shape for z in args[:4])
    out = torch.empty_like(args[0])
    info = x.new_empty(len(x),3)
    err = LIB.invert(*x.shape, *(z.data_ptr() for z in args+[out,info]))
    assert not err, err
    cap, beta, hit = info.unbind(1)
    if native is not None:
        original = (target-tv(native-x)).abs()<=1.e-13
        out[original] = native[original]
        beta[original] = 1.
    co.require_feasible(out)
    achieved = tv(out-x)
    err = (achieved-target.minimum(cap)).abs()
    assert err.max() < 1.e-9, (err.max(),target,achieved,cap)
    if verify:
        scaled = beta.clamp_min(0.)[:,None]*scores
        ref = box_softmax(x.clamp_min(1.e-30).log()+scaled,co)
        torch.testing.assert_close(out[beta>=0],ref[beta>=0],atol=1.e-9,rtol=1.e-9)
    return out,dict(cap=cap,beta=beta,hit=hit.bool(),request=target,got=achieved,err=err)


def log_ratio(x, y):
    return (y.masked_fill(x==0,1.) / x.masked_fill(x==0,1.)).log()


def md_score(x, dx):
    return -.25*dx/dx.abs().amax(1,True).clamp_min(1.e-12)


def frozen(name, kind, block, ds, seed):
    root = U11/"raw"
    m = root/f"{name}.json"
    assert digest(m) == read(root/"complete.json")["files"][name]
    meta = read(m)
    assert digest(m.with_suffix(".npz"))==meta["data"]
    source = meta["blocks"][block]
    assert source["keys"]==ds.keys
    pin = source[f"equal{seed}"]["reference"]
    x,j,ok = shared(name,kind,block,seed,ds.x.shape[1],pin)
    with np.load(m.with_suffix(".npz")) as data:
        gg = [data[block+"/MD/"+k][:16] for k in ("x","j","ok")]
    torch.testing.assert_close(torch.from_numpy(x[0]),ds.x,atol=1.e-12,rtol=0.)
    return tuple(torch.from_numpy(z) for z in (x,j,ok)),tuple(torch.from_numpy(z) for z in gg)


def scene(ds,x):
    """U10 equilibrium, including the reference column if needed."""
    ds.co.require_feasible(x)
    if isinstance(ds,Micro):
        field,obj,r,j = ds.physical(x)
        tr = r.linear_reference(field,ds.g.node_inflow)
        eq = Equilibrium(ds.top,obj,field,tr,r,core.old.passive_mask(ds.g))
        ds.count["ref_col"] += r.calls["reference"]
    elif hasattr(ds,"w"):
        eq,p,u = ds.solve(x,True)
        ds.count["loaded"] += len(x)
        ds.count["ref_col"] += eq.response.calls["reference"]
        return eq,ds.score(p,u)
    else:
        eq,j = ds.solve(x,True)
    nodal = eq.cost_weights if eq.cost_weights is not None else torch.zeros_like(eq.state.p)
    return condition(eq,float(eq.cost_weights is None),nodal),j


def gradient(eq, x):
    # A single transpose on the very same factor used for the neural responses.
    r, obj, state = eq.response,eq.service,eq.state
    w = eq.transport.power_weight[:,None]
    q, drop = state.q, eq.transport.drop
    factor = w/(q*drop).sum(1,True).clamp_min(1.e-20)
    e = factor*drop
    n = r.net(factor*q)+(1.-w)*eq.cost_weights
    m = obj.margin(state,True)
    emergency = (m<0).any(1,True)
    debt = m.clamp_max(0.)*obj.direction/obj.scale
    ge = debt*q.sign() if obj.edge else torch.zeros_like(e)
    gn = torch.zeros_like(n) if obj.edge else debt
    return r.transpose(torch.where(emergency,ge,e),torch.where(emergency,gn,n))*r.pulse(torch.ones_like(x))


def proposed(x, co, y, dx, side, gate=False):
    g = md_score(x,dx)
    z = box_softmax(x.clamp_min(1.e-15).log()+g,co)
    if side=="GN":
        return exchange(co,x,g,tv(y-x),gate,z)
    assert side=="NG"
    return exchange(co,x,log_ratio(x,y),tv(z-x),gate,y)


@torch.no_grad()
def rollout(ds,net,side,ref,gate=False):
    x,history = ds.x,None
    ds.count.clear()
    obs,actions = [],[]
    size=len(x)
    for t in range(16):
        if t==15:
            terminal,_ = probe(ds,x,False)
            obs.append(dict(x=x,j=terminal["j"],ok=terminal["ok"]))
            break
        eq,j = scene(ds,x)
        ok = (eq.service.margin(eq.state,True)>=0).all(1)
        obs.append(dict(x=x,j=j,ok=ok))
        y,h,_ = net(eq,ds.co,x,history)
        dx = gradient(eq,x)
        r=eq.response
        if gate:
            check,d0 = probe(ds,x,True)
            torch.testing.assert_close(d0,dx,rtol=1.e-8,atol=1.e-9)
            torch.testing.assert_close(check["j"],j)
            assert torch.equal(check["ok"],ok)
        if side in ("NN","GG"):
            assert gate
            if side=="NN":
                z = y
            else:
                z = box_softmax(x.clamp_min(1.e-15).log()+md_score(x,dx),ds.co)
        else:
            z,info = proposed(x,ds.co,y,dx,side,gate)
            actions.append(info)
        # Recompute the previous forecast for the actual intervention, no second GRU.
        dy, = r.forward(r.pulse(z-x))
        prediction = eq.service.margin(eq.estimate(dy))
        history = History(h.hidden,h.margin,prediction)
        if side=="NN":
            torch.testing.assert_close(prediction,h.predicted)
        assert r.calls["forward"]==5*size and r.calls["transpose"]==3*size
        x=z
    data = {k:torch.stack([a[k] for a in obs]) for k in obs[0]}
    if actions:
        data.update({k:torch.stack([a[k] for a in actions]) for k in actions[0]})
    if side in ("NN","GG"):
        for k,v in zip(("x","j","ok"),ref):
            torch.testing.assert_close(data[k],v,rtol=1.e-7,atol=1.e-8)
    if not gate:
        assert ds.count["loaded"]==16*size
    return {k:v.numpy() for k,v in data.items()},dict(ds.count,grad=15*size,forward=75*size,transpose=45*size)


@torch.no_grad()
def local(ds,nn,gate=False):
    xseq,jseq,oseq = nn
    ds.count.clear()
    rows = []
    for t in range(15):
        x,y = xseq[t:t+2]
        init,dx = probe(ds,x,True)
        torch.testing.assert_close(init["j"],jseq[t],rtol=1.e-8,atol=1.e-9)
        assert torch.equal(init["ok"],oseq[t])
        g = md_score(x,dx)
        n = log_ratio(x,y)
        z = box_softmax(x.clamp_min(1.e-15).log()+g,ds.co)
        gn,ag = exchange(ds.co,x,g,tv(y-x),gate,z)
        ng,an = exchange(ds.co,x,n,tv(z-x),gate,y)
        d = dict(init=init["j"],ok=init["ok"],n=tv(y-x),g=tv(z-x),
                 hit_g=ag["hit"],hit_n=an["hit"],mass_n=ag["got"],mass_g=an["got"])
        for key,v in (("GN",gn), ("NG",ng), ("GG",z)):
            new,_ = probe(ds,v,False)
            d[key]=new["j"]
            d[key+"_ok"]=new["ok"]
        # If the borrowed TV was outside the ray, compare both at the attainable TV.
        for key,a,other,original,valid in (("NN",n,ag,jseq[t+1],oseq[t+1]),
                                          ("GG",g,an,d["GG"],d["GG_ok"])):
            if other["hit"].any():
                v,_ = exchange(ds.co,x,a,other["got"],gate)
                fixed,_ = probe(ds,v,False)
                original=torch.where(other["hit"],fixed["j"],original)
                valid=torch.where(other["hit"],fixed["ok"],valid)
            d[key]=original
            d[key+"_ok"]=valid
        rows.append(d)
    return {k:torch.stack([a[k] for a in rows]).numpy() for k in rows[0]},dict(ds.count)


def locked():
    assert read(U11/"gate.json")["seal"] == seal()
    assert digest(U11/"raw/complete.json")=="afa1269ae7ba9c93fb725f73715ea4f1457b0ffb56da47608bef40cd78507b2e"
    return {k:digest(HERE/k) for k in (SPEC,"swap_price.cpp","swap_price.so","swap_core.py","swap_gate.py")}
