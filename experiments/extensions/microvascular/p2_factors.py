"""P2-X4: paired local or lab runs of two factors, with an immutable X3 backbone."""
import math
import os
from pathlib import Path
import sys

import torch
from torch import nn

import p2_factors_frozen as ops
from p2_factors_frozen import (old, Flow, nominal, tv, allocate, check_mass,
        targets, propose, solved, sign_secant, objects, count, check_ledger)
from p2_suffix import ROOT, AR, X1, X2, X3, GATE, TOL, T, SCALE, sha, read
from p2_suffix_timing import DELTA, EPS, ETA

HERE = Path(__file__).resolve().parent
PLAN = ROOT/"experiments/protocols/GENFP_MICRO_FACTORS_2026-12-15.md"
OUT = Path(os.environ.get("P2_FACTOR_OUT", AR/"micro_factors_20261215")).resolve()
DATA = AR/"microvascular_protocol/MICROVASCULAR_SPLITS_V1.pt"
CACHE = AR/"micro_p2_train_20261214/events.pt"
ARMS = ("h","sq")
SEEDS = (0,1)
STAGES = {"o":(False,"old"),"p":(True,"old"),"t":(False,"time"),"pt":(True,"time")}
save = old.save
state = old.sha256_tensors


def signature():
    pinned = {PLAN:"45432acf9030e871449d130a34832a9c1a7a390aa2d5c8c3dab2fedb1f585857",
        DATA:"29c74d399eb2a97355c4d9be2ee091659b0bde9e1ec3ef75551e4ecaa21de86d",
        CACHE:"85bab624cfc36203db4cce5f02aeb227a01681c74c02f88c2cee2092d824c029",
        X3/"sealed.json":"c6a97a16eb7087c9206b424f7b4b3c750d5fcecec89e383bc0a12e3681bae591",
        X3/"audited.json":"47331b49b49c045c554969b5cf106889493b5511f5c6f9527f973ca2e8eedf87",
        X3/"finished.json":"32d05957a55d65ef6afdec3ecdc13cb4a459730ed75fe47b0994653dfe7adb3f",
        GATE/"synthetic.json":"9948dd2806645789f1a0f74dab2309aba4f8e45100b7ca054c23afdf46f7f807",
        X1/"finished.json":"fde3eda76010330b560bc95cacd432a03eb868c96cce8fb8c0daf2ad3b80bb14",
        X2/"finished.json":"54db40594bccff012dc0b4426cf52aec1da448ab8cc12530cf387ab46e8a4e2e"}
    for seed,digest in enumerate(read(X3/"audited.json")["lock"]["gates"]["check"]["parent"]["weights"]):
        pinned[GATE/f"damage_gated{seed}/e24.pt"]=digest
    assert all(sha(f)==v for f,v in pinned.items())
    historical=ops.verify_sources()
    for k,v in historical.items():
        assert any((p/(k+".py")).exists() and sha(p/(k+".py"))==v for p in
                   (X1,X2,X3,GATE,CACHE.parent,AR/"micro_p2_precheck_20261214")), k
    files = [Path(__file__),Path(ops.__file__),Path(old.__file__),Path(ops.physics.__file__),
             HERE/"genfp_micro_o.py",HERE/"p2_x_exchange.py",HERE/"p2_suffix_timing.py",HERE/"p2_suffix.py"]
    files.extend(ROOT/"src"/(k+".py") for k in ("genfp_receiver_gnn","neural_physarum_v2",
        "box_softmax","genfp_service_paths","genfp_global_service","physical_observables","determinism"))
    return dict(files={k.name:sha(k) for k in files},numerics=historical,
                sources={k.relative_to(ROOT).as_posix():v for k,v in pinned.items()})


class Frozen(nn.Module):
    def __init__(self,seed):
        super().__init__()
        self.core=old.init(seed)
        self.core.readout=ops.GatedReadout(ops.ContrastReadout(self.core.readout))
        file=GATE/f"damage_gated{seed}/e24.pt"
        self.load_state_dict(torch.load(file,weights_only=True))
        assert state(self.state_dict())==reference("h",seed)["backbone"]
        assert sum(v.numel() for v in self.parameters())==26707
        self.eval().requires_grad_(False)

    def decide(self,g,top,co,x,sol,h):
        self.core.readout.beta=ops.boundary(g,sol)
        return self.core.decide(g,top,co,x,sol,h)


def reference(arm,seed):
    assert arm in ARMS and seed in SEEDS
    r=read(X3/"sealed.json")["entries"][f"{arm}{seed}"]
    assert r["scale"]==SCALE
    return r


def head(seed):
    net=ops.head(seed)
    want=reference("h",seed)["initial"]
    assert reference("sq",seed)["initial"]==want
    if state(net.state_dict())!=want:
        # Recover the single-rounding FP32 uniform initialization used by the lab CPU.
        gen=torch.Generator().manual_seed(121500+seed)
        with torch.no_grad():
            for layer in (net.object[0],net.merge[0]):
                bound=torch.tensor(1/math.sqrt(layer.in_features),dtype=torch.float32)
                for target in (layer.weight,layer.bias):
                    u=torch.rand(target.shape,dtype=torch.float32,generator=gen)
                    target.copy_(((2*u.double()-1)*bound).float())
    assert state(net.state_dict())==want
    return net


def training():
    bundle=torch.load(DATA,weights_only=True)
    assert bundle["schema"]=="genfp_microvascular_protocol_v1"
    graph=old.data(bundle,"train_64")
    assert ops.sample_keys(graph)==read(X3/"finished.json")["setup"]["train_64"]["keys"]
    cache=torch.load(CACHE,weights_only=True)
    assert int(cache["count"].sum())==188
    return graph,cache


def plan(seed):
    files=[X3/f"{a}{seed}/history.json" for a in ARMS]
    assert all(sha(f)==reference(a,seed)["history"] for a,f in zip(ARMS,files,strict=True))
    keys=("step","ids","lr","event","damaged")
    graph,cache=training()
    for i,(a,b) in enumerate(zip(*map(read,files),strict=True)):
        assert a["step"]==i and all(a[k]==b[k] for k in keys)
        ids=torch.tensor(a["ids"])
        slot=torch.zeros_like(ids)
        cnt=cache["count"][ids]
        active=((i//16+ids)%2==1)&(cnt>0)
        slot[active]=1+(i//32)%cnt[active]
        occ=cache["occ"][slot,ids]
        assert occ.nonzero().tolist()==a["event"] and int(occ.sum())*2==a["damaged"]
        init={"Q":cache["flow"][slot,ids]}
        g=ops.paired(graph.slice(ids),init)
        yield {k:a[k] for k in keys}, g, torch.cat((occ,occ)) if occ.any() else None


def objectives(e,p):
    # p is the nonnegative log-deficit. FP64 expm1 stays finite for p <= log(2).
    assert e.shape==p.shape and e.size(0)==T and p.dtype==torch.float64
    assert (p>=0.).all() and (p<=.694).all()
    s=EPS*torch.log1p(torch.expm1(p.flip(0)/EPS).cumsum(0).flip(0))
    n=torch.arange(T,0,-1,device=e.device,dtype=e.dtype)[:,None]
    onset=T-n+torch.sigmoid(e.flip(0).cumsum(0).flip(0)/n)
    h=p.mean(0)
    missing=T+h/(1.+h)
    diff=torch.cat((onset,missing[None])).diff(dim=0)
    def score(g):
        return missing-(g*diff).sum(0)
    return dict(old=e.mean(0)+SCALE*h, time=score(torch.exp(-s/DELTA)),
                tol=score(ETA/(ETA+s)))


def loss(e,p,target):
    if target=="old":
        return e.mean(0)+SCALE*p.mean(0)
    assert target=="time"
    return objectives(e,p)["time"]


def forecast(flow, g, co, x, sol, s, f, uq):
    G, q0 = sol["G"], sol["Q"]
    anchored = (g.fixed_mask & g.node_mask).sum(1)
    assert (anchored >= 1).all()
    gx = nominal(g, co, x)
    safe = gx.masked_fill(~flow.edge, 1.)
    factor = G * sol["dP"] / safe

    def trial(z):
        gz = nominal(g, co, z)
        pulse = (gz - gx) * factor
        q = q0 + flow.response(G, pulse)
        conduct = (G * gz / safe).masked_fill(~flow.edge, 1.)
        assert (conduct > 0).all()
        # The current flow remains feasible when all external injections are fixed.
        q_power = torch.where((anchored == 1)[:, None], q0, q) if uq else q
        power = (q_power.square() / conduct).masked_fill(~flow.edge, 0.).sum(1)
        return pulse, q, power

    us, qs, ps = trial(s)
    uf, qf, pf = trial(f)
    gain = 2 * (ps - pf) / torch.where(ps + pf > 0, ps + pf, 1.)
    return qs, qf, uf - us, gain


def decision(net, arm, flow, g, co, x, sol, s, f, previous, uq):
    assert arm in ARMS
    q = sol["Q"]
    qs, qf, pulse, gain = forecast(flow, g, co, x, sol, s, f, uq)
    _, w, info = targets(flow, q, qs, qf)
    info.pop("rho")  # The previous dose formula and its gate are not head inputs.
    items = objects(flow, q, qs, qf, previous)
    theta = net(items, w, gain, tv(s, f))
    assert torch.isfinite(theta).all() and ((theta >= 0) & (theta <= 1)).all()
    if arm == "sq":
        l = w * sign_secant(qf, qs) / flow.scale
        credit = pulse * flow.transpose(sol["G"], l, False)
        residual = (credit.sum(1) - (l * (qf - qs)).sum(1)).abs()
        assert residual.max() < 1.e-8
        y = allocate(s, f, credit, theta, soft=True)
        info.update(credit=credit, residual=residual)
    else:
        y = (1. - theta[:, None]) * s + theta[:, None] * f
        y = torch.where((tv(s, f) == 0)[:, None], s, y)
    info.update(check_mass(y, s, f, theta), weight=w, features=items, gain=gain,
                source=s, full=f, qs=qs, qf=qf)
    return y, info


def rollout(m, net, arm, g, mask, uq, trace=False):
    flow, co, top = Flow(g), g.coordinates(), ops.topology(g)
    x, h, previous = old.start(g), None, None
    records, controls, power, penalty, feasible = [], [], [], [], []
    for t in range(16):
        sol = solved(g, co, mask, x)
        p, obj = ops.metric(sol, g)
        power.append(p)
        feasible.append(sol["cap_feasible"])
        if trace:
            records.append(dict(x=x, power=p, obj=obj, beta=ops.boundary(g, sol),
                                **{k:sol[k] for k in ("Q", "P", "G", "cap_deficit")}))
        if t:
            penalty.append(ops.pressure(g, sol))
        if t == 15:
            break
        s, f, h = propose(m, g, top, co, x, sol, h)
        x, row = decision(net, arm, flow, g, co, x, sol, s, f, previous, uq)
        # Keep both the per-target trend and the full material/hidden-state graph live.
        previous = row["features"][..., 0]
        controls.append(row)
    p = torch.stack(power)
    e, gap, ok = (p[1:] / p[0]).log(), torch.stack(penalty), torch.stack(feasible)
    assert torch.equal(gap == 0., ok[1:]) and torch.isfinite(e).all() and torch.isfinite(gap).all()
    return e, gap, ok, controls, records
