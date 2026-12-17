"""Frozen X7. Record the policy computation without altering the policy inputs."""
from contextlib import contextmanager, nullcontext
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from p2_factors import (ROOT, AR, X3, Frozen, head, reference, sha, read, save,
                        ops, count, check_ledger, rollout, objectives, state, signature)
from p2_factors_admit import census
from p2_factors_eval import panels
from p2_factors_refine import refine, BOUND
from p2_passive import passive_mask,certified_path_inputs

STEM="GENFP_MICRO_TRACE_2026-12-15"
PLAN=ROOT/"experiments/protocols"/(STEM+".md")
HERE=Path(__file__).parent
OUT=AR/"micro_trace_20261215"
X5=AR/"micro_passive_20261215"
X4=AR/"micro_factors_20261215"
JOBS=("h0","h1","sq0","sq1")
SPLITS=("event_id_24","event_ood_42")


def lock():
    gate=read(X5/"gate.json")
    assert sha(PLAN)=="1e5a9e3dbaad298411a246fda061eff7c11f57f8ee1191d43e325fc6f7e7e62c"
    assert sha(X5/"gate.json")=="944d6490a278752ff9bf51801682a5ce9ab8fec04d5b9cc8cfe733f5945c3702"
    assert sha(X5/"verified.json")=="b229bff07626d2ce582b40ab417a3f9f195f5cab7db784665d650d2256b9b224"
    assert sha(X5/"a_done.json")=="c7a84b889b186ee2620fabbd3236e8253023317db7d2081a0faf526bd6bf5a09"
    assert sha(X4/"sealed.json")=="d81c873e267b371bb082f0fef7448079fe75b2dc2d3447e3b8ecb6e42f3641b1"
    assert signature()==gate["lock"]["data"]
    for p,h in gate["lock"]["code"].items():
        assert sha(HERE/p)==h
    return dict(plan=sha(PLAN),physics=gate["lock"],x4=sha(X4/"sealed.json"),
                x5=sha(X5/"verified.json"),act=sha(Path(__file__)),guard=sha(HERE/"p2_factors_refine.py"),
                torch=str(torch.__version__))


def models(key,dev):
    seed=int(key[-1])
    m=Frozen(seed).to(dev)
    h=head(seed).requires_grad_(False).eval().to(dev)
    p=head(seed).requires_grad_(False).eval()
    prev=read(X4/"sealed.json")["runs"]["p_"+key]
    check=X4/("p_"+key)/"e24.pt"
    assert sha(check)==prev["weight"]
    p.load_state_dict(torch.load(check,map_location="cpu",weights_only=True))
    p=p.to(dev)
    assert state(m.state_dict())==prev["backbone"]==reference(key[:-1],seed)["backbone"]
    assert state(p.state_dict())==prev["state"] and state(h.state_dict())==prev["initial"]
    return m,h,p


def digests(nets):
    return [state(m.state_dict()) for m in nets]


def monitor_gru(cell,inputs):
    u,h=inputs
    ix,iz,inc=F.linear(u,cell.weight_ih,cell.bias_ih).chunk(3,1)
    hx,hz,hn=F.linear(h,cell.weight_hh,cell.bias_hh).chunk(3,1)
    reset=torch.sigmoid(ix+hx)
    retain=torch.sigmoid(iz+hz)
    proposal=torch.tanh(inc+reset*hn)
    return reset,retain,proposal,retain*h+(1-retain)*proposal


@contextmanager
def taps(m,graph):
    raw={}
    hooks=[]
    def put(k,y):
        raw.setdefault(k,[]).append(y)
    def attach(module,callback):
        hooks.append(module.register_forward_hook(callback))
    def branch(k):
        sequence=[]
        def record(module,inputs,outputs):
            sequence.append(1)
            if len(sequence)%2==1:
                if k==1:
                    put("edge0",inputs[0])
                    put("node0",inputs[1])
                put(f"edge{k}",outputs[0])
                put(f"node{k}",outputs[1])
        return record
    core=m.core
    def start(module,inputs):
        obs=inputs[0]
        assert not inputs[3].any()
        put("raw_edge",obs.edge)
        put("raw_node",obs.node)
    hooks.append(core.register_forward_pre_hook(start))
    def paths(module,inputs,out):
        put("path_node",out[0])
        put("path_edge",out[1])
    attach(core.service_paths,paths)
    def summary(module,inputs,out):
        put("four",inputs[0])
        put("broadcast",out)
    attach(core.summary.net,summary)
    for i,layer in enumerate(core.layers,1):
        attach(layer,branch(i))
    def memory(cell,inputs,result):
        r,z,n,h=monitor_gru(cell,inputs)
        torch.testing.assert_close(result,h,atol=1.e-11,rtol=1.e-10)
        for k,a in (("gru_in",inputs[0]),("prev",inputs[1]),("reset",r),("retain",z),
                    ("candidate",n),("current",result)):
            put(k,a.reshape(*graph.edge_mask.shape,-1).masked_fill(~graph.edge_mask[...,None],0.))
    attach(core.memory,memory)
    def decision(module,inputs,output):
        put("joint",output)
        put("beta",module.beta)
        put("ungoverned",F.linear(inputs[0],module.delta[None,:32],module.delta[32:]))
    def parts(w,contrast,openness):
        put("common",w)
        put("contrast",contrast)
        put("openness",openness)
    attach(core.readout,decision)
    assert core.readout.capture is None
    core.readout.capture=parts
    try:
        yield raw
    finally:
        core.readout.capture=None
        for h in hooks:
            h.remove()


@contextmanager
def guard():
    native=ops.physics.solve_microvascular_flow
    records=[]
    calls=[]
    def solve(d,g,**kw):
        y=native(d,g,**kw)
        t=len(calls)
        calls.append(None)
        if not (y["mass_residual"]>=BOUND).any():
            return y
        new,k=refine(y,g,d,kw.get("occluded_edge_mask"))
        for i in (y["mass_residual"]>=BOUND).nonzero().flatten().tolist():
            records.append(dict(index=i,t=t,before=float(y["mass_residual"][i]),after=float(new["mass_residual"][i]),
                           n=k,flow=float((y["Q"][i]-new["Q"][i]).abs().max())))
        return new
    with patch.object(ops.physics,"solve_microvascular_flow",solve):
        yield records
    assert len(calls)==16


def readhead(module,items,weights,gain,volume):
    scale=lambda z,c:z/torch.hypot(z,c)
    normalized=scale(items,module.scales)
    each=module.object(normalized)
    pool=(each*weights[...,None]).sum(2)
    aux=torch.stack((gain,volume),dim=-1)
    joint=torch.cat((pool,scale(aux,aux.new_tensor([.05,.01]))),-1)
    feature=module.merge[:-1](joint)
    value=module.merge[-1](feature).squeeze(-1)
    return dict(encoded=each,pooled=pool,joint=joint,feature=feature,value=value)


@torch.no_grad()
def observe(nets,key,g,mask,policy,trace=True,kick=None):
    m,zero,trained=nets
    net=trained if policy=="p" else zero
    device=next(m.parameters()).device
    fixed=passive_mask(g).to(device)
    graph,occ=g.to(device),mask.to(device)
    pristine=digests(nets)
    if device.type=="cuda":
        torch.cuda.synchronize()
    tic=perf_counter()
    history=[]
    if kick is not None:
        assert policy=="z" and not trace
        when,change=kick
        when=when.to(device)
        def shift(module,args,theta):
            assert (theta==.5).all()
            now=len(history)
            history.append(now)
            return theta+(when==now).to(theta)*change
        hook=net.register_forward_hook(shift)
    try:
        with certified_path_inputs(m,fixed),guard() as records,count() as ledger,(
             taps(m,graph) if trace else nullcontext()) as raw:
            e,p,ok,controls,frames=rollout(m,net,key[:-1],graph,occ,True,True)
    finally:
        if kick is not None:
            hook.remove()
    if device.type=="cuda":
        torch.cuda.synchronize()
    elapsed=perf_counter()-tic
    check_ledger(ledger,g.batch_size)
    assert digests(nets)==pristine
    d=ops.compress(frames)
    a=ops.compress(controls)
    valid=g.edge_mask&g.capillary_mask
    out=dict(**d,**a,ok=ok,rho=p,energy=e)
    if trace:
        assert not history and all(len(v)==15 for v in raw.values())
        u=ops.compress([{k:x[i] for k,x in raw.items()} for i in range(15)])
        torch.testing.assert_close(u["contrast"],u["beta"][...,None,None]*u["ungoverned"])
        torch.testing.assert_close(u["joint"],u["common"]+u["contrast"]*u["openness"],
                                   atol=1.e-12,rtol=1.e-11)
        em=graph.edge_mask[None,...,None]
        torch.testing.assert_close(u["gru_in"],(u["edge2"]+u["broadcast"][:,:,None]).masked_fill(
            ~em,0.),atol=1.e-12,rtol=1.e-11)
        assert not u["prev"][0].any()
        torch.testing.assert_close(u["prev"][1:],u["current"][:-1],rtol=0.,atol=0.)
        out.update({"m_"+k:v for k,v in u.items()})
        for tag,net0 in (("z",zero),("p",trained)):
            snap=readhead(net0,a["features"],a["weight"],a["gain"],a["B"])
            out.update({tag+"_"+k:v for k,v in snap.items()})
            if tag==policy:
                torch.testing.assert_close(snap["value"].sigmoid(),a["theta"],rtol=0,atol=1.e-12)
    else:
        assert kick is None or len(history)==15
    assert all(torch.isfinite(v).all() for v in out.values())
    arrays={k:v.transpose(0,1).contiguous().cpu().numpy() for k,v in out.items()}
    arrays.update(target=valid.numpy(),support=fixed.cpu().numpy(),eligible=g.edge_mask.numpy(),
                  floor=g.q_min_capillary.numpy(),ends=g.edge_index.numpy(),
                  loss=objectives(e,p)["time"].cpu().numpy())
    return arrays,dict(seconds=elapsed,ledger=dict(ledger),corrections=records,weights=pristine)
