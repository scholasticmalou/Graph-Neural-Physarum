"""Nominal water: replay W1 -> M -> O -> Plain training inputs without using teacher weights."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time

import torch
from torch import nn
from experiments.baselines import fsnet_water as fs
from experiments.baselines.pinet_projection import pinet_project
from src.genfp_global_service import service_features
from src.genfp_service_paths import signals
from src.genfp_water_load_observation import load_slots,varying_reservoir_heads
from src.neural_physarum_v2 import _EdgeNodeLayer, _mlp, uniform_native_shares
from src.physical_observables import STATE_DIM, NODE_DIM, hydraulic_batch, prepare_topology
from src.hanoi_hydraulics import WaterNetworkBatch, solve_hazen_williams, track_gga_calls
from src.determinism import enable_strict_determinism,sha256_file
from run_genfp_water_w1 import verify_panels
from train_demand_release import ADAPTER, fields, water_score, blocks
from run_neural_physarum_v2 import _write_json

ROOT=Path(__file__).resolve().parent
PLAIN=Path("/mnt/data01/Zhangxuheng/bioai_single_o_20261214_lPCuBe")
A=fs.load_author_solver(ROOT/"fsnet_author/utils/lbfgs.py")


def read(path):
    return json.loads(Path(path).read_text())


def schedule(s):
    w1=read(f"archived_w1/probe{s}/run.json")
    margin=read(f"prior/out/margin{s}/manifest.json")
    o=read(f"prev/out/both{s}/history.json")
    pl=read(PLAIN/f"plain{s}/history.json")
    assert w1["panel_sha256"]==sha256_file("panels.pt")
    items=[]
    for order in w1["order"]:
        assert sorted(order)==list(range(64))
        for j in range(0,64,8):
            for h in (0,1):
                items.append(("W1", h, None, None, order[j:j+8]))
    assert len(items)==384
    for r in margin["history"]:
        for j in range(0,64,8):
            for h in (0,1):
                items.append(("M",h,r["task"],r["order"][j:j+8],r["replay"][j:j+8]))
    assert len(items)==576
    for r in o:
        for b in r["updates"]:
            assert b["loose"]==b["strict"]
            items.append(("O",b["head"],r["task"],b["strict"],b["normal"]))
    assert len(items)==960
    for r in pl:
        items.append(("plain",r["head"],r["task"],r["ids"],r["nom"]))
    assert len(items)==1152 and all(a[1:]==b[1:] for a,b in zip(items[384:576],items[960:],strict=True))
    return items


def inputs(row,nom,stress,device):
    stage,h,task,ids,ns=row
    g=nom[h].slice(torch.tensor(ns))
    x=uniform_native_shares(ADAPTER.coordinates(g))
    yield "nominal",g.to(device),x.to(device)
    if ids is not None:
        r=stress[h]
        idx=torch.tensor(ids)
        lo=WaterNetworkBatch(**r["graph"]).slice(idx)
        start=r["x"][idx].to(device)
        yield task,replace(lo,h_min_node=r[task][idx]).to(device),start
        if stage in ("O","plain"):
            yield "loose",lo.to(device),start


@torch.no_grad()
def public(g,c,t,x):
    obs=fields(g,c,t,x)
    q,dh=obs.hydraulic_pair
    empty=x.new_zeros((*x.shape,2))
    ids=varying_reservoir_heads(g).nonzero().flatten()
    if ids.numel():
        subset=hydraulic_batch(g,t).slice(ids)
        zerog=replace(subset,demands=torch.zeros_like(subset.demands))
        sol=solve_hazen_williams(c.to_native(x)[ids],zerog,call_tag="empty_load")
        empty[ids]=load_slots(q[ids],dh[ids],sol["Q"],sol["dH"],zerog.edge_mask)
    local,route=signals(obs.service_state,t,"both")
    glob=service_features(obs.service_margin,t.free)
    edge=torch.cat((obs.edge[...,:STATE_DIM],empty,route,glob[:,None].expand(-1,x.size(1),-1)),dim=-1)
    node=torch.cat((obs.node[...,:NODE_DIM],local),dim=-1)
    return edge,node


class Predictor(nn.Module):
    """The two one-shot adapters share the same graph encoding; no history or fault inputs."""
    def __init__(self):
        super().__init__()
        self.edge=_mlp(STATE_DIM+8,32,32)
        self.node=_mlp(NODE_DIM+1,32,32)
        self.layers=nn.ModuleList(_EdgeNodeLayer(32) for _ in range(2))
        self.output=nn.Linear(32,1)
        nn.init.normal_(self.output.weight,std=1e-3)
        nn.init.zeros_(self.output.bias)

    def forward(self,g,c,t,x):
        e,n=public(g,c,t,x)
        e=self.edge(e).masked_fill(~t.edge_mask[...,None],0.)
        n=self.node(n).masked_fill(~t.node_mask[...,None],0.)
        for layer in self.layers:
            e,n=layer(e,n,t)
        return self.output(e).squeeze(-1).masked_fill(~t.edge_mask,0.)


def predict(m,method,g,x,train):
    c,t=ADAPTER.coordinates(g),prepare_topology(g)
    c.require_feasible(x,atol=1e-10)
    with torch.set_grad_enabled(train):
        v=m(g,c,t,x)
        if method=="pi":
            y=x+2*v/t.edge_mask.sum(1,keepdim=True)
            stats=[]
            z=pinet_project(y,c,stats_box=stats,require_fixed_point=True)
            return z,0.,stats[0]
        raw=x.masked_fill(~t.edge_mask,1.).log()+3*v.tanh()
    problem=fs.WaterRepair(c,hydraulic_batch(g,t),t,second_order=train)
    cfg=A.LBFGSConfig(**fs.SOLVER)
    if train:
        y=A.hybrid_lbfgs_solve(None,raw,problem,max_diff_iter=fs.DIFF_ITERS,config=cfg)
        reg=fs.DISTANCE_WEIGHT*(y-raw).square().sum(-1).mean()
        pre=problem.ineq_resid(None,raw).square().sum(-1)
        if pre.detach().mean()>=1e3:
            reg=reg+10.*pre.mean()
    else:
        y=A.nondiff_lbfgs_solve(None,raw,problem,config=cfg)
        reg=0.
    return fs.water_shares(y,c),reg,0


def init(method,s,device):
    enable_strict_determinism(3+100*s)
    assert ADAPTER.lambda_fail==0
    assert read(ROOT/"fs_native.json")["qp_gate"] and len(read(ROOT/"parity.json"))==2
    m=Predictor().double().to(device)
    return m,verify_panels(Path("panels.pt"),"cpu")[0]["train"],blocks("train"),schedule(s)


def optimizer(m,method):
    if method=="pi":
        return torch.optim.AdamW(m.parameters(),lr=.0025,weight_decay=.0001)
    return torch.optim.Adam(m.parameters(),lr=.0005)


def update(m,opt,method,row,nom,stress,device):
    start=time.monotonic()
    opt.zero_grad(set_to_none=True)
    groups=list(inputs(row,nom,stress,device))
    log=[]
    with track_gga_calls() as calls:
        for tag,g,x in groups:
            c=ADAPTER.coordinates(g)
            out,reg,it=predict(m,method,g,x,True)
            c.require_feasible(out.detach(),atol=1e-8)
            obj=water_score(out,c,g,ADAPTER)["total"]
            loss=obj.log().mean()+reg
            assert torch.isfinite(loss)
            (loss/len(groups)).backward()
            log.append((tag,loss.item(),it))
    norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return dict(loss=log,grad=float(norm),calls=calls.to_dict(),seconds=time.monotonic()-start)


def check(method,device):
    m,n,r,plan=init(method,0,device)
    opt=optimizer(m,method)
    seen=[]
    for j in (0,1,384,385,417,576,609):
        row=plan[j]
        res=update(m,opt,method,row,n,r,device)
        assert res["grad"]>0 and res["calls"]["n1_calls"]==0
        seen.append(res)
        print(method,device,j,round(res["seconds"],3),res["calls"]["nominal_calls"],res["loss"],flush=True)
    # A public state of the challenge must differ from the uniform design.
    tag,g,x=list(inputs(plan[385],n,r,device))[1]
    assert not torch.equal(x,uniform_native_shares(ADAPTER.coordinates(g)))
    m.eval()
    with track_gga_calls() as calls:
        y,_,_=predict(m,method,g,x,False)
        ADAPTER.coordinates(g).require_feasible(y.detach(),atol=1e-8)
    assert calls.n1_calls==0 and calls.other_calls==1
    _write_json(Path(f"{method}_{device}_cost.json"),dict(points=seen,calls=calls.to_dict(),
          params=sum(t.numel() for t in m.parameters()),training=sha256_file(__file__),
          schedules=[hashlib.sha256(json.dumps(schedule(i)).encode()).hexdigest() for i in (0,1)]))


def train(method,seed):
    gate=read(f"{method}_cpu_cost.json")
    other=read(f"{method}_cuda_cost.json")
    for key in ("training","params","schedules"):
        assert gate[key]==other[key]
    assert gate["training"]==sha256_file(__file__)
    m,n,r,plan=init(method,seed,"cpu")
    plan_sha=hashlib.sha256(json.dumps(plan).encode()).hexdigest()
    assert gate['schedules'][seed]==plan_sha
    assert len(plan)==1152
    root=Path(method+str(seed))
    root.mkdir(exist_ok=True)
    history=[]
    start=0
    opt=None
    if (root/"progress.pt").exists():
        saved=torch.load(root/"progress.pt",weights_only=True)
        assert saved["gate"]==gate["training"] and saved["plan"]==plan_sha
        m.load_state_dict(saved["net"])
        opt=optimizer(m,method)
        opt.load_state_dict(saved["opt"])
        history=saved["history"]
        start=len(history)
    for i in range(start,len(plan)):
        if i in (0,384,576,960):
            opt=optimizer(m,method)
        step=update(m,opt,method,plan[i],n,r,"cpu")
        history.append(step)
        if (i+1)%16==0:
            tmp=root/"running.tmp"
            torch.save(dict(net=m.state_dict(),opt=opt.state_dict(),plan=plan_sha,
                       gate=gate["training"],history=history),tmp)
            tmp.replace(root/"progress.pt")
            print(method,seed,i+1,plan[i][0],sum(z["seconds"] for z in history),step["loss"],flush=True)
    assert len(history)==1152 and sum(len(z["loss"]) for z in history)==2496
    calls={k:sum(r["calls"][k] for r in history) for k in history[0]["calls"]}
    assert calls["n1_calls"]==0
    torch.save(m.state_dict(),root/"final.pt")
    _write_json(root/"history.json",history)
    _write_json(root/"done.json",dict(method=method,seed=seed,rows=len(history),plan=plan_sha,
        steps=len(plan),examples=2496*8,params=gate["params"],calls=calls,
        seconds=sum(z["seconds"] for z in history),weights=sha256_file(root/"final.pt"),
        code=gate["training"],history=sha256_file(root/"history.json")))


if __name__=="__main__":
    torch.set_num_threads(1)
    ap=argparse.ArgumentParser()
    ap.add_argument("method",choices=("pi","fs"))
    ap.add_argument("device",choices=("cpu","cuda"))
    ap.add_argument("--seed",type=int,choices=(0,1))
    args=ap.parse_args()
    if args.seed is None:
        check(args.method,args.device)
    else:
        assert args.device=="cpu"
        train(args.method,args.seed)
