"""Matched nominal training on common stressed states, no use of a witness in the policy."""
from dataclasses import replace
from pathlib import Path
import json
import sys
import time

import numpy as np
import torch
from src.genfp_demand_release import DemandRelease,settle
from src.hanoi_hydraulics import WaterNetworkBatch
from src.determinism import enable_strict_determinism,sha256_file,sha256_tensors
from train_genfp_water_a2 import (ADAPTER,LR,GRAD_CLIP,WEIGHT_DECAY,ANCHORS,anchor_loss,
    archived_model,water_score,fields,prepare_topology,propose,tv)


ARMS=("frozen","plain","market","fold")


def blocks(split):
    path=Path(f"{split}.pt")
    assert sha256_file(path)==json.loads(Path("frozen.json").read_text())[split]["sha256"]
    return torch.load(path,weights_only=True)["blocks"]


def make_model(arm,seed):
    m=archived_model(Path("archived_w1"),"probe",seed,"cpu",dual=False)
    if arm in ("market","fold"):
        m.market=DemandRelease(32)
    return m


def case(block,ids,mode):
    g=WaterNetworkBatch(**block["graph"]).slice(ids)
    return g,replace(g,h_min_node=block[mode][ids]),block["start"][ids],block["x"][ids]


@torch.no_grad()
def prefix(model,g,x0,x,chart,top):
    h=None
    policy=model.bind_graph(g,top)
    for j in range(5):
        state=x0+(x-x0)*(j/5.)
        _,h=policy(fields(g,chart,top,state),top,h,chart,state,x0)
    return h


def step(model,arm,policy,obs,top,h,c,x,x0):
    base,h=policy(obs,top,h,c,x,x0)
    if arm in ("plain","frozen"):
        return propose(x,base,c),h,None
    b,p=model.market(base,h,obs,top)
    if arm=="fold":
        return propose(x,b+p/2,c),h,None
    y,q,held=settle(x,b,p,c)
    return y,h,(q,held,b,p,base)


def train_batch(model,arm,batch):
    old,g,x0,x=batch
    c=ADAPTER.coordinates(g)
    top=prepare_topology(g)
    h=prefix(model,old,x0,x,c,top)
    policy=model.bind_graph(g,top)
    init=x
    reference=water_score(x,c,g,ADAPTER)["total"].detach()
    score=[]
    stopped=[]
    for j in range(1,16):
        y,h,_=step(model,arm,policy,fields(g,c,top,x),top,h,c,x,init)
        stopped.append(tv(x.detach(),y.detach())<=1e-10)
        x=y
        if j in ANCHORS:
            score.append(water_score(x,c,g,ADAPTER)["total"])
    loss=anchor_loss(torch.stack(score)/reference)
    if not loss.isfinite():
        raise FloatingPointError("Invalid training score")
    return loss,int(torch.stack(stopped).sum())


@torch.no_grad()
def check(seed):
    model=make_model("market",seed)
    fold=make_model("fold",seed)
    assert sha256_tensors(model.state_dict())==sha256_tensors(fold.state_dict())
    gaps=[]
    moves=[]
    deltas=[]
    for block in blocks("train"):
        for ids in torch.arange(64).split(8):
            old,g,x0,x=case(block,ids,"tight")
            c=ADAPTER.coordinates(g)
            top=prepare_topology(g)
            h=prefix(model,old,x0,x,c,top)
            for mode in ("tight","wide"):
                live=replace(old,h_min_node=block[mode][ids])
                policy=model.bind_graph(live,top)
                obs=fields(live,c,top,x)
                y,_,(_,held,b,p,base)=step(model,"market",policy,obs,top,h,c,x,x)
                high=b.masked_fill(c.upper<=x,-torch.inf).amax(1)
                low=b.masked_fill(c.lower>=x,torch.inf).amin(1)
                gaps.extend((high-low).tolist())
                moves.extend(tv(x,y).tolist())
                deltas.extend(tv(y,propose(x,base,c)).tolist())
                assert (high-low>.01).all() and not held.all(1).any()
                assert torch.allclose(p[c.edge_mask],p.new_tensor(.01),rtol=0.,atol=1e-12)
    assert min(moves)>1e-10
    stats=dict(seed=seed,n=len(moves),min_gap=min(gaps),min_tv=min(moves),
               mean_initial_change=float(np.mean(deltas)),initial=sha256_tensors(model.state_dict()))
    print(stats,flush=True)
    Path(f"check{seed}.json").write_text(json.dumps(stats))


def train(arm,seed):
    assert arm in ARMS[1:]
    for s in (0,1):
        assert json.loads(Path(f"check{s}.json").read_text())["n"]==256
    model=make_model(arm,seed).train()
    root=Path(f"out/{arm}{seed}")
    root.mkdir()
    train_data=blocks("train")
    initial=sha256_tensors(model.state_dict())
    rng=np.random.default_rng(63110+seed)
    opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=WEIGHT_DECAY)
    logs=[]
    for epoch in range(1,13):
        tic=time.monotonic()
        mode="wide" if epoch%3==0 else "tight"
        order=rng.permutation(64)
        lossvals=[]
        stop=0
        for ids in torch.tensor(order).split(8):
            for block in train_data:
                opt.zero_grad(set_to_none=True)
                loss,n=train_batch(model,arm,case(block,ids,mode))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),GRAD_CLIP,error_if_nonfinite=True)
                if not lossvals and epoch==1 and hasattr(model,"market"):
                    assert (model.market.head.weight.grad.norm(dim=1)>0).all()
                opt.step()
                lossvals.append(loss.item())
                stop+=n
        stats=dict(epoch=epoch,task=mode,loss=float(np.mean(lossvals)),stop=stop,
                   seconds=time.monotonic()-tic,updates=len(lossvals))
        print(arm,seed,stats,flush=True)
        logs.append(dict(stats,order=order.tolist()))
        (root/"history.json").write_text(json.dumps(logs))
    path=root/"e12.pt"
    torch.save(model.state_dict(),path)
    meta=dict(arm=arm,seed=seed,initial=initial,sha=sha256_file(path),history=logs,
              frozen=sha256_file(Path("frozen.json")))
    (root/"manifest.json").write_text(json.dumps(meta))


if __name__=="__main__":
    torch.set_num_threads(1)
    arm,seed=sys.argv[1],int(sys.argv[2])
    enable_strict_determinism(3+100*seed)
    for device in ("cpu","cuda"):
        assert json.loads(Path(f"gate_{device}.json").read_text())["finite_difference"]
    check(seed) if arm=="check" else train(arm,seed)
