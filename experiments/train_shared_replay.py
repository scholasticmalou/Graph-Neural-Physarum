"""Consolidate synthetic training trajectories in one unchanged W1 state dict."""
from pathlib import Path
from types import SimpleNamespace
import json
import sys
from time import monotonic

import torch

import train_competition as t
from src.physical_observables import PreparedTopology


a=t.a
ROOT=Path("transfer")


def teacher(seed,task):
    m=t.build("path",seed)
    if task!="nominal":
        root=Path(f"out/margin{seed}")
        assert a.sha256_file(root/"e12.pt")==json.loads((root/"manifest.json").read_text())["sha"]
        m.load_state_dict(torch.load(root/"e12.pt",weights_only=True))
    return m.eval()


def replay(model,data,ids):
    top=PreparedTopology(**{k:v[ids] for k,v in data["top"].items()})
    h=None
    scores=[]
    w=data["edge"].new_zeros((len(ids),1,1))
    for j in range(data["edge"].size(1)):
        if j==data["prefix"] and h is not None:
            h=h.detach()
        obs=SimpleNamespace(edge=data["edge"][ids,j],node=data["node"][ids,j])
        context=model.load_projection(data["slots"][ids,j])
        action,h=model(obs,top,h,w,None,nominal_edge_context=context)
        scores.append(action)
    return torch.stack(scores,1)


@torch.no_grad()
def build_cache(seed,task,head):
    m=teacher(seed,task)
    before=a.sha256_tensors(m.state_dict())
    if task=="nominal":
        g=t.verify_panels(Path("panels.pt"),"cpu")[0]["train"][head]
        old=None
        start=x0=t.uniform_native_shares(a.ADAPTER.coordinates(g))
    else:
        old,g,x0,start=a.case(a.blocks("train")[head],torch.arange(64),task)
    top=a.prepare_topology(g)
    c=a.ADAPTER.coordinates(g)
    series={k:[] for k in ("edge","node","slots","action")}
    h=None
    x=start
    pre=0 if old is None else 5
    for j in range(-pre,15):
        graph=old if j<0 else g
        y=x0+(start-x0)*((j+5)/5.) if j<0 else x
        bound=m.bind_graph(graph,top)
        obs=a.fields(graph,c,top,y)
        assert not bound.base.node_context.count_nonzero()
        slots=bound.physical_slots(obs,c,y)
        action,h=bound(obs,top,h,c,y,start)
        for k,z in zip(series,(obs.edge,obs.node,slots,action),strict=True):
            series[k].append(z)
        if j>=0:
            x=a.propose(y,action,c)
            c.require_feasible(x)
    data={k:torch.stack(v,1) for k,v in series.items()}
    data.update(top=vars(top),prefix=pre,teacher=before)
    for ids in torch.arange(64).split(8):
        scored=replay(m,data,ids)
        torch.testing.assert_close(scored,data["action"][ids],atol=1e-11,rtol=1e-10)
    assert a.sha256_tensors(m.state_dict())==before
    torch.save(data,ROOT/f"cache/{task}{head}_{seed}.pt")
    print("verified",seed,task,head)


def objective(m,data,ids):
    raw=replay(m,data,ids)
    err=(raw-data["action"][ids])[:,data["prefix"]:]
    valid=data["top"]["edge_mask"][ids,None]
    count=valid.sum(2,keepdim=True)
    centered=err-(err*valid).sum(2,keepdim=True)/count
    return ((centered.square()*valid).sum(2,keepdim=True)/count).mean()


def train(seed):
    a.enable_strict_determinism(3+100*seed)
    history=json.loads(Path(f"out/margin{seed}/history.json").read_text())
    m=t.build("path",seed).train()
    initial=a.sha256_tensors(m.state_dict())
    bank={}
    for key in ("tight","wide","nominal"):
        for head in (0,1):
            data=torch.load(ROOT/f"cache/{key}{head}_{seed}.pt",weights_only=True)
            assert a.sha256_tensors(teacher(seed,key).state_dict())==data["teacher"]
            bank[key,head]=data
    probe=torch.arange(8)
    assert objective(m,bank["nominal",1],probe)<1e-20
    objective(m,bank["wide",1],probe).backward()
    assert m.readout.weight.grad.norm()>0 and torch.isfinite(m.memory.weight_hh.grad).all()
    block=a.blocks("train")[1]
    _,g,_,x=a.case(block,probe,"tight")
    chart=a.ADAPTER.coordinates(g)
    score=bank["tight",1]["action"][probe,5]
    torch.testing.assert_close(a.propose(x,score,chart),a.propose(x,score+2,chart),atol=1e-12,rtol=1e-10)
    opt=torch.optim.AdamW(m.parameters(),lr=a.LR,weight_decay=a.WEIGHT_DECAY)
    root=ROOT/f"out/shared{seed}"
    root.mkdir()
    logs=[]
    for epoch in history:
        start=monotonic()
        stats=[]
        for ids,paired in zip(torch.tensor(epoch["order"]).split(8),torch.tensor(epoch["replay"]).split(8),strict=True):
            for h in (0,1):
                opt.zero_grad(set_to_none=True)
                loss=objective(m,bank[epoch["task"],h],ids)
                nominal=objective(m,bank["nominal",h],paired)
                ((loss+nominal)*.5).backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),a.GRAD_CLIP,error_if_nonfinite=True)
                opt.step()
                stats.append([loss.item(),nominal.item()])
        logs.append(dict(epoch=epoch["epoch"],updates=len(stats),task=epoch["task"],
                         mse=torch.tensor(stats,dtype=torch.double).mean(0).tolist(),seconds=monotonic()-start))
        print(seed,logs[-1],flush=True)
    assert len(logs)==12 and sum(v["updates"] for v in logs)==192
    path=root/"e12.pt"
    torch.save(m.state_dict(),path)
    (root/"manifest.json").write_text(json.dumps(dict(seed=seed,initial=initial,logs=logs,sha=a.sha256_file(path),
        schedule=a.sha256_file(Path(f"out/margin{seed}/history.json")))))


if __name__=="__main__":
    torch.set_num_threads(1)
    a.enable_strict_determinism(0)
    jobs=[(s,k,h) for s in (0,1) for k in ("tight","wide","nominal") for h in (0,1)]
    if sys.argv[1]=="cache":
        build_cache(*jobs[int(sys.argv[2])])
    else:
        train(int(sys.argv[2]))
