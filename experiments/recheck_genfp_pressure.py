"""Replay identical W1 material histories with frozen W1, static, A2 and A3."""
from dataclasses import replace
from pathlib import Path
import json
import sys

import numpy as np
import torch

import diagnose_genfp_pressure_path as p
from run_genfp_water_d2 import history_state
from src.determinism import sha256_file, sha256_tensors
from summarize_genfp_water_d2 import read


def load(seed):
    models={}
    for tag,root in (("W1",None),("static","prior/out/static"),("A2","prior/out/switch"),("A3","a3/out/cold")):
        m=p.archived_model(Path("archived_w1"),"probe",seed,"cpu",dual=False)
        if root:
            path=Path(root+str(seed))
            meta=read(path/"manifest.json")
            assert meta["seed"]==seed and meta["updates"]==192 and meta["weights"]==sha256_file(path/"e12.pt")
            assert meta["initial"]==sha256_tensors(m.state_dict())
            m.load_state_dict(torch.load(path/"e12.pt",weights_only=True))
        models[tag]=m.eval()
    return models


def reconstruct(g,chart,initial,model):
    top=p.prepare_topology(g)
    bound=model.bind_graph(g,top)
    states=[initial]
    hidden=None
    for _ in range(5):
        action,hidden=bound(p.fields(g,chart,top,states[-1]),top,hidden,chart,states[-1],initial)
        states.append(p.propose(states[-1],action,chart))
    return torch.cat(states),hidden


def probe(model,obs,top,case,chart,x,h,i):
    policy=model.bind_graph(case,top)
    neutral=obs.node.clone()
    neutral[0,i,:2]=neutral.new_tensor([0.,np.log(2)/(1+np.log(2))])
    alt=replace(obs,node=neutral)
    a,_=policy(obs,top,h,chart,x,x)
    b,_=policy(alt,top,h,chart,x,x)
    raw,muted=p.propose(x,a,chart),p.propose(x,b,chart)
    t,u=p.tv(x,raw),p.tv(x,muted)
    assert min(t,u)>1e-10
    common=torch.minimum(t,u)
    states={"raw":raw,"muted":muted,"equal":x+(raw-x)*(common/t),
            "control":x+(muted-x)*(common/u)}
    paths=p.replay(case,chart,x,states,i)
    assert abs(paths["equal"]["move"]-paths["control"]["move"])<1e-10
    return paths,raw,muted


def one(g,models,ref):
    key,seed=ref["key"],ref["seed"]
    chart=p.ADAPTER.coordinates(g)
    initial=torch.tensor(read(p.ROOT/"events"/f"{key}.json")["history"][:1],dtype=torch.double)
    history,h0=reconstruct(g,chart,initial,models["W1"])
    x=history[-1:]
    H=p.levels(g,chart,x)
    threshold=g.effective_h_min()
    user=g.node_mask & ~g.effective_res_mask()
    i=int((H-threshold).masked_fill(~user,torch.inf).argmin())
    adjusted=torch.where(user,torch.minimum(H-3.,threshold),threshold)
    adjusted[0,i]=H[0,i]+3.
    case=replace(g,h_min_node=adjusted)
    top=p.prepare_topology(case)
    obs=p.fields(case,chart,top,x)
    old=ref["late"]
    assert i==old["target"] and abs(old["path"]["start"]["level"]-float(H[0,i]))<1e-8
    torch.testing.assert_close(chart.upper[0]-x[0],torch.tensor(old["upper_room"],dtype=x.dtype),
                               rtol=0.,atol=1e-14)
    best=old["top"]
    grad=torch.zeros_like(x)
    for e in old["edges"]:
        grad[0,e["e"]]=e["gradient"]
    out={}
    for tag,m in models.items():
        h=history_state(m,g,history)
        if tag=="W1":
            assert torch.equal(h,h0)
        for mode,hidden in (("",h),("_reset",None)):
            steps,y,y0=probe(m,obs,top,case,chart,x,hidden,i)
            if tag=="W1" and not mode:
                for k in ("raw","muted"):
                    assert abs(steps[k]["level"]-old["path"][k]["level"])<1e-8
                assert all(abs(float(y[0,e["e"]]-x[0,e["e"]])-e["dx"])<1e-12 for e in old["edges"])
            q=steps["raw"]
            out[tag+mode]=dict(effect=q["level"]-steps["muted"]["level"],
                equal_effect=steps["equal"]["level"]-steps["control"]["level"],
                gain=q["level"]-float(H[0,i]),wrong=float(((y-x)*grad).sum())<0,
                best_move=float(y[0,best]-x[0,best]),induced=float(y[0,best]-y0[0,best]),
                extra=q["count"]-int(adjusted[0,i].item()-q["level"]>1e-4),steps=steps)
    return dict(key=key,seed=seed,node=i,top=best,hop=old["hop"],
                inputs=sha256_tensors({"x":history,"threshold":adjusted}),arms=out)


@torch.no_grad()
def main(shard):
    torch.set_num_threads(1)
    p.enable_strict_determinism(0)
    models=[load(s) for s in (0,1)]
    fingerprint=lambda:[{k:sha256_tensors(v.state_dict()) for k,v in ms.items()} for ms in models]
    hashes=fingerprint()
    graphs=p.load_graphs()
    frozen=read(p.ROOT/"frozen.json")
    assert sha256_file(p.ROOT/"graphs.pt")==frozen["hashes"]["graphs.pt"]
    records=[]
    for ref in read(Path(f"previous/diag/paired{shard}.json")):
        key=ref["key"]
        assert sha256_file(p.ROOT/f"events/{key}.json")==frozen["hashes"][f"events/{key}.json"]
        records.append(one(graphs[key],models[ref["seed"]],ref))
    assert hashes==fingerprint()
    Path(f"out/{shard}.json").write_text(json.dumps(dict(weights=hashes,rows=records),allow_nan=False))
    print("verified",shard)


if __name__=="__main__":
    main(int(sys.argv[1]))
