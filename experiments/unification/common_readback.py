"""U4. Isolate executed magnitude and destination, without changing a trajectory."""
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
O=ROOT/"output"
U2=Path(os.environ["GENFP_U2"])
U3=Path(os.environ["GENFP_U3"])
sys.path.insert(0,str(U3))
from common_domains import digest, thermal_inputs, Electrical, Water, Thermal
from common_gate import ops
from common_check import load
from execute_eval import source
from src.genfp_response import Field, Objects

def audit():
    locked={U2/"eval/complete.json":"6c3fc42e3096134aef90b5e44189e0269cc2cfdf7de4485a9ac113721e20b8be",
            U3/"output/sealed.json":"65c1e24027b76f5372f9db52315fb49f339ed0d976f139d325eb19286a0b56a7"}
    for f,h in locked.items():
        assert digest(f)==h
    return [*locked.values(),digest(Path(__file__)),digest(ROOT/"GENFP_U4_READBACK_2026-12-16.md")]


def take(t,v):
    return torch.from_numpy(t[v])


def replay(group,seed,keys,t,x,p,alpha,y,old,new,pred0,predy,svc,score):
    mass=lambda z: .5*(z-x).abs().sum(1)
    v=mass(p)
    rho=mass(y)/v.masked_fill(v==0,1.)
    assert (rho<=1.000001).all()
    a=x+alpha[:,None]*(p-x)
    b=x+rho[:,None]*(p-x)
    assert (mass(b)-mass(y)).abs().max()<1.e-11
    original,j0=score(a)
    uniform,j1=score(b)
    m=svc.mask
    def reduce(state):
        val,idx=svc.margin(state,True).masked_fill(~m,torch.inf).min(1)
        return val.masked_fill(~m.any(1),0.),idx.masked_fill(~m.any(1),-1)
    data=dict(alpha=alpha,rho=rho,initial_tv=mass(a),actual_tv=mass(y),cost_orig=j0,cost_equal=j1,
              cost_actual=new[1],pred_orig=pred0,pred_actual=predy)
    for label,f in zip(("now","orig","equal","actual"),(old,original,uniform,new[0])):
        data[label],data["id_"+label]=reduce(f)
    for i,key in enumerate(keys):
        yield dict(group=group,seed=seed,graph=key,i=i,t=t+1,**{k:z[i].item() for k,z in data.items()})


def micro(tag,seed):
    label="_".join(map(str,tag)) if type(tag)==tuple else f"M_{tag}"
    path=U2/f"eval/local{seed}_{label}.npz"
    report=json.loads(path.with_suffix(".json").read_text())
    assert digest(path)==report["raw"]
    with np.load(path) as packet:
        for block,g,occ,keys,_ in source(tag):
            d={k.split("/")[1]:take(packet,k) for k in packet if k.startswith(block+"/")}
            co=g.coordinates()
            obj=Objects(True,g.capillary_mask&g.edge_mask,g.q_min_capillary,g.q_min_capillary.clamp_min(.1),1.,1e-6)
            def score(z):
                sol=ops.solved(g,co,occ,z)
                return Field(sol["Q"],sol["P"]),sol["dissipation"]*ops.POWER
            def field(k):
                return Field(d["Q"][k],d["P"][k])
            for t in range(15):
                x,y=d["x"][t:t+2]
                for row in replay(block,seed,keys,t,x,d["proposal"][t],d["alpha"][t],y,field(t),
                                  (field(t+1),d["power"][t+1]),d["prior_margin"][t],d["margin_hat"][t],obj,score):
                    assert abs(row["actual"]-float(d["margin"][t+1,row["i"]]))<1.e-8
                    yield row


def common(i,family,params):
    ds={"elec":Electrical,"water":Water,"heat":Thermal}[family](*params)
    label=f"{family}{i:03d}"
    path=U3/f"output/{label}.npz"
    report=json.loads(path.with_suffix(".json").read_text())
    assert digest(path)==report["data"] and ds.keys==report["keys"]
    def score(z):
        e,j=ds.solve(z,False)
        return e.state,j
    with np.load(path) as packet:
        for seed in (0,1):
            net=load("local",seed)
            hist=None
            d={k.split("/")[1]:take(packet,k) for k in packet if k.startswith(f"local{seed}/")}
            for t in range(15):
                x,y=d["x"][t:t+2]
                eq,j=ds.solve(x,True)
                z,hist,obs=net(eq,ds.co,x,hist)
                torch.testing.assert_close(z,y,atol=1e-11,rtol=1e-11)
                torch.testing.assert_close(obs["alpha"],d["info"][t,:,1])
                obj=eq.service
                alpha=obs["alpha"]
                p=obs["proposal"]
                r=eq.response
                dp,=r.forward(r.pulse(p-x))
                ahead=eq.estimate(Field(alpha[:,None]*dp.q,alpha[:,None]*dp.p))
                pred0=obj.margin(ahead,True).masked_fill(~obj.mask,torch.inf).amin(1).masked_fill(~obj.mask.any(1),0.)
                nxt=Field(d["q"][t+1],d["p"][t+1]),d["j"][t+1]
                group=f"{family}_{ds.n}_{ds.label}"
                for row in replay(group,seed,ds.keys,t,x,p,alpha,y,eq.state,nxt,pred0,d["info"][t,:,2],obj,score):
                    assert abs(row["actual"]-float(d["margin"][t+1,row["i"]]))<1e-9
                    yield row


@torch.no_grad()
def job(item):
    i,family,parts,lock=item
    path=O/f"{family}{i:03d}.csv"
    meta=path.with_suffix(".json")
    if meta.exists():
        info=json.loads(meta.read_text())
        assert info["lock"]==lock and info["csv"]==digest(path)
        return path.stem,digest(meta)
    tic=time.perf_counter()
    rows=list(micro(*parts) if family=="micro" else common(i,family,parts))
    assert len(rows)%15==0
    with path.open("w") as stream:
        w=csv.DictWriter(stream,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    meta.write_text(json.dumps(dict(lock=lock,csv=digest(path),n=len(rows),counterfactual=2*len(rows),
                                    replay=0 if family=="micro" else len(rows),seconds=time.perf_counter()-tic)))
    if i%20==0:
        print(family,i,len(rows),flush=True)
    return path.stem,digest(meta)


if __name__=="__main__":
    torch.set_num_threads(1)
    lock=audit()
    O.mkdir(exist_ok=True)
    assert not (O/"complete.json").exists()
    tags=["id_24","ood_42",42,150,64]+[(300,a) for a in ("D","N","event")]
    tags+=[(n,"small") for n in ("id_24","ood_42",42,150)]
    matrix=[("elec",(n,g,m)) for n in (24,64) for g in (.5,1.5) for m in ("D","N","M")]
    matrix+=[("water",(n,h)) for n in (22,42) for h in (100,85)]
    matrix+=[("heat",parts) for parts in thermal_inputs()]
    tasks=[(i,family,p,lock) for i,(family,p) in enumerate(matrix)]
    tasks=[(j,"micro",(t,s),lock) for j,(t,s) in enumerate((t,s) for t in tags for s in (0,1))]+tasks
    with ProcessPoolExecutor(10) as pool:
        proof=dict(pool.map(job,tasks))
    assert len(proof)==232 and lock==audit()
    (O/"complete.json").write_text(json.dumps(dict(lock=lock,proof=proof)))
    print("PASS",len(proof),digest(O/"complete.json"))
