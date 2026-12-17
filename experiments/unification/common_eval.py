"""Common U3 evaluation. Save complete 16-state trajectories and per-case accounting."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from time import perf_counter
import json
import csv
import numpy as np

from common_domains import HERE, Electrical, Water, Thermal, thermal_inputs, digest, torch
from common_check import load, pins
from src.box_softmax import box_softmax

OUT=HERE/"output"
ARMS=["drive","global","local"]


def certificates():
    proof=json.loads((HERE/"checks.json").read_text())
    assert len(proof["tests"])==16 and proof["proof"]==pins()
    return [digest(HERE/"checks.json"),digest(HERE/"common_eval.py")]


def trajectory(ds,arm,seed):
    torch.set_num_threads(1)
    policy=load("local" if arm=="drive" else arm,seed)
    x=ds.x
    hist=None
    ds.count.clear()
    cost,margin,q,p,xs,trace=[],[],[],[],[],[]
    bill=Counter()
    tic=perf_counter()
    for t in range(16):
        eq,j=ds.solve(x,t<15)
        obj=eq.service
        gap=obj.margin(eq.state,True).masked_fill(~obj.mask,torch.inf).amin(1)
        absent=~obj.mask.any(1)
        gap=gap.masked_fill(absent,0.)
        cost.append(j)
        margin.append(gap)
        q.append(eq.state.q)
        p.append(eq.state.p)
        xs.append(x)
        # Current implementation factors also at the terminal validation state.
        bill["factor"]+=len(x)
        if t==15:
            break
        if arm=="drive":
            a=policy.drive(eq.transport,x,eq.top.edge_mask)
            y=box_softmax(x.masked_fill(~eq.top.edge_mask,1.).log()+a,ds.co)
            stats=x.new_zeros((len(x),4))
        else:
            y,hist,d=policy(eq,ds.co,x,hist)
            assert (y>=torch.minimum(x,d["proposal"])-1e-11).all()
            assert (y<=torch.maximum(x,d["proposal"])+1e-11).all()
            hp=obj.margin(d["forecast"],True).masked_fill(~obj.mask,torch.inf).amin(1).masked_fill(absent,0.)
            stats=torch.stack([d["theta"],d["alpha"],hp,d["effect"].abs().sum(1)],1)
        ds.co.require_feasible(y)
        trace.append(stats)
        bill.update(eq.response.calls)
        x=y
    elapsed=perf_counter()-tic
    assert ds.count["loaded"]==16*len(x)
    assert bill["forward"]==(60 if arm!="drive" else 0)*len(x)
    assert bill["transpose"]==(30 if arm!="drive" else 0)*len(x)
    a={k:torch.stack(z).numpy() for k,z in dict(j=cost,margin=margin,q=q,p=p,x=xs,info=trace).items()}
    assert all(np.isfinite(v).all() for v in a.values())
    assert np.abs(a["x"].sum(2)-1).max()<1e-10
    return a,dict(solve=dict(ds.count),response=dict(bill),sec=elapsed)


@torch.no_grad()
def job(args):
    i,family,params,proof=args
    out=OUT/f"{family}{i:03d}"
    meta=out.with_suffix(".json")
    if meta.exists():
        rec=json.loads(meta.read_text())
        assert rec["lock"]==proof and rec["data"]==digest(out.with_suffix(".npz"))
        return out.name,digest(meta)
    ds={"elec":Electrical,"water":Water,"heat":Thermal}[family](*params)
    record=dict(lock=proof,domain=family,n=ds.n,label=ds.label,keys=ds.keys,ledger={})
    packet={}
    first=None
    for seed in (0,1):
        for arm in ARMS:
            key=f"{arm}{seed}"
            a,cost=trajectory(ds,arm,seed)
            if first is None:
                first=a
            else:
                for name in ("x","j","p","q","margin"):
                    np.testing.assert_array_equal(a[name][0],first[name][0])
            packet.update({key+"/"+k:v for k,v in a.items()})
            record["ledger"][key]=cost
    np.savez_compressed(out.with_suffix(".npz"),**packet)
    record["data"]=digest(out.with_suffix(".npz"))
    meta.write_text(json.dumps(record,indent=2))
    if family!="heat" or i%16==0:
        print(out.name,ds.label,[int((packet[k+"/margin"][-1]>=0).sum()) for k in record["ledger"]],flush=True)
    return out.name,digest(meta)


if __name__=="__main__":
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    assert not (OUT/"sealed.json").exists()
    proof=certificates()
    groups=[("elec",(n,g,m)) for n in (24,64) for g in (.5,1.5) for m in ("D","N","M")]
    groups+=[("water",(n,h)) for n in (22,42) for h in (100,85)]
    groups+=[("heat",parts) for parts in thermal_inputs()]
    assert len(groups)==208
    jobs=[(i,k,ds,proof) for i,(k,ds) in enumerate(groups)]
    with ProcessPoolExecutor(10) as pool:
        logs=dict(pool.map(job,jobs))
    assert len(logs)==len(jobs) and proof==certificates()
    (OUT/"sealed.json").write_text(json.dumps(dict(proof=proof,files=logs),indent=2))
    print("PASS",len(logs),digest(OUT/"sealed.json"))
