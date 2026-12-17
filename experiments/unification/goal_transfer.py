"""Replay prior U3 domains under their original functional. Never train on these packets."""
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import csv
from goal_core import *
from goal_eval import load,seal
from common_domains import Thermal, Water, Electrical, thermal_inputs

OUT=HERE/"transfer"


@torch.no_grad()
def job(row):
    i,family,params,lock=row
    key=f"{family}{i:03d}"
    path=OUT/key
    if path.with_suffix(".json").exists():
        meta=read(path.with_suffix(".json"))
        assert meta["lock"]==lock and meta["data"]==digest(path.with_suffix(".npz"))
        return key,digest(path.with_suffix(".json"))
    ds=dict(elec=Electrical,heat=Thermal,water=Water)[family](*params)
    old=U3/f"output/{key}.npz"
    info=read(old.with_suffix(".json"))
    assert info["keys"]==ds.keys and info["data"]==digest(old)
    archive,table,ledger={},[],{}
    with np.load(old) as parent:
        for seed in (0,1):
            def add(arm,j,m,x):
                for z,k in enumerate(ds.keys):
                    ok=m[:,z]>=0
                    gain=j[0,z]-j[-1,z] if family=="heat" else 1-j[-1,z]/j[0,z]
                    table.append(dict(file=key,family=family,graph=k,n=ds.n,label=ds.label,seed=seed,arm=arm,
                        ok0=int(ok[0]),last=int(ok[-1]),held=int(ok.any() and not (ok[:-1]&~ok[1:]).any()),
                        win=int(ok[-1] and gain>(1.e-6 if family=="heat" else 1.e-8)),gain=gain,
                        cost=j[-1,z],initial=j[0,z],tv=np.abs(np.diff(x[:,z],axis=0)).sum()*.5))
            e=f"local{seed}/"
            add("parent",parent[e+"j"],parent[e+"margin"],parent[e+"x"])
            for name in ARMS:
                net=load(name,seed)
                tic=perf_counter()
                tag=name+str(seed)
                ds.count.clear()
                x=ds.x
                state=None
                rows=[]
                counts=np.zeros(3,dtype=int)
                for t in range(16):
                    eq,j=ds.solve(x,t<15)
                    obj=eq.service
                    m=obj.margin(eq.state,True).masked_fill(~obj.mask,torch.inf).amin(1).masked_fill(~obj.mask.any(1),0.)
                    rows.append(dict(j=j,x=x,m=m))
                    if t<15:
                        nodal=eq.cost_weights if eq.cost_weights is not None else torch.zeros_like(eq.state.p)
                        inp=condition(eq,float(eq.cost_weights is None),nodal)
                        x,state,d=net(inp,ds.co,x,state)
                        ds.co.require_feasible(x)
                        c=eq.response.calls
                        counts+=[c["forward"],c["transpose"],c["reference"]]
                data={k:torch.stack([r[k] for r in rows]).numpy() for k in rows[0]}
                assert ds.count["loaded"]==16*len(x) and tuple(counts[:2])==(60*len(x),30*len(x))
                for a,b in (("x","x"),("j","j"),("m","margin")):
                    np.testing.assert_array_equal(data[a][0],parent[e+b][0])
                if ds.label=="head100":
                    np.testing.assert_allclose(data["x"],parent[e+"x"],rtol=1.e-9,atol=1.e-10)
                ledger[tag]=dict(physical=dict(ds.count),responses=counts.tolist(),seconds=perf_counter()-tic)
                archive.update({tag+"/"+k:v for k,v in data.items()})
                add(name,data["j"],data["m"],data["x"])
    np.savez_compressed(path.with_suffix(".npz"),**archive)
    with path.with_suffix(".csv").open("w") as f:
        wr=csv.DictWriter(f,fieldnames=table[0],lineterminator="\n")
        wr.writeheader()
        wr.writerows(table)
    save(path.with_suffix(".json"),dict(lock=lock,data=digest(path.with_suffix(".npz")),
         table=digest(path.with_suffix(".csv")),ledger=ledger))
    if i%32==0 or family=="water":
        print(key,ds.label,sum(z["win"] for z in table),flush=True)
    return key,digest(path.with_suffix(".json"))


if __name__=="__main__":
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    lock=[*seal(),digest(Path(__file__))]
    matrix=[("elec",(n,g,m)) for n in (24,64) for g in (.5,1.5) for m in ("D","N","M")]
    matrix+=[("water",(n,h)) for n in (22,42) for h in (100,85)]
    matrix+=[("heat",parts) for parts in thermal_inputs()]
    tasks=[(i,family,p,lock) for i,(family,p) in enumerate(matrix) if family!="elec" or p[-1]=="M"]
    with ProcessPoolExecutor(8) as pool:
        logs=dict(pool.map(job,tasks))
    assert len(logs)==200 and lock==[*seal(),digest(Path(__file__))]
    save(OUT/"seal.json",dict(logs=logs,lock=lock))
    print("PASS",digest(OUT/"seal.json"))
