"""Frozen, one-decision checks of the exact endpoint and alternate readout consequences."""
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from p2_trace_blocks import ROOT,OUT,JOBS,SPLITS,read,sha,save,ops,panels
from p2_trace_run import signature

PLAN=ROOT/"experiments/protocols/GENFP_MICRO_TRACE_ENDPOINT_2026-12-15.md"


def choice(key,s,f,c,alpha):
    if key.startswith("h"):
        return (1-alpha[:,None])*s+alpha[:,None]*f
    return ops.allocate(s,f,c,alpha,soft=True)


def compare(key,part,policy,graph,occ,record,*,destination=None):
    path=OUT/key/f"{part}_{policy}.npz"
    folder=OUT/"endpoint" if destination is None else destination
    name=folder/(key+"_"+path.stem+".npz")
    if name.exists():
        raise FileExistsError(name)
    assert sha(path)==record["receipt"]["files"][path.name]
    names=["source","full","p_value","theta","P","Q","G","x","ok","qs","qf","members","weight"]
    if key.startswith("sq"):
        names.append("credit")
    with np.load(path) as source:
        raw={k:source[k] for k in names}
    ok=raw["ok"]
    live=(np.maximum.accumulate(ok,1)&~ok).cumsum(1)==0
    idx,step=np.where(ok[:,:-1]&live[:,:-1])
    def values(name,offset=0):
        return torch.from_numpy(raw[name][idx,step+offset])
    n=len(idx)
    s,f=values("source"),values("full")
    cred=values("credit") if key.startswith("sq") else None
    neutral=torch.full((n,),.5,dtype=s.dtype)
    learned=values("p_value").sigmoid()
    assert n>0
    active,alt=(neutral,learned) if policy=="z" else (learned,neutral)
    other=choice(key,s,f,cred,alt)
    actual=choice(key,s,f,cred,active)
    assert abs(active-values("theta")).max()<1.e-11
    assert abs(actual-values("x",1)).max()<1.e-10
    ops.check_mass(other,s,f,alt)
    task=graph.slice(np.tile(idx,3))
    pts=torch.cat((s,f,other))
    co=task.coordinates()
    with ops.count() as ledger:
        sol=ops.solved(task,co,occ[np.tile(idx,3)],pts)
    assert ledger["equilibria"]==ledger["all_systems"]==n*3
    q0=values("Q",1)
    qs,qf,qa=sol["Q"].chunk(3)
    cap=(graph.capillary_mask&graph.edge_mask)[idx]
    floor=graph.q_min_capillary[idx]
    failed=lambda q:cap&((floor-abs(q))>1.e-6)
    bad=[failed(q) for q in (q0,qs,qf,qa,values("qs"),values("qf"))]
    assert np.array_equal(bad[0].any(1).numpy(),~ok[idx,step+1])
    assert len(set(idx[bad[0].any(1).numpy()]))==int(bad[0].any(1).sum())
    # No inference feedback: new equilibria are used only to certify these alternatives.
    ds=torch.cat((s,f,other))
    native=co.to_native(ds)
    native=torch.where(occ[np.tile(idx,3)],(native*.05).clamp_min(1.5),native)
    law,_=ops.physics.conductance_nl_min_mmhg(native,task.lengths,task.hematocrit,task.edge_mask,in_vivo=task.in_vivo)
    u,v=task.edge_index.unbind(1)
    check=law*(sol["P"].gather(1,u)-sol["P"].gather(1,v))
    torch.testing.assert_close(sol["Q"],check,rtol=1.e-11,atol=1.e-11)
    assert torch.equal((sol["cap_deficit"]>1.e-6),torch.cat(bad[1:4]))
    bundle=dict(x=ds.numpy(),flow=sol["Q"].numpy(),pressure=sol["P"].numpy(),
                conduct=sol["G"].numpy(),index=idx,step=step,candidates=np.stack([y.numpy() for y in bad],1),
                alpha=learned.numpy(),weight=values("weight").numpy(),members=values("members").numpy())
    with name.open("xb") as handle:
        np.savez_compressed(handle,**bundle)
    sides=("actual","s","f","other","hat_s","hat_f")
    result=[]
    for j in range(n):
        r=dict(label=key,policy=policy,split=part,index=int(idx[j]),t=int(step[j]),
               first=bool(step[j]==ok[idx[j]].argmax()),theta=float(learned[j]))
        for k,x in enumerate(bad):
            r[sides[k]]=int(x[j].sum())
            if k:
                r[sides[k]+"_remain"]=int((x[j]&bad[0][j]).sum())
                r[sides[k]+"_new"]=int((x[j]&~bad[0][j]).sum())
        result.append(r)
    return result,dict(file=name.name,digest=sha(name),cost=dict(ledger))


if __name__=="__main__":
    torch.set_num_threads(1)
    assert sha(PLAN)=="c614b07e6b0be68ae8087fd12db4efb4e0477a0690b9032f3e00e5629271cfe2"
    assert read(OUT/"done.json")["lock"]==signature()
    assert sha(OUT/"extract/verified.json")=="9417a56d516edbc22aa545296fff3c2e51281fd8d457d9947e19eef226f98aba"
    if (OUT/"extract/endpoint.json").exists():
        raise FileExistsError("An endpoint audit is already sealed in this directory")
    (OUT/"endpoint").mkdir(exist_ok=True)
    t0=perf_counter()
    groups=panels()
    cases=[];cost=[]
    for key in JOBS:
        log=OUT/"extract"/(key+".json")
        assert sha(log)==read(OUT/"extract/verified.json")["entries"][key]
        for part in SPLITS:
            base,occ,ids=groups[part]
            report=read(log)["pack"]["details"][part]
            for policy in ("z","p"):
                records,charge=compare(key,part,policy,base["D"],occ,report)
                cases+=records
                cost.append(charge)
        print(key,len(cases),flush=True)
    assert len({r["file"] for r in cost})==len(cost)==len(JOBS)*len(SPLITS)*2
    assert all(sha(OUT/"endpoint"/r["file"])==r["digest"] for r in cost)
    save(OUT/"extract/endpoint.json",dict(records=cases,ledger=cost,script=sha(Path(__file__)),
         plan=sha(PLAN),source=sha(OUT/"extract/verified.json"),seconds=perf_counter()-t0))
    print("ENDPOINT",sha(OUT/"extract/endpoint.json"))
