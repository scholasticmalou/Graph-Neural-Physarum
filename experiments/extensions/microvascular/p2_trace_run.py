"""Sealed X7 collection of policy states; no probe fitting on the simulation host."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields,replace
from multiprocessing import get_context
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from p2_trace_blocks import (OUT, X5, JOBS, SPLITS, read, sha, save, panels, models,
                             observe, census, digests)
from p2_trace_gate import check


def data(key):
    groups={}
    charts,occs,items=zip(*census(int(key[-1])))
    g=replace(charts[0],**{f.name:torch.cat([getattr(y,f.name) for y in charts],dim=0)
                          for f in fields(charts[0]) if torch.is_tensor(getattr(charts[0],f.name))})
    idx=np.asarray([[v["graph"],v["edge"],int(v["side"]=="N")] for b in items for v in b])
    occ=torch.cat(occs)
    assert len(idx)==504
    active=np.where(idx[:,1]>=0)[0]
    assert len(active)==376
    for k,ids in enumerate(np.split(active,4)):
        ix=torch.from_numpy(ids)
        groups["train"+str(k)]=(g.slice(ix),occ[ix],idx[ids],ids)
    frozen=panels()
    from p2_trace_blocks import X3
    setup=read(X3/"finished.json")["setup"]
    for split in SPLITS:
        graphs,mask,keys=frozen[split]
        events=setup[split]["events"]
        ids=np.asarray([[ev["graph_idx"],ev["occluded_edge"],0] for ev in events])
        assert (mask.nonzero()[:,1].numpy()==ids[:,1]).all()
        assert len(keys)==len(ids)
        groups[split]=(graphs["D"],mask,ids,np.arange(len(keys)))
    return groups


def write(path,content):
    tmp=path.with_suffix(".partial.npz")
    np.savez(tmp,**content)
    tmp.replace(path)
    return sha(path)


def signature():
    return dict(version=sha(Path(__file__)),gate=check())


def old_label(key):
    result=read(X5/"a_done.json")
    stamp=X5/f"a_{key}.json"
    file=X5/f"census_{key}.npz"
    assert sha(stamp)==result["jobs"][stamp.name] and sha(file)==read(stamp)["files"][file.name]
    b=X5/("b_"+key)
    meta=read(X5/"verified.json")["results"][key]["one"]
    assert meta["sha"]==sha(b/"one.json") and sha(b/"one.npz")==read(b/"one.json")["data"]
    with np.load(file) as c,np.load(b/"one.npz") as orig:
        return {k:c[k] for k in ("key","clean_design","clean_ok","clean_rho")},orig["time"]


def repeat(g,oc,tau):
    n=g.batch_size
    ids=torch.arange(n).repeat(2)
    return g.slice(ids),oc[ids],(torch.tensor(np.tile(tau,2)),torch.tensor(np.repeat([-.01,.01],n)))


def run(job):
    key,device=job
    torch.set_num_threads(1)
    torch.cuda.set_device(device)
    nets=models(key,"cuda")
    clock=perf_counter()
    sig=signature()
    sig.update(weights=digests(nets),branch=key)
    cache,j=old_label(key)
    where=OUT/key
    where.mkdir(exist_ok=True)
    logs={}
    for part,(graph,occ,tags,idx) in data(key).items():
        ref=where/(part+".json")
        if ref.exists():
            entry=read(ref)
            assert sig==entry["stamp"] and all(sha(where/name)==digest for name,digest in entry["files"].items())
            logs[part]=sha(ref)
            continue
        meta=dict(stamp=sig,part=part,files={},runs={},n=len(tags),idx=idx.tolist(),cases=tags.tolist())
        for mode in ("z","p"):
            record,bill=observe(nets,key,graph,occ,mode)
            assert not record["ok"][:,0].any()
            meta["runs"][mode]=bill
            if mode=="z":
                baseline=record
                ok=record["ok"]
                tau=np.where(ok.any(1),ok.argmax(1),16)
                if part.startswith("train"):
                    assert np.array_equal(cache["key"][idx],tags)
                    assert np.array_equal(cache["clean_ok"][idx],ok)
                    drift=abs(record["z_feature"]-cache["clean_design"][idx,:,:16]).max()
                    meta["dev"]=float(drift)
                    assert drift<1.e-6,drift
                    np.testing.assert_allclose(j[idx,0],record["loss"],rtol=1.e-7,atol=1.e-6)
            path=where/(part+"_"+mode+".npz")
            meta["files"][path.name]=write(path,record)
        del record
        if part in SPLITS:
            paired,omask,(times,delta)=repeat(graph,occ,tau)
            sims,bill=observe(nets,key,paired,omask,"z",False,(times,delta.to("cuda")))
            for sign in (0,1):
                n=len(idx)
                sl=slice(sign*n,(sign+1)*n)
                # Only the landmark dose is changed. Every predecessor, including
                # the filled GRU state and the two proposals, must be identical.
                expect=np.full((n,15),.5)
                live=tau<15
                expect[np.where(live)[0],tau[live]]+=(-.01,.01)[sign]
                np.testing.assert_allclose(sims["theta"][sl],expect,atol=1.e-14,rtol=0)
                for feature in ("Q","x","P","source","full","features"):
                    horizon=baseline[feature].shape[1]
                    through=np.arange(horizon)[None]<=tau[:,None]
                    x0=baseline[feature][through]
                    err=abs(x0-sims[feature][sl][through])/(1+abs(x0))
                    assert err.max()<1.e-7,(feature,err.max())
                    meta["prefix"]=max(meta.get("prefix",0.),float(err.max()))
                assert np.array_equal(sims["ok"][sl][~live],baseline["ok"][~live])
            meta["runs"]["pair"]=bill
            path=where/(part+"_pair.npz")
            meta["files"][path.name]=write(path,sims)
            del sims
        del baseline
        save(ref,meta)
        logs[part]=sha(ref)
        print(key,part,"rows",len(idx),"time",round(perf_counter()-clock,2),flush=True)
    assert digests(nets)==sig["weights"]
    return key,dict(files=logs,stamp=sig,seconds=perf_counter()-clock)


if __name__=="__main__":
    assert not (OUT/"done.json").exists()
    n=int(sys.argv[1])
    assert 1<=n<=torch.cuda.device_count()
    seal=signature()
    results={}
    with ProcessPoolExecutor(max_workers=n,mp_context=get_context("spawn")) as pool:
        for start in range(0,len(JOBS),n):
            tasks=[(name,i) for i,name in enumerate(JOBS[start:start+n])]
            results.update(dict(pool.map(run,tasks)))
    save(OUT/"done.json",dict(jobs=results,lock=seal))
    print("DONE",sha(OUT/"done.json"))
