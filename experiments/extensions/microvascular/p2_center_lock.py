"""P2-X6: freeze the mean and terminal directions from X5 training records alone."""
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT/"archive/micro_center_20261215"
X5 = ROOT/"archive/micro_passive_20261215"
if (X5/"lab").is_dir():
    X5 = X5/"lab"
X3 = ROOT/"archive/micro_learn_20261215"
STEM = "GENFP_MICRO_CENTER_2026-12-15"
PLAN = ROOT/"experiments/protocols"/(STEM+".md")
JOBS = ("h0","h1","sq0","sq1")
RULES = ("gradient","secant")
MODES = ("C","D","S","D_eq")
TAGS = ["E0"]+[f"{f}/{r}/{k}" for f in ("A","B") for r in RULES for k in MODES]


def sha(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest() if hasattr(hashlib,"file_digest") else hashlib.sha256(stream.read()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def save(p,values):
    if p.exists():
        raise FileExistsError(p)
    tmp = p.with_suffix(".pending")
    tmp.write_text(json.dumps(values,allow_nan=False,sort_keys=True,default=lambda v:v.item()),encoding="utf8")
    tmp.replace(p)


def inputs():
    files={PLAN:"774e94a4b4da72016b87d362caf879725835eb0bfb057b98e431a5bb5dd7abe9",
        X5/"verified.json":"b229bff07626d2ce582b40ab417a3f9f195f5cab7db784665d650d2256b9b224",
        X5/"a_done.json":"c7a84b889b186ee2620fabbd3236e8253023317db7d2081a0faf526bd6bf5a09",
        X3/"finished.json":"32d05957a55d65ef6afdec3ecdc13cb4a459730ed75fe47b0994653dfe7adb3f"}
    for key in JOBS:
        a=X5/f"a_{key}.json"
        files[a]=read(X5/"a_done.json")["jobs"][a.name]
        p=X5/f"census_{key}.npz"
        files[p]=read(a)["files"][p.name]
        b=X5/("b_"+key)
        for part in ("one","head"):
            files[b/(part+".json")]=read(X5/"verified.json")["results"][key][part]["sha"]
            files[b/(part+".npz")]=read(b/(part+".json"))["data"]
    for f,h in files.items():
        assert sha(f)==h, f
    return {f.relative_to(ROOT).as_posix().replace("micro_passive_20261215/lab/","micro_passive_20261215/"):d
            for f,d in files.items()}


def prepare_design(key):
    with np.load(X5/f"census_{key}.npz") as a, np.load(X5/f"b_{key}/head.npz") as b:
        rows,design=a["key"],a["clean_design"]
        idx=b["ids"][:,0]
        step=np.stack((a["clean_time_action"],b["finite"]),axis=-1)
        vectors=np.einsum("ntd,ntk->nkd",design,step)/4
        np.testing.assert_allclose(b["vectors"],vectors,rtol=1.e-11,atol=1.e-9)
        np.testing.assert_allclose(a["clean_time_param"],vectors[:,0],rtol=1.e-9,atol=1.e-7)
        dose=b["direction"][:,[0,2]]
        agg=-vectors[idx].mean(1)
        np.testing.assert_allclose(dose/np.linalg.norm(dose,axis=2,keepdims=True),
             agg/np.linalg.norm(agg,axis=2,keepdims=True),rtol=1.e-9,atol=1.e-9)
        assert np.array_equal(rows[idx[:,:4],:2],rows[idx[:,4:],:2])
        assert design.shape==(504,15,17) and np.all(design[:,:,16]==1.)
        exposures=idx.ravel()
        np.testing.assert_array_equal(np.bincount(rows[exposures,0]),np.full(64,24))
        assert set(exposures)==set(range(504))
    return rows,design,idx,dose,vectors


def parts(mu, direction):
    wc=direction.copy()
    wc[:16]=0
    wc[16]=direction@mu
    wd=direction-wc
    np.testing.assert_allclose(mu@wd,0.,rtol=0.,atol=1.e-12)
    return wc,wd


def calibrate(data,ref,fit,rule):
    rows,X,idx,_,vectors=data
    assert not set(ref)&set(fit)
    ids=idx.ravel()
    sample=lambda subset: ids[np.isin(rows[ids,0],subset)]
    rid,gid=sample(ref),sample(fit)
    assert len(rid)==24*len(ref) and len(gid)==24*len(fit)
    mu=X[rid].mean((0,1))
    v=-vectors[gid,rule].mean(0)
    def rms(w):
        return float(np.sqrt(np.mean((X[gid]@w/4.)**2)))
    size=rms(v)
    assert size>0
    v*=.01/size
    wc,wd=parts(mu,v)
    scale=rms(wd)
    scale_factor=.01/scale if scale>0. else 0.
    assert abs(rms(v)-.01)<1.e-12
    np.testing.assert_allclose((X[rid]@wd).mean(),0.,atol=1.e-11)
    coefs=np.stack((wc,wd,v,scale_factor*wd))
    assert np.isfinite(coefs).all()
    return dict(mu=mu.tolist(),v=coefs.tolist(),ref=list(ref),train=list(fit),
                boost=scale_factor,rms=[rms(v0) for v0 in coefs],norm=size)


def seal_one(key,order):
    data=prepare_design(key)
    rows,X,idx,dose,vectors=data
    full={}
    folds=[]
    for f,first,last in (("A",order[:32],order[32:]),("B",order[32:],order[:32])):
        for r,name in enumerate(RULES):
            label=f+"/"+name
            c=calibrate(data,first,last,r)
            full[label]=c
            print(key,label,"RMS",np.round(c["rms"],8),"C",round(c["v"][0][-1],6),flush=True)
            for j in range(0,32,4):
                check=last[j:j+4]
                rest=last[:j]+last[j+4:]
                sub=calibrate(data,first,rest,r)
                assert not set(check)&(set(first)|set(rest))
                assert np.array_equal(sub["mu"],c["mu"])
                folds.append(dict(group=label,held=check,**sub))
    # Use each archived X5 direction unchanged. The 79 held-out events are
    # disjoint from every training graph, including the fixed centering sample.
    prior=[]
    for i,ids in enumerate(idx):
        used=sorted(set(rows[ids,0].tolist()))
        ref=[k for k in order if k not in used][:32]
        assert len(used)==4 and len(ref)==32
        mu=X[idx.ravel()[np.isin(rows[idx.ravel(),0],ref)]].mean((0,1))
        prior.append(dict(used=used,ref=ref,mu=mu.tolist(),v=dose[i].tolist()))
    return dict(full=full,internal=folds,prior=prior)


def frozen():
    p=OUT/"directions.json"
    lock=read(p)
    assert lock["script"]==sha(Path(__file__)) and lock["source"]==inputs()
    return lock


if __name__=="__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    src=inputs()
    sets=read(X3/"finished.json")["setup"]
    keys=sets["train_64"]["keys"]
    assert len(set(keys))==64 and all(len(k)==64 for k in keys)
    order=sorted(range(64),key=keys.__getitem__)
    used=set(keys)
    for split in ("val_20","id_24","ood_42","equal_pressure_24"):
        assert used.isdisjoint(sets[split]["keys"])
        used.update(sets[split]["keys"])
    archive={key:seal_one(key,order) for key in JOBS}
    save(OUT/"directions.json",dict(script=sha(Path(__file__)),source=src,keys=keys,
          order=order,tags=TAGS,config=archive))
    print("LOCK",sha(OUT/"directions.json"),flush=True)
