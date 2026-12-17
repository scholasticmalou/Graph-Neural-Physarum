"""X6 checks computed from sealed decisions and full physical states; no new solve."""
from pathlib import Path

import numpy as np
import torch

from p2_center_lock import OUT, TAGS, JOBS, read, save, sha
from p2_center_run import signature
from p2_center_replay import ops, hashes, panels, models


def sigmoid(x):
    return np.exp(-np.logaddexp(-x,0.))


def hidden(z,params):
    def transform(x,j):
        v=x@params[j+".0.weight"].T+params[j+".0.bias"]
        return v*sigmoid(v)
    def scale(x,s):
        return x/np.hypot(x,s)
    states=z["features"]
    assert not states[:,0,:,:,1].any()
    np.testing.assert_allclose(states[:,1:,:,:,1],np.diff(states[...,0],axis=1),atol=1.e-12,rtol=0.)
    chunk=np.stack([z["gain"],z["B"]],-1)
    items=transform(scale(states,params["scales"]),"object")
    pooled=(items*z["weight"][...,None]).sum(-2)
    return transform(np.concatenate((pooled,scale(chunk,[.05,.01])),axis=-1),"merge")


def soft_mass(b,scores,dose):
    total=b.sum(-1,keepdims=True)
    den=np.where(total>0,total,1.)
    centered=np.where(b>0,scores-(scores*b).sum(-1,keepdims=True)/den,0.)
    a=centered/(.1*np.sqrt((b*centered**2).sum(-1,keepdims=True)/den+1.e-16))
    # Solve in direct coordinates, independently of the kernel's upper-half transform.
    lo=a.min(-1,keepdims=True)-64.
    hi=a.max(-1,keepdims=True)+64.
    for _ in range(68):
        mid=(lo+hi)/2
        amount=(b/(1+np.exp(np.clip(mid-a,-700.,700.)))).sum(-1,keepdims=True)
        lo,hi=np.where(amount>dose*total,mid,lo),np.where(amount>dose*total,hi,mid)
    return b*sigmoid(a-(lo+hi)/2)


def packet(key,tag,params,calibration,graphs,occ,keys,meta):
    path=OUT/key/(tag+".npz")
    assert sha(path)==meta["data"] and keys==meta["keys"]
    with np.load(path) as d:
        z={k:d[k] for k in d.files}
    assert all(np.isfinite(v).all() for v in z.values())
    n,t,m=z["ok"].shape
    rec=meta["receipt"]
    assert (n,t,m)==(len(TAGS),16,len(keys))
    assert rec["systems"]["equilibria"]==rec["systems"]["all_systems"]==m*t*n
    assert rec["systems"]["adjoints"]==0 and rec["systems"]["peak_mass"]<1.e-8
    side=meta["side"]
    ids=torch.arange(m).repeat(n)
    g=graphs["D"].slice(ids)
    mask=None if occ is None else occ[ids]
    def slab(k):
        y=z[k]
        return y.transpose(1,0,2,*range(3,y.ndim)).reshape(t,n*m,*y.shape[3:])
    fields={side+"_"+name:slab(name) for name in ("x","P","Q","G","obj","power","beta","cap_deficit")}
    fields[side+"_tgt"]=(g.capillary_mask&g.edge_mask).numpy()
    residual=ops.validate(fields,g,mask,side,dict(calls=dict(systems=m*t*n)))
    valid=z["cap_deficit"].max(-1)<=1.e-6
    assert np.array_equal(valid,z["ok"])
    b=hidden(z,params)
    assert np.max(abs(z["feature"]-b))<1.e-10
    assert np.allclose(b[:,0],b[:1,0],rtol=0.,atol=1.e-10)
    first=np.where(valid[0].any(0),valid[0].argmax(0),16)
    start=np.arange(15)[None,:,None]>=first[None,None,:]
    landmark=meta["kind"]=="landmark"
    live=np.broadcast_to(start,z["theta"].shape) if landmark else np.ones_like(z["theta"],bool)
    assert np.array_equal(live,z["live"])
    if landmark:
        for k in ("x","Q","P","feature","full","source"):
            y=z[k]
            active=np.arange(y.shape[1])[:,None]<=first[None,:]
            np.testing.assert_allclose(y[:,active]-y[:1,active],0.,atol=1.e-9,rtol=0)
        assert rec["hidden_err"]<1.e-10
    pred=np.zeros_like(z["theta"])
    for i,label in enumerate(TAGS[1:],1):
        f,r,k=label.split("/")
        setting=calibration["full"][f+"/"+r]
        mu=np.asarray(setting["mu"])[:16]
        v=np.asarray(setting["v"])[2]
        c=v[-1]+mu@v[:16]
        d=(b[i]-mu)@v[:16]
        pred[i]={"C":c,"D":d,"S":c+d,"D_eq":setting["boost"]*d}[k]
    np.testing.assert_allclose(z["theta"],sigmoid(pred*live),rtol=0,atol=1.e-11)
    assert np.all(z["theta"][0]==.5)
    s,f=z["source"],z["full"]
    w=z["theta"][...,None]
    diff=f-s
    if key[0]=="h":
        y=s+w*diff
    else:
        sc=z["credit"]/np.where(diff==0,1.,abs(diff))
        y=s+soft_mass(diff.clip(min=0),sc,w)-soft_mass((-diff).clip(min=0),sc,w)
    act=z["x"][:,1:]
    location=float(abs(y-act).max())
    assert location<1.e-10,location
    tv=lambda p,q:abs(p-q).sum(-1)/2.
    B=tv(f,s)
    np.testing.assert_allclose(tv(act,s),B*z["theta"],atol=4.e-12,rtol=0)
    np.testing.assert_allclose(tv(act,f),B*(1-z["theta"]),atol=4.e-12,rtol=0)
    assert np.allclose(z["x"][:,0],z["x"][:1,0],atol=1.e-12,rtol=0.)
    small=dict(ok=valid,design=b[0],power=z["power"],delay=z["rho"],gap=z["cap_deficit"].max(-1),
           theta=z["theta"],eligible=z["live"],movement=tv(act,z["x"][:,:-1]),
           amp=B,net=tv(act[:,-1],z["x"][:,0]),shift=tv(act,act[:1]),obj=z["obj"])
    status=dict(mass=residual,projection=location,latent=float(abs(z["feature"]-b).max()),
          dose=float(abs(z["theta"]-sigmoid(pred*live)).max()),**rec)
    return small,status


def audit():
    source=read(OUT/"done.json")
    assert source["seal"]==signature() and set(source["jobs"])==set(JOBS)
    stamp=dict(done=sha(OUT/"done.json"),code=sha(Path(__file__)))
    config=read(OUT/"directions.json")["config"]
    maps=panels()
    summaries={}
    for key in JOBS:
        path=OUT/(key+"_eval.npz")
        receipt=path.with_suffix(".json")
        if receipt.exists():
            record=read(receipt)
            assert record["lock"]==stamp and record["data"]==sha(path)
            summaries[key]=sha(receipt)
            continue
        net=models(key,"cpu")
        assert hashes(net)==source["jobs"][key]["weights"]
        weights={k:v.numpy() for k,v in net[1].state_dict().items()}
        metrics={}
        checks={}
        for tag,h in source["jobs"][key]["files"].items():
            f=OUT/key/(tag+".json")
            assert sha(f)==h
            ref=read(f)
            assert ref["seal"]==source["seal"] and ref["receipt"]["weights"]==hashes(net)
            group,occ,ids=maps[ref["split"]]
            data,checks[tag]=packet(key,tag,weights,config[key],group,occ,ids,ref)
            metrics.update({tag+"/"+k:v for k,v in data.items()})
        for split in ("event_id_24","event_ood_42"):
            for field in ("design","theta","power","gap","ok"):
                parts=[metrics[split+"_D_"+part+"/"+field] for part in ("full","landmark")]
                if field!="design":
                    parts=[v[0] for v in parts]
                assert np.array_equal(*parts), (key,split,field)
        systems=sum(rec["systems"]["all_systems"] for rec in checks.values())
        assert systems==350*17*16
        np.savez_compressed(path,**metrics)
        save(receipt,dict(lock=stamp,data=sha(path),reports=checks,systems=systems))
        summaries[key]=sha(receipt)
        print(key,systems,max(x["mass"] for x in checks.values()),max(x["projection"] for x in checks.values()),flush=True)
    save(OUT/"verified.json",dict(lock=stamp,summaries=summaries))
    print("VERIFIED",sha(OUT/"verified.json"),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    audit()
