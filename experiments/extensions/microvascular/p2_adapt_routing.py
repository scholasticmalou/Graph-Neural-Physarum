"""X25 post hoc accounting on the same 446 archived events; no candidate or new solve."""
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HOME = Path(__file__).resolve().parent
OUT = HOME/"routing_full"
PARENT = "356ab0675a35d19b149ab0126d54175f2eebecd20945b763f1a44f74090d5511"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def block(arm,seed,tag):
    name = f"{arm}{seed}_"+("event" if tag=="300" else "small")
    path = HOME/f"fields/{name}_{tag}_event.npz"
    meta = HOME/f"release/{name}.json"
    proof = json.loads((HOME/"release/complete.json").read_bytes())
    assert sha(meta)==proof["jobs"][name]
    d = json.loads(meta.read_bytes())["fields"][tag+"_event"]
    assert d["raw"]==sha(path)
    fields = "tgt valid x Q G q_s q_f qmin power source full proposal alpha theta executed_preview ok"
    with np.load(path) as z:
        return {k:z[k] for k in fields.split()},d["events"],d["history"]


def compare(job):
    seed,tag = job
    a,ids,key = block("global_heads",seed,tag)
    b,events,hist = block("global_live",seed,tag)
    assert ids==events and key==hist
    for k in ("tgt","valid","qmin","x","Q"):
        v,w = (d[k][0] if k in ("x","Q") else d[k] for d in [a,b])
        np.testing.assert_array_equal(v,w)
    rows=[]
    for policy,d in [("global_heads",a),("global_live",b)]:
        cap,minimum = d["tgt"],d["qmin"]
        scale = np.maximum(minimum,.1)
        q,actual = d["Q"][:-1],d["Q"][1:]
        m0=(abs(q)-minimum+1.e-6)/scale
        m1=(abs(actual)-minimum+1.e-6)/scale
        assert np.array_equal(np.where(cap,m0,np.inf).min(-1)>=0,d["ok"][:-1])
        worst0=np.where(cap,m0,np.inf).min(-1,keepdims=True)
        worst1=np.where(cap,m1,np.inf).min(-1)
        weak=cap&(m0==worst0)
        weight=weak/weak.sum(-1,keepdims=True)
        x,y=d["x"][:-1],d["x"][1:]
        a0,h=d["alpha"][...,None],d["theta"][...,None]
        s,f,p=d["source"],d["full"],d["proposal"]
        np.testing.assert_allclose(y-x,a0*(s-x+h*(f-s)+(p-s-h*(f-s))),atol=2.e-12,rtol=0)
        pred = d["executed_preview"]
        share = a0*(d["q_s"]-q)
        mix = a0*h*(d["q_f"]-d["q_s"])
        extra = pred-q-share-mix
        secant=(q+pred)/np.where(abs(q)+abs(pred)>0,abs(q)+abs(pred),1.)
        effect = lambda u:(u*secant*weight/scale).sum(-1)
        remain=((abs(actual)-abs(pred))*weight/scale).sum(-1)
        turnover=worst1-(m1*weight).sum(-1)
        delta=worst1-worst0[...,0]
        assert turnover.max()<1.e-10
        residual=abs(delta-effect(share)-effect(mix)-effect(extra)-remain-turnover)
        assert residual.max()<1.e-9
        # Exact symmetric product split on the same initially weakest capillaries.
        conduct = d["G"]
        drop = abs(d["Q"])/np.where(d["valid"],conduct,1.)
        own = ((conduct[1:]-conduct[:-1])*.5*(drop[:-1]+drop[1:])*weight/scale).sum(-1)
        network = ((drop[1:]-drop[:-1])*.5*(conduct[:-1]+conduct[1:])*weight/scale).sum(-1)
        split_error=abs(delta-own-network-turnover)
        assert split_error.max()<1.e-9
        xfer=np.maximum(y-x,0.)
        deficit=cap&(m0<0)
        vulnerable=cap&(m0<.02)
        fields=dict(start=worst0[...,0],end=worst1,change=delta,own=own,network=network,
                    split_error=split_error,weak_count=weak.sum(-1),
                    base=effect(share),mixture=effect(mix),placement=effect(extra),
                    remainder=remain,handoff=turnover,residual=residual,
                    spend=xfer.sum(-1),to_def=(xfer*deficit).sum(-1),
                    to_vulnerable=(xfer*vulnerable).sum(-1),to_target=(xfer*cap).sum(-1),
                    least_net=((y-x)*weight).sum(-1),cap_net=((y-x)*cap).sum(-1),
                    cut_def=(np.maximum(x-y,0.)*deficit).sum(-1),
                    replace=(a0*np.abs(p-s-h*(f-s))).sum(-1)*.5,
                    slope_s=effect(d["q_s"]-q),slope_f=effect(d["q_f"]-q),
                    power=d["power"][1:]/d["power"][:-1]-1)
        for i,j in np.ndindex(delta.shape):
            first=a["ok"][:,j].any()
            second=b["ok"][:,j].any()
            label=("both" if second else "heads_only") if first else ("live_only" if second else "neither")
            rows.append(dict(seed=seed,batch=tag,t=i+1,j=j,arm=policy,group=label,
                             graph=key[ids[j]["graph_idx"]],occluded=ids[j]["occluded_edge"],
                             **{k:float(v[i,j]) for k,v in fields.items()}))
    return rows


if __name__=="__main__":
    assert sha(HOME/"release/complete.json")==PARENT
    with ProcessPoolExecutor(5) as pool:
        rows=sum(pool.map(compare,[(i,t) for i in [0,1] for t in ["id_24","ood_42","42","150","300"]]),[])
    assert len(rows)==2*446*15
    OUT.mkdir(exist_ok=False)
    path=OUT/"components.csv"
    with path.open("x",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    rec=dict(rows=len(rows),source=sha(Path(__file__)),parent=PARENT,csv=sha(path),
             max_error=max(v["residual"] for v in rows),drop_error=max(v["split_error"] for v in rows))
    (OUT/"complete.json").write_text(json.dumps(rec,indent=2))
    print(rec)
