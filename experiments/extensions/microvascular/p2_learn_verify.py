"""Independent dense NumPy replay of the synthetic decisions. Torch only decodes weights."""
from pathlib import Path
import sys
import json

import numpy as np
import torch

from p2_x_verify import nominal, sha
from p2_x2_verify import reallocate, sig, GEOM
from p2_results import ROOT, DEST, read, TOL, TEST, EVENTS, table
from p2_x2_stats import read_rows

X1 = Path(sys.argv[5])
X2 = Path(sys.argv[3])


def predict(arm, params, items, w, gain, B):
    if arm=="halfsoft":
        return np.full_like(B,.5)
    def linear(v,k):
        return v @ params[k+".weight"].T+params[k+".bias"]
    def silu(v):
        return v*sig(v)
    inp = items/np.hypot(items,params["scales"])
    enc = silu(linear(inp,"object.0"))
    other = np.stack((gain,B),1)
    y = np.concatenate(((w[...,None]*enc).sum(1),other/np.hypot(other,[.05,.01])),1)
    return sig(linear(silu(linear(y,"merge.0")),"merge.2"))[:,0]


def check(net, arm, A, fixed, lo, cap, mins, x, p, q, G, s, f):
    H = np.delete(A,fixed,axis=0)
    K = (H[None]*G[:,None])@H.T
    D = np.eye(len(H))[None]/np.diagonal(K,axis1=1,axis2=2)[:,:,None]
    R = np.eye(len(lo))[None]-(G[:,:,None]*H.T[None])@(D-.25*D@K@D)@H
    start = nominal(x,lo)
    def forward(z):
        conduct = G*nominal(z,lo)/start
        a = (conduct-G)*(p@A)
        flux = q + (R@a[...,None])[...,0]
        return a,flux,(flux**2/conduct).sum(-1)
    u,qs,ps = forward(s)
    v,qf,pf = forward(f)
    gain = 2*(ps-pf)/(ps+pf)
    scale = np.maximum(mins,.1)
    margins = np.stack([(abs(z)-mins)/scale for z in (q,qs,qf)],1)
    order = np.where(cap,margins,np.inf)
    cutoff = np.sort(order,axis=2)[:,:,min(1,len(lo)-1)]
    low = order.min(1)
    chosen = cap & ((low<0)|(order<=cutoff[...,None]+1.e-12).any(1))
    a = -low/.02
    v0 = np.where(a<-32,a,np.log(np.logaddexp(0,a.clip(min=-32))))
    masked = np.where(chosen,v0,-np.inf)
    weight = np.exp(masked-masked.max(1,keepdims=True))
    weight /= weight.sum(1,keepdims=True)
    current, ms, mf = np.moveaxis(margins,1,0)
    prev = np.concatenate((current[:1],current[:-1]),axis=0)
    features = np.stack((current,current-prev,ms,mf,mf-ms,mf-current),-1)
    selected = np.where(cap[None,:,None],features,0.)
    d = f-s
    t = predict(arm,net,selected,weight,gain,abs(d).sum(1)/2)
    credit = None
    y = s+t[:,None]*d
    if arm!="h":
        den = abs(qs)+abs(qf)
        slope = np.divide(qs+qf,den,out=np.zeros_like(qf),where=den>0.)
        credit = (((weight*slope/scale)[:,None,:]@R)[:,0])*(v-u)
        score = np.divide(credit,abs(d),out=np.zeros_like(d),where=d!=0.)
        y = s+reallocate(d.clip(min=0),score,t,True)-reallocate((-d).clip(min=0),score,t,True)
    return dict(features=selected,qs=qs,qf=qf,gain=gain,theta=t,weight=weight,
                members=chosen,x=y,credit=credit)


def audit():
    manifest = read(ROOT/"finished.json")
    receipt = read(ROOT/"sealed.json")
    assert sha(X2/"finished.json")==read(ROOT/"audited.json")["lock"]["gates"]["check"]["parent"]["x2"]
    with np.load(GEOM) as z:
        geom=dict(z)
    nets = {}
    for k,v in receipt["entries"].items():
        src = ROOT/k/"e24.pt"
        assert sha(src)==v["weights"]
        nets[k] = {a:v.numpy() for a,v in torch.load(src,map_location="cpu",weights_only=True).items()}
    result={}
    for name,expected in manifest["files"].items():
        path=ROOT/"runs"/name
        assert sha(path)==expected
        with np.load(path) as raw:
            info=json.loads(str(raw["meta"]))
            arm,part=info["label"],info["split"]
            bare=part.removeprefix("event_")
            net=nets.get(arm+str(info["seed"]))
            err=result.setdefault(arm,dict(states=0))
            assert bool(net)==(arm!="halfsoft")
            for b,fixed in (("D",[0,1,2,3]),("N",[0]),("M",[0,3])):
                if bare!=part and b!="D":
                    continue
                z = {k.removeprefix(b+"_"):raw[k] for k in raw.files if k.startswith(b+"_")}
                for j,key in enumerate(info["keys"]):
                    i=manifest["setup"][part]["events"][j]["graph_idx"] if bare!=part else j
                    assert manifest["setup"][bare]["keys"][i]==key
                    n=int(geom[bare+"_nodes"][i].sum())
                    valid=z["valid"][j]
                    u,v=geom[bare+"_edges"][i][:,valid]
                    A=(np.eye(n)[u]-np.eye(n)[v]).T
                    ans=check(net,arm,A,fixed,geom[bare+"_lo"][i,valid],z["tgt"][j,valid],
                       geom[bare+"_qmin"][i,valid],z["x"][:-1,j,valid],z["P"][:-1,j,:n],
                       z["Q"][:-1,j,valid],z["G"][:-1,j,valid],z["source"][:,j,valid],z["full"][:,j,valid])
                    for k,value in ans.items():
                        if value is None:
                            continue
                        expected=z[k][:,j]
                        if k=="x":
                            expected=expected[1:]
                        if value.ndim>=2:
                            expected=expected[:,valid]
                        if k=="members":
                            np.testing.assert_array_equal(value,expected)
                        else:
                            err[k]=max(err.get(k,0.),float(np.max(abs(expected-value))))
                    err["states"]+=15
    for k,v in result.items():
        assert v["states"]==8130 and v["x"]<1.e-9 and v["theta"]<1.e-9
        assert max(val for name,val in v.items() if name!="states")<1.e-7
    return result


def same_state():
    src = read(X1/"finished.json")
    pred = read_rows(ROOT/"forecast.csv")
    subset={(r["split"],int(r["seed"]),int(r["t"]),int(r["index"])):r for r in pred
           if r["split"] in EVENTS and r["ok"]=="1" and r["good_s"]=="1" and r["good_f"]=="0"}
    assert len(subset)==181
    rows=[]
    scale=read(ROOT/"sealed.json")["entries"]["h0"]["scale"]
    for part in EVENTS:
        for s in range(2):
            name=f"{part}_damage_gated{s}.npz"
            path=X1/"runs"/name
            assert sha(path)==src["files"][name]
            with np.load(path) as hist:
                cap=hist["D_tgt"]
                req=hist["D_qmin"]
                def values(prefix):
                    flow=hist["D_same_"+prefix+"_q"]
                    gap=np.where(cap,np.maximum(req-abs(flow)-TOL,0.),0.)
                    score=scale*np.log1p((gap/np.maximum(.1,req)).max(2))
                    return hist["D_same_"+prefix+"_p"],score
                pf,sf=values("f")
                for a in ("s","h","r"):
                    p,pen=values(a)
                    for (part0,s0,t,j),r in subset.items():
                        if (part,s)!=(part0,s0):
                            continue
                        assert sf[t,j]>0
                        assert a!="s" or pen[t,j]==0.
                        diff=np.log(pf[t,j]/p[t,j])
                        rows.append(dict(split=part,seed=s,t=t,index=j,graph=r["graph"],ref=a,
                            served=int(pen[t,j]==0), seen=int(float(r["ms"])>=0>float(r["mf"])),
                            hl=float(r["h"]),sql=float(r["sq"]),eff=diff,gap=sf[t,j]-pen[t,j],
                            cost=diff+sf[t,j]-pen[t,j]))
    table("same.csv",rows)
    out={}
    for a in ("s","h","r"):
        for group in ("all","seen"):
            take=[r for r in rows if r["ref"]==a and (group=="all" or r["seen"])]
            valid=[r for r in take if r["served"]]
            out[a+"/"+group]=dict(n=len(take),safe=len(valid),f_wins=sum(int(r["cost"]<0) for r in valid),
                                  f_saves=sum(int(r["eff"]<0) for r in valid))
    return out


if __name__=="__main__":
    errors=audit()
    match=same_state()
    root=read(ROOT/"finished.json")
    output=dict(rebuild=errors,same=match,sha=sha(DEST/"same.csv"),geometry=sha(GEOM),
                code=sha(Path(__file__)),source=sha(ROOT/"finished.json"),
                operators={f:sha(Path(__file__).with_name(f)) for f in ("p2_x_verify.py","p2_x2_verify.py")},
                physical_error=root["peak_mass"],archive=sha(ROOT/"archive.tar"),
                seal=sha(ROOT/"sealed.json"),e0=sha(ROOT/"audited.json"),
                protocol=sha(ROOT/"GENFP_MICRO_LEARN_2026-12-15.md"))
    with (DEST/"verify.json").open("x",encoding="utf8") as fp:
        json.dump(output,fp,indent=1,allow_nan=False)
    print(errors,match)
