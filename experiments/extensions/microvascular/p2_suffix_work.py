"""X4a. Compare energy estimates to archived endpoints or executed states, without a solve."""
from pathlib import Path
from collections import defaultdict
import sys
import numpy as np
from p2_x_verify import nominal
from p2_suffix import (X1,X3,GATE,GEOM,INTACT,EVENTS,TEST,LEARN,read,rows,table,
                       write,sha,lock,packet,reject)

ANCHORS = {"D":(0,1,2,3),"N":(0,),"M":(0,3)}
METHODS = ("raw","correct","upper","middle","kept")


def estimate(q,G,qhat,gz,anchors,free_source):
    """Valid edges only. 'kept' is the single-anchor-only U_q intervention."""
    if anchors<1 or not all(np.isfinite(v).all() and v.shape==q.shape for v in (q,G,qhat,gz)):
        raise ValueError("bad boundary/array")
    if not ((gz>0).all() and (G>0).all()):
        raise ValueError("non-positive conductance")
    p=(q*q/G).sum(-1)
    if not (p>0).all():
        raise ValueError("reference power must be positive for relative error")
    d=q/G
    raw=(qhat*qhat/gz).sum(-1)/p
    up=(gz*d*d).sum(-1)/p
    uq=(q*q/gz).sum(-1)/p
    if anchors==1:
        upper,lower=uq,1/up
        corr=raw-2*((qhat-q)*d).sum(-1)/p
        kept=uq
    elif not free_source:
        upper,lower=up,1/uq
        corr=kept=raw
    else:
        # Mixed: neither of the single-condition certificates is available.
        return dict(raw=raw,kept=raw)
    return dict(raw=raw,correct=corr,upper=upper,lower=lower,
                middle=np.sqrt(upper*lower),kept=kept)


def gate():
    q=np.array([[1.,0.,2.],[0.,3.,1.]])
    G=np.ones_like(q)
    reject(lambda:estimate(q,G,q,G,0,False))
    reject(lambda:estimate(q,G,-q,0*G,2,True))
    reject(lambda:estimate(q,G,np.full_like(q,np.nan),G,1,True))
    reject(lambda:estimate(q*0,G,q*0,G,1,True))
    for n,flag in ((1,True),(2,True),(4,False)):
        k=estimate(q,G,q,G,n,flag)
        assert all(np.allclose(v,1.) for v in k.values())
        z=estimate(q,G,.75*q,2*G,n,flag)
        reverse=estimate(-q[:,::-1],G[:,::-1],-.75*q[:,::-1],2*G[:,::-1],n,flag)
        for key,v in z.items():
            np.testing.assert_allclose(v,reverse[key])
            np.testing.assert_allclose(v,estimate(10*q,G,7.5*q,2*G,n,flag)[key])
        if n!=1:
            assert np.array_equal(z["kept"],z["raw"])
        if n==2:
            assert set(z)=={"raw","kept"}
    # A single anchored link at fixed external injection, conductance increases 5-fold.
    # Two local propagation passes give qhat=1+(1-.75)*4=2, while true q=1.
    single=np.ones((1,1))
    z=estimate(single,single,2*single,5*single,1,True)
    assert z["correct"][0]<0 and z["upper"][0]==.2
    return {k:float(v[0]) for k,v in z.items()}


def incidence(geom,bare,i,em,anchors):
    n=int(geom[bare+"_nodes"][i].sum())
    u,v=geom[bare+"_edges"][i][:,em]
    A=(np.eye(n)[u]-np.eye(n)[v]).T
    return np.delete(A,anchors,axis=0)


def forecast(H,lo,x,q,G,y):
    # Dense expression for the same local polynomial as P2-X. No system solve.
    gz=G*nominal(y,lo)/nominal(x,lo)
    pulse=(gz-G)*q/G
    div=pulse@H.T
    degree=G@abs(H).T
    a=div/degree
    corr=a-.25*((G*(a@H))@H.T)/degree
    return q+pulse-G*(corr@H),gz


def items(geom,part,b,seed,z,info,old=None):
    historical=old is not None
    emit="F" if historical else info["label"]
    pre=b+"_"
    x,G,q,p,em = (z[pre+k] for k in ("x","G","Q","power","valid"))
    bare=part.removeprefix("event_")
    anchors=ANCHORS[b]
    if historical:
        saved={key:old[pre+"same_"+key] for key in ("s_p","f_p","s_x","f_x","r_qs","r_qf")}
    else:
        saved={key:z[pre+key] for key in ("source","full","qs","qf","gain")}
    emax=qmax=0.
    rows0=[]
    for j,key in enumerate(info["keys"]):
        i=info["cases"][j]["graph_idx"] if bare!=part else j
        edge=em[j]
        lo=geom[bare+"_lo"][i,edge]
        H=incidence(geom,bare,i,edge,anchors)
        x0=x[:-1,j,edge]
        q0,conduct=q[:-1,j,edge],G[:-1,j,edge]
        # Anchor count and whether the prescribed free-node injection is nonzero
        # follow the original physical boundary record, not the learned global beta.
        b_init=q0[0]@H.T
        assert abs(q0@H.T-b_init).max()<1.e-7
        free_source=bool(abs(b_init).max()>1.e-7)
        assert free_source==(b in ("N","M"))
        estimates={}
        for tag in ("s","f"):
            action=saved[tag+"_x" if historical else ("source" if tag=="s" else "full")][:,j,edge]
            flow,gy=forecast(H,lo,x0,q0,conduct,action)
            expected=saved[("r_q" if historical else "q")+tag][:,j,edge]
            qmax=max(qmax,float(abs(flow-expected).max()))
            estimates[tag]=estimate(q0,conduct,flow,gy,len(anchors),free_source)
        if not historical:
            ps,pf=estimates["s"]["raw"],estimates["f"]["raw"]
            err=abs(2*(ps-pf)/(ps+pf)-saved["gain"][:,j])
            emax=max(emax,float(err.max()))
            predicted,gz=forecast(H,lo,x0,q0,conduct,x[1:,j,edge])
            estimates["y"]=estimate(q0,conduct,predicted,gz,len(anchors),free_source)
        if b=="M":
            assert all(set(a)=={"raw","kept"} for a in estimates.values())
            assert all(np.array_equal(a["raw"],a["kept"]) for a in estimates.values())
        # Truth is used only after constructing the estimates.
        truth=({label:saved[label+"_p"][:,j]/p[:-1,j] for label in ("s","f")}
               if historical else {"y":p[1:,j]/p[:-1,j]})
        estimates["x"]={k:np.ones(15) for k in estimates["s"]}
        truth["x"]=np.ones(15)
        for target,val in truth.items():
            pred=estimates[target]
            if "upper" in pred and bare==part:
                assert np.all(pred["lower"]<=val+1.e-9) and np.all(val<=pred["upper"]+1.e-9)
        comparisons=(("s","f"),("x","s"),("x","f")) if historical else (("x","y"),)
        for l,r in comparisons:
            left,right=estimates[l],estimates[r]
            cert=None
            if "upper" in left and bare==part:
                cert=(left["lower"]-right["upper"]>1.e-9).astype(int)-(left["upper"]-right["lower"]< -1.e-9).astype(int)
                assert ((cert==0)|(cert*(truth[l]-truth[r])>0)).all()
            mask=METHODS if b!="M" else ("raw","kept")
            for tag in mask:
                assert np.isfinite(left[tag]).all() and np.isfinite(right[tag]).all()
            for t in range(15):
                rows0.append(dict(source=emit,part=part,side=b,graph=key,seed=seed,index=j,t=t,
                    contrast=l+r,actual=float(truth[l][t]-truth[r][t]),
                    **{k:float(left[k][t]-right[k][t]) if k in mask else None for k in METHODS},
                    cert=None if cert is None else int(cert[t])))
        for tag in estimates:
            assert np.isfinite(estimates[tag]["kept"]).all() and (estimates[tag]["kept"]>0.).all()
        raw_s,raw_f=estimates["s"]["raw"],estimates["f"]["raw"]
        keep_s,keep_f=estimates["s"]["kept"],estimates["f"]["kept"]
        gain=2*(keep_s-keep_f)/(keep_s+keep_f)
        assert np.isfinite(gain).all() and (np.abs(gain)<2).all()
        if len(anchors)>1:
            np.testing.assert_array_equal(gain,2*(raw_s-raw_f)/(raw_s+raw_f))
    return rows0,dict(q=qmax,feature=emax,finite=len(info["keys"])*15)


def gather():
    with np.load(GEOM) as a:
        geometry=dict(a)
    rows0=[]
    check=[]
    setup=read(X3/"finished.json")["setup"]
    for part in (*INTACT,*EVENTS):
        for seed in (0,1):
            for arm in ("F",*LEARN):
                if arm=="F" and part=="equal_pressure_24":
                    continue
                def collect(z,info,v=None):
                    if part in EVENTS:
                        info["cases"]=setup[part]["events"]
                    for b in (("D",) if part in EVENTS else ("D","N","M")):
                        block,audit=items(geometry,part,b,seed,z,info,v)
                        assert audit["q"]<1.e-8 and audit["feature"]<1.e-9
                        rows0.extend(block)
                        check.append(dict(arm=arm,part=part,seed=seed,side=b,**audit))
                if arm=="F":
                    with packet(part,seed,GATE) as (z,info), packet(part,seed,X1) as (prior,_):
                        collect(z,info,prior)
                else:
                    with packet(part,seed,X3,arm) as (z,info):
                        collect(z,info)
    assert len(rows0)==5970*3+24390
    return rows0,check


def summary(rr):
    actual=np.asarray([r["actual"] for r in rr])
    up,down=actual>1.e-8,actual< -1.e-8
    out=dict(n=len(rr),lower=int(up.sum()),higher=int(down.sum()),flat=int((abs(actual)<=1.e-8).sum()))
    if rr[0]["cert"] is not None:
        out["cert"]=sum(abs(v["cert"]) for v in rr)
    for k in METHODS:
        if rr[0][k] is None:
            continue
        pred=np.asarray([r[k] for r in rr])
        error=abs(pred-actual)*100.
        out[k]=dict(yes=int((pred[up]>0).sum()),no=int((pred[down]<0).sum()),
                    correct=int((pred[up]>0).sum()+(pred[down]<0).sum()),
                    mae=float(error.mean()),bias=float((pred-actual).mean()*100.),
                    p95=float(np.quantile(error,.95)),worst=float(error.max()))
    return out


def run(dest):
    negative=gate()
    inputs=lock()
    rr,check=gather()
    groups=defaultdict(list)
    history={(v["split"],v["side"],int(v["seed"]),int(v["t"]),int(v["index"])):v
              for v in rows(X3/"work.csv")}
    for v in rr:
        b=("event" if v["part"] in EVENTS else ("equal_" if v["part"] not in TEST else "" )+v["side"])
        label="live" if v["contrast"]=="xy" else "F"
        key="/".join([label,b,v["contrast"]])
        groups[key].append(v)
        if v["contrast"]=="xy":
            groups[key+"/"+v["source"]].append(v)
        if v["t"]==0:
            groups[key+"/first"].append(v)
        if b in ("D","N") and v["contrast"]=="sf":
            old=history.pop((v["part"],b,v["seed"],v["t"],v["index"]))
            for new,prior in (("actual","actual"),("raw","raw"),("correct","corrected"),("upper","upper")):
                assert abs(v[new]-float(old[prior]))<1.e-8
            assert int(old["certified"])==v["cert"]
    assert not history
    reports={name:summary(v) for name,v in groups.items()}
    dest.mkdir(exist_ok=False)
    table(dest/"decisions.csv",rr)
    table(dest/"checks.csv",check)
    table(dest/"work.csv",[dict(panel=name,rule=k,**{col:report.get(col) for col in
          ("n","lower","higher","flat","cert")},**report[k])
          for name,report in sorted(reports.items()) for k in METHODS if k in report])
    write(dest/"work.json",dict(reports=reports,negative=negative,
          peak={k:max(v[k] for v in check) for k in ("q","feature")},
          n=sum(v["finite"] for v in check),script=sha(Path(__file__)),sources=inputs,
          files={p.name:sha(p) for p in dest.glob("*.csv")}))
    for key,v in reports.items():
        if key.endswith(("/sf","/xy","/xs","/xf")):
            print(key,v["n"],v["lower"],v["higher"],v.get("cert"),
                  [(k,v[k]["correct"],round(v[k]["mae"],5)) for k in METHODS if k in v])


if __name__=="__main__":
    run(Path(sys.argv[1]))
