"""Train-only diagnostic readouts of the frozen X7 states. No change to any actor."""
import os
for lib in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[lib]="1"

from collections import defaultdict
import csv
from pathlib import Path
import hashlib
import json
import sys

import numpy as np


HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
STEM="GENFP_MICRO_TRACE_2026-12-15"
A=ROOT/"archive/micro_trace_20261215"
SRC=A/"extract"
X3=ROOT/"archive/micro_learn_20261215"
X5=ROOT/"archive/micro_passive_20261215/lab"
X6=ROOT/"archive/micro_center_20261215"
JOBS=("h0","h1","sq0","sq1")
PANEL=("event_id_24","event_ood_42")
RULES={"z":("risk","next3","reduce"),"p":("risk","next3")}


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def read(f):
    return json.loads(f.read_bytes())


def dump(file,value):
    with file.open("x",encoding="utf-8") as out:
        json.dump(value,out,allow_nan=False,indent=1,default=lambda v:v.item())


def table(dest,name,rows):
    with (dest/(STEM+"_"+name+".csv")).open("x",encoding="utf8",newline="") as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def verify():
    assert sha(SRC/"verified.json")=="9417a56d516edbc22aa545296fff3c2e51281fd8d457d9947e19eef226f98aba"
    main=read(SRC/"verified.json")
    assert main["script"]==sha(HERE/"p2_trace_extract.py") and main["source"]==sha(A/"done.json")
    assert read(A/"done.json")["lock"]==dict(version=sha(HERE/"p2_trace_run.py"),gate=sha(A/"gate.json"))
    gate=read(A/"gate.json")
    assert gate["lock"]["act"]==sha(HERE/"p2_trace_blocks.py")
    assert gate["lock"]["plan"]==sha(ROOT/"experiments/protocols"/(STEM+".md"))
    assert gate["gate"]==sha(HERE/"p2_trace_gate.py")
    for key,ss in main["entries"].items():
        file=SRC/(key+".json")
        assert sha(file)==ss and sha(file.with_suffix(".npz"))==read(file)["pack"]["data"]
    assert sha(X3/"finished.json")=="32d05957a55d65ef6afdec3ecdc13cb4a459730ed75fe47b0994653dfe7adb3f"
    assert sha(X6/"verified.json")=="82b975a9e97eb47e0d56f6a587cbdd97357bdfc079886623f3b56db6f61106bd"
    return dict(input=sha(SRC/"verified.json"),script=sha(Path(__file__)),code=gate["lock"])


def bank(key,policy):
    setup=read(X3/"finished.json")["setup"]
    training=setup["train_64"]["keys"]
    order=sorted(training)
    summary=read(SRC/(key+".json"))["pack"]["details"]
    features=defaultdict(list)
    columns=defaultdict(list)
    ref_file=X5/("panels_"+key+".npz")
    assert sha(ref_file)==read(X5/("a_"+key+".json"))["files"][ref_file.name]
    x6=X6/(key+"_eval.npz")
    assert sha(x6)==read(X6/(key+"_eval.json"))["data"]
    with np.load(SRC/(key+".npz")) as raw,np.load(x6) as z6,np.load(ref_file) as p5:
        for part in ("train0","train1","train2","train3",*PANEL):
            pre=part+"/"+policy+"/"
            for k in raw.files:
                if k.startswith(pre+"f/"):
                    features[k.split("/")[-1]].append(raw[k])
            field=lambda name:raw[pre+"d/"+name]
            selected=field("row")
            times=field("tau")
            ok=field("ok")
            assert np.array_equal(ok,field("traced")[selected])
            assert np.array_equal(ok.argmax(1),times) and (times<15).all()
            case=field("cases")
            assert np.array_equal(np.asarray(summary[part]["receipt"]["cases"])[selected],case)
            if part in PANEL:
                ids=np.array(setup[part]["keys"])[selected]
                assert np.array_equal(ids,np.array(setup[part[6:]]["keys"])[case[:,0]])
                assert not case[:,2].any()
                if policy=="z":
                    assert np.array_equal(field("traced"),z6[part+"_D_full/ok"][0].T)
                    prev=z6[part+"_D_full/power"][0].T
                    np.testing.assert_allclose(features["z_feature"][-1],
                          z6[part+"_D_full/design"][times,selected],rtol=1.e-6,atol=1.e-7)
                else:
                    assert np.array_equal(field("traced"),p5["p/"+part+"/D/clean/ok"].T)
                    prev=p5["p/"+part+"/D/clean/power"].T
                np.testing.assert_allclose(field("power"),prev,rtol=1.e-7,atol=1.e-7)
            else:
                ids=np.asarray(training)[case[:,0]]
            n=len(selected)
            fail=(~ok)&(np.arange(16)[None,:]>times[:,None])
            assert (field("step_dose")>0.).all() and (field("step_dose")<1.).all()
            info=dict(graph=ids,side=np.where(case[:,2]==1,"N","D"),edge=case[:,1],
                      part=np.full(n,part if part in PANEL else "train"),index=selected,
                      fold=np.array([order.index(k)%4 if k in order else -1 for k in ids]),
                      t=times,risk=fail.any(1).astype(int),
                      next3=np.where(times<=12,(fail&(np.arange(16)<=times[:,None]+3)).any(1),-1).astype(int),
                      direct=field("step_dose"),shadow=1./(1.+np.exp(-field("shadow")[np.arange(n),times])),
                      trajectory=ok)
            if policy=="z":
                vals=field("scores")
                choose=np.where((vals[:,0]<vals[:,1]-1.e-12)&(vals[:,0]<vals[:,2]-2.e-14),-1,
                       np.where((vals[:,2]<vals[:,1]-1.e-12)&(vals[:,2]<vals[:,0]-2.e-14),1,0))
                info.update(reduce=(choose<0).astype(int),best=choose,scores=vals,outcomes=field("outcomes"))
                assert np.array_equal(field("outcomes")[:,1],ok)
            for name,value in info.items():
                columns[name].append(value)
    z={k:np.concatenate(v) for k,v in columns.items()}
    x={k:np.concatenate(v) for k,v in features.items()}
    assert set(z["graph"][z["fold"]<0]).isdisjoint(training)
    assert all(v.shape[0]==len(z["t"]) and np.isfinite(v).all() for v in x.values())
    np.testing.assert_allclose(1./(1.+np.exp(-x["p_value"][:,0])),z["shadow"],atol=2.e-14,rtol=0.)
    assert not x["z_value"].any()
    return x,z


def kernel(train,test):
    mu=train.mean(0)
    std=train.std(0)
    use=std>1.e-10*np.maximum(abs(mu),1.)
    if not use.any():
        return None
    a=(train[:,use]-mu[use])/std[use]
    b=(test[:,use]-mu[use])/std[use]
    x=a@a.T/a.shape[1]
    y=b@a.T/a.shape[1]
    d=np.diag(x)
    dist=np.maximum(0.,d[:,None]+d[None,:]-2.*x)
    td=np.maximum(0.,(b*b).mean(1)[:,None]+d[None,:]-2.*y)
    upper=dist[np.triu_indices(len(a),1)]
    scale=np.median(upper[upper>1.e-12])
    assert scale>0.
    return ((x,y),(np.exp(-dist/(2*scale)),np.exp(-td/(2*scale))))


def ridge(train,test,targets):
    n=len(train)
    # Constant labels make the centered right-hand side identically zero.
    if np.all(targets==targets[0]):
        return [np.tile(targets[0].astype(float),(len(test),1))]*2
    blocks=kernel(train,test)
    if blocks is None or not len(test):
        return [np.tile(targets.mean(0),(len(test),1))]*2
    scores=[]
    for K,L in blocks:
        mean=K.mean(0)
        x=K-mean[None,:]-mean[:,None]+mean.mean()
        y=L-mean[None,:]-L.mean(1,keepdims=True)+mean.mean()
        coeff=np.linalg.solve(x+np.eye(n)*(.01*n),targets-targets.mean(0))
        scores.append(targets.mean(0)+y@coeff)
    return scores


def shuffled(labels,ids):
    bins=defaultdict(list)
    for name in sorted(set(ids)):
        group=np.flatnonzero(ids==name)
        bins[len(group)].append(group)
    result=labels.copy()
    for rows in bins.values():
        for x,y in zip(rows,rows[1:]+rows[:1]):
            result[x]=labels[y]
    return result


def estimate(x,z,task,side):
    select=(z["side"]==side)&(z[task]>=0)
    inside=select&(z["fold"]>=0)
    outside=select&(z["fold"]<0)
    splits=[(inside&(z["fold"]!=i),inside&(z["fold"]==i)) for i in range(4)]
    if outside.any():
        splits.append((inside,outside))
    out={}
    for fit,judge in splits:
        assert set(z["graph"][fit]).isdisjoint(z["graph"][judge])
        y=z[task][fit]
        assert len(y)>0
        t=np.column_stack([y,shuffled(y,z["graph"][fit])])
        for name,input0 in x.items():
            if name in ("time","z_value","p_value"):
                continue
            scores=ridge(input0[fit],input0[judge],t)
            for kind,pred in zip(("lin","rbf"),scores):
                out.setdefault(kind+"/"+name,np.full(len(select),np.nan))[judge]=pred[:,0]
                if name in ("p_feature","six_aux","current"):
                    out.setdefault(kind+"/shuffle_"+name,np.full(len(select),np.nan))[judge]=pred[:,1]
    out.update({"read/constant":np.zeros(len(select)),"read/clock":-z["t"].astype(float),
                "read/margin":-x["min_now"][:,0],"read/logit":-x["p_value"][:,0]})
    assert all(np.isfinite(v[select]).all() for v in out.values())
    return {name:pred[select] for name,pred in out.items()},np.where(select)[0]

def concordant(y,score):
    p=score[y==1][:,None]
    q=score[y==0][None,:]
    return .5*(1+np.sign(p-q))


def metric(y,score,t):
    matrix=concordant(y,score)
    mask=t[y==1][:,None]==t[y==0][None,:]
    # AP counts all ties en bloc. With no positive or no negative, mark a contrast undefined.
    area=ap=None
    if matrix.size:
        area=matrix.mean()
        order=np.argsort(-score,kind="stable")
        cut=np.r_[np.where(np.diff(score[order]))[0],len(y)-1]
        true=y[order].cumsum()[cut]
        ap=(np.diff(true,prepend=0)*true/(cut+1)).sum()/y.sum()
    return dict(n=len(y),pos=y.sum(),rate=y.mean(),auc=area,ap=ap,
                same_time=matrix[mask].mean() if mask.any() else None,matched_pairs=mask.sum())


def intervals(v):
    good=v[np.isfinite(v)]
    return dict(lo=float(np.quantile(good,.025)) if len(good) else None,
                hi=float(np.quantile(good,.975)) if len(good) else None,valid=len(good))


def clustered(y,pred,ids,graphs):
    gnum=len(graphs)
    rng=np.random.default_rng(1214)
    W=rng.multinomial(gnum,np.full(gnum,1/gnum),size=5000)
    keys=np.array([graphs.index(i) for i in ids])
    cells=np.eye(gnum)[keys]
    lo,hi=cells[y==1],cells[y==0]
    denom=(W@lo.sum(0))*(W@hi.sum(0))
    # Collapse all sample pairs into graph-pair contributions before sampling.
    syms=(W[:,:,None]*W[:,None,:]).astype(np.float64).reshape(5000,-1)
    X=np.stack([(lo.T@concordant(y,v)@hi).reshape(-1) for v in pred.values()])
    ratios=np.divide(syms@X.T,denom[:,None],where=denom[:,None]>0,
                     out=np.full((5000,len(X)),np.nan))
    return {k:ratios[:,i] for i,k in enumerate(pred)}


def examples(key,policy,labels):
    output=[]
    for i,graph in enumerate(labels["graph"]):
        rec={k:labels[k][i] for k in ("part","side","graph","edge","index","t",
                                      "risk","next3","direct","shadow","fold")}
        rec.update(label=key,policy=policy,states="".join(labels["trajectory"][i].astype(int).astype(str)),
                   best=None,less=None,neutral=None,more=None,less_ok=None,more_ok=None)
        if policy=="z":
            v=labels["scores"][i]
            minus,base,plus=labels["outcomes"][i]
            rec.update(best=labels["best"][i],less=v[0],neutral=v[1],more=v[2],
                       less_ok="".join(minus.astype(int).astype(str)),more_ok="".join(plus.astype(int).astype(str)))
        output.append(rec)
    return output


CONTRASTS=(("p_feature","read/logit"),("p_feature","read/margin"),("p_feature","z_feature"),
           ("p_feature","p_joint"),("p_feature","p_pooled"),("p_feature","six_aux"),
           ("p_feature","current"),("p_pooled","p_encoded"),("p_pooled","z_pooled"),
           ("six_aux","no_trend_aux"),("six","now_trend"),("six_aux","no_forecast_aux"),
           ("six_aux","read/margin"),("six_aux","forecast_min"),("current","physical"),
           ("current","gru_in"),("current","prev"),("edge2","edge0"),
           ("broadcast","global"),("proposal","current"),("forecast_min","read/margin"),
           ("p_feature","shuffle_p_feature"),("p_joint","p_pooled"),("p_feature","read/clock"))


def inspect_task(key,policy,task,side,x,z,setup):
    pred,ids=estimate(x,z,task,side)
    y,t=z[task][ids],z["t"][ids]
    fold=z["fold"][ids]
    train=fold>=0
    hold=~train
    rows=[];deltas=[];scores=[]
    sets={"oof":train}
    if side=="D":
        sets.update(external=hold,id=hold&(z["part"][ids]==PANEL[0]),ood=hold&(z["part"][ids]==PANEL[1]))
        graphs=sorted(set(setup["id_24"]["keys"]+setup["ood_42"]["keys"]))
        assert len(graphs)==40
        dist=clustered(y[hold],{k:v[hold] for k,v in pred.items()},z["graph"][ids][hold],graphs)
        for j,i in enumerate(ids):
            if hold[j]:
                info=dict(label=key,policy=policy,target=task,index=i,graph=z["graph"][i],edge=z["edge"][i],
                        split=z["part"][i],t=z["t"][i],actual=y[j])
                scores.append(dict(**info,**{k:pred[k][j] for k in sorted(pred)}))
    for panel,ix in sets.items():
        assert ix.any()
        fit_counts=[np.unique(y[train&(fold!=u)]).size for u in range(4)] if panel=="oof" else [np.unique(y[train]).size]
        ref=dict(label=key,arm=key[:-1],seed=key[-1],policy=policy,target=task,side=side,panel=panel,
                 one_class_fits=sum(q==1 for q in fit_counts),fit_n=int(train.sum()),fit_pos=int(y[train].sum()))
        for f,v in pred.items():
            kind,name=f.split("/")
            record=metric(y[ix],v[ix],t[ix])
            extra=intervals(dist[f]) if panel=="external" else dict(lo=None,hi=None,valid=None)
            rows.append(dict(**ref,model=kind,feature=name,dim=x[name].shape[1] if name in x else
                             x[name[8:]].shape[1] if name.startswith("shuffle_") else 1,
                             graphs=len(np.unique(z["graph"][ids][ix])),**record,**extra))
        if panel=="external":
            for kind in ("lin","rbf"):
                for a,b in CONTRASTS:
                    k=kind+"/"+a
                    q=kind+"/"+b if not b.startswith("read/") else b
                    ad=concordant(y[ix],pred[k][ix])
                    bd=concordant(y[ix],pred[q][ix])
                    if not ad.size:
                        continue
                    deltas.append(dict(**ref,model=kind,high=a,reference=b,delta=(ad-bd).mean(),
                                       **intervals(dist[k]-dist[q])))
    return rows,deltas,scores


def main(dest):
    source=verify()
    setup=read(X3/"finished.json")["setup"]
    records=[];contrast=[];scores=[];sample=[];packages={}
    for key in JOBS:
        for policy in RULES:
            x,z=bank(key,policy)
            sample.extend(examples(key,policy,z))
            for name,y in {**{"f/"+k:v for k,v in x.items()},**{"d/"+k:v for k,v in z.items()}}.items():
                packages[key+"/"+policy+"/"+name]=y
            for task in RULES[policy]:
                for side in ("D","N"):
                    rows,d,p=inspect_task(key,policy,task,side,x,z,setup)
                    records+=rows
                    contrast+=d
                    scores+=p
            print(key,policy,len(z["graph"]),int((z["fold"]<0).sum()),flush=True)
    assert sum(r["policy"]=="z" and r["part"]=="train" for r in sample)==1109
    dest.mkdir(exist_ok=False)
    table(dest,"PROBES",records)
    table(dest,"PAIRED",contrast)
    table(dest,"SCORES",scores)
    table(dest,"STATES",sample)
    np.savez_compressed(dest/"states.npz",**packages)
    dump(dest/"receipts.json",dict(lock=source,numpy=np.__version__,files={p.name:sha(p) for p in dest.glob("*")}))
    print("SCORED",len(records),len(contrast),len(scores))


if __name__=="__main__":
    main(Path(sys.argv[1]))
