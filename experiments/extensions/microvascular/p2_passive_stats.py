"""X5b diagnostic tables. Action signs, high-leverage events, batched head directions."""
from pathlib import Path
import sys

import numpy as np

from p2_passive_cross import ARCH, HERE, JOBS, STEM, history, read, sha, table, dump

LAB=ARCH/"lab"
NAMES=("gradient","unit","secant","secant_unit")
TOL=1.e-12


def check_loss(data):
    # Independent summation by onset probabilities, not the backward differences.
    r,e=data["rho"],data["energy"]
    assert np.array_equal(data["ok"][...,1:],r==0.)
    val=e.mean(-1)+8.534755102590253*r.mean(-1)
    np.testing.assert_allclose(val,data["old"],rtol=1.e-12,atol=1.e-12)
    delta=np.log1p(.02)
    eps=delta/15
    rev=lambda x: np.cumsum(x[...,::-1],axis=-1)[...,::-1]
    suf=eps*np.log1p(rev(np.expm1(r/eps)))
    keep=np.exp(-suf/delta)
    pi=np.diff(keep,axis=-1,prepend=0.,append=1.)
    assert pi.min()>-1.e-13
    score=np.arange(15)+1/(1+np.exp(-rev(e)/np.arange(15,0,-1)))
    misses=r.mean(-1)
    value=(pi[...,:15]*score).sum(-1)+pi[...,15]*(15+misses/(1+misses))
    np.testing.assert_allclose(value,data["time"],atol=1.e-12,rtol=1.e-12)


def cohorts(keys,ok):
    first,stay,held=history(ok)
    exit_step=np.where(held|(first==16),16,np.argmax(np.maximum.accumulate(ok,1)&~ok,1))
    t=np.arange(15)[None,:]
    intact=keys[:,1,None]<0
    stage=np.where(intact,np.where(t==0,"intact_0","intact_later"),
          np.where(t<first[:,None],"acute",np.where(t<exit_step[:,None]-1,
          np.where(held[:,None],"held","before"),np.where(t==exit_step[:,None]-1,
          np.where(held[:,None],"held","fall"),"after"))))
    return stage,first,stay,held


def action_rows(name,census,raw):
    keys=census["key"]
    stage,first,stay,held=cohorts(keys,raw["ok"][:,0])
    ok=raw["ok"]
    _,stays,holds=history(ok)
    base=ok[:,0,-1:]
    actions=[]
    for rule in ("old","time"):
        g=census["clean_"+rule+"_action"]
        d=(raw[rule][:,16:]-raw[rule][:,1:16])/.02
        acted=np.abs(g)>TOL
        informative=np.abs(d)>TOL
        wrong=acted & informative & (np.sign(g)!=np.sign(d))
        correct=acted & informative & ~wrong
        def pick(arr):
            return np.where(acted,np.where(g>0,arr[:,1:16],arr[:,16:]),arr[:,0:1])
        cost=raw[rule]
        loss=pick(cost)-cost[:,0:1]
        y=pick(ok[:,:,-1])
        stayed=pick(holds)
        change=pick(stays)-stay[:,None]
        labels=list(zip(*np.indices(g.shape).reshape(2,-1)))
        for i,t in labels:
            actions.append(dict(label=name,arm=name[:-1],seed=name[-1],loss=rule,graph=keys[i,0],
              edge=keys[i,1],side="N" if keys[i,2] else "D",t=t,phase=stage[i,t],
              g=g[i,t],slope=d[i,t],activity=int(acted[i,t]),joint=int(acted[i,t]&informative[i,t]),
              flip=int(wrong[i,t]),align=int(correct[i,t]),drop=loss[i,t],bigger=int(loss[i,t]>TOL),
              better=int(loss[i,t]<-TOL),hard_gain=int(y[i,t] and not base[i,0]),
              hard_loss=int(base[i,0] and not y[i,t]),held_gain=int(stayed[i,t] and not held[i]),
              held_loss=int(held[i] and not stayed[i,t]),stay=change[i,t],
              reach=first[i],baseline_stay=stay[i],real_move=.01*raw["exchange"][i,0,t],
              other_sign=int(abs(d[i,t]*.02)>1.e-6),logs=cost[i,0],minus=cost[i,1+t],plus=cost[i,16+t]))
    return actions


def batch_rows(name,census,single,head):
    keys=census["key"]
    assert np.array_equal(census["clean_ok"],single["ok"][:,0])
    ids=head["ids"]
    directions=head["direction"]
    np.testing.assert_allclose(head["analytic"],census["clean_time_action"],rtol=0.,atol=0.)
    np.testing.assert_allclose(head["finite"],(single["time"][:,16:]-single["time"][:,1:16])/.02)
    for a,b in ids:
        assert not set(keys[a,0]).intersection(keys[b,0])
        assert (keys[a[:4],:2]==keys[a[4:],:2]).all()
    rows=[]
    for arm,kind in enumerate(NAMES):
        vec=head["vectors"][:,arm//2]
        if arm%2:
            norm=np.linalg.norm(vec,axis=1,keepdims=True)
            vec=vec/np.where(norm==0,1.,norm)
        batch_sum=vec[ids[:,0]].sum(1)
        rel=np.linalg.norm(vec[ids[:,0]],axis=2)
        dom=rel.max(1)/rel.sum(1)
        r=vec[ids[:,0]]
        a=r[:,:4]; b=r[:,4:]
        oppose=((a*b).sum(-1)<0.).sum(1)
        v=directions[:,arm]
        order=(v*batch_sum).sum(-1)/(np.linalg.norm(v,axis=1)*np.linalg.norm(batch_sum,axis=1))
        np.testing.assert_allclose(order,-1.,atol=1.e-12,rtol=0)
        ref=directions[:,0]
        angle=(ref*v).sum(-1)/(np.linalg.norm(ref,axis=1)*np.linalg.norm(v,axis=1))
        for p,which in enumerate(("same","other")):
            idx=ids[:,p]
            design=census["clean_design"][idx]
            expected=np.einsum("bnkf,bf->bnk",design,v)
            ideal=np.sqrt(np.mean((expected/4)**2,axis=(1,2)))
            if p==0:
                np.testing.assert_allclose(ideal,.01,atol=1.e-12,rtol=0)
            plus=head["dose"][:,p,arm,0]
            minus=head["dose"][:,p,arm,1]
            np.testing.assert_allclose(plus[:,:,0],1./(1.+np.exp(-expected[:,:,0])),atol=1.e-9,rtol=0)
            np.testing.assert_allclose(minus[:,:,0],1./(1.+np.exp(expected[:,:,0])),atol=1.e-9,rtol=0)
            high,low=head["time"][:,p,arm].mean(-1).transpose(1,0)
            base=single["time"][idx,0].mean(-1)
            new=head["ok"][:,p,arm,0]
            prev=single["ok"][idx,0]
            _,stay,hold=history(new)
            _,stay0,hold0=history(prev)
            pwr=head["energy"][:,p,arm,0,:,-1]-single["energy"][idx,0,-1]
            acute=keys[idx,1]>=0
            dn=(~acute)[:,:4]
            both=new[:,:,-1]&prev[:,:,-1]
            e=head["energy"][:,p,arm,0,:,-1]
            old=single["energy"][idx,0,-1]
            win=new[:,:,-1]&(np.expm1(e)<-1e-8)
            win0=prev[:,:,-1]&(np.expm1(old)<-1e-8)
            for i in range(len(idx)):
                prior=prev[i,:,-1]; curr=new[i,:,-1]; occ=acute[i]; mutual=both[i]
                def ints(v):
                    return int(v.sum())
                rows.append(dict(label=name,arm=name[:-1],seed=name[-1],method=kind,
                       sample=which,step=i,target=i if p==0 else head["mates"][i],
                       baseline=base[i],chosen=high[i],reverse=low[i],
                       improve=int(high[i]<base[i]-TOL),worse=int(high[i]>base[i]+TOL),
                       wins=int(high[i]<low[i]-TOL),delta=high[i]-base[i],dominance=dom[i],opposing=oppose[i],
                       cos=angle[i],linear=ideal[i],rms=np.sqrt(np.mean((plus[i]-.5)**2)),
                       n=ints(occ),ok0=ints(prior&occ),ok=ints(curr&occ),
                       held0=ints(hold0[i]&occ),held=ints(hold[i]&occ),
                       stay=(stay[i]-stay0[i])[occ].sum(),pairs=ints(dn[i]),
                       win0=ints(win0[i,:4]&win0[i,4:]&dn[i]),win=ints(win[i,:4]&win[i,4:]&dn[i]),
                       both=ints(mutual),log_ratio=pwr[i,mutual].sum(),
                       support_to_next=int(head["mates"][i]),safe0=ints(prior),safe=ints(curr)))
    return rows

def action_summary(data):
    summaries=[]
    for label in ("h0","h1","sq0","sq1","h","sq","all"):
        for loss in ("time","old"):
            selected=[row for row in data if row["loss"]==loss and label in (row["label"],row["arm"],"all")]
            for name in ("all","D","N","intact_0","intact_later","acute","held","before","fall","after",
                         "early","middle","late","resolved","occlusion"):
                def belongs(r):
                    if name=="resolved":
                        return r["other_sign"]
                    if name=="occlusion":
                        return r["edge"]>=0
                    return name in ("all",r["side"],r["phase"],("early","middle","late")[r["t"]//5])
                rows=[r for r in selected if belongs(r)]
                if not rows:
                    continue
                field=lambda k:np.asarray([r[k] for r in rows])
                weight=abs(field("g"))
                flip=field("flip").astype(bool)
                top=np.argsort(-weight)[:int(np.ceil(len(rows)*.01))]
                dd=field("drop")
                good=field("joint").astype(bool)
                ix=weight>1.e-12
                row=dict(label=label,loss=loss,group=name,n=len(rows),joint=int(good.sum()),
                    align=int(field("align").sum()),flip=int(flip.sum()),silent=int((~good).sum()),
                    flip_pct=100*flip.mean(),weight=weight.sum(),
                    wrong_mass=weight[flip].sum()/weight.sum() if weight.sum() else None,
                    finite_wrong=abs(field("slope"))[flip].sum()/abs(field("slope")).sum()
                                 if abs(field("slope")).sum() else None,
                    top_n=len(top),top_flip=int(flip[top].sum()),
                    top_mass=weight[top].sum()/weight.sum() if weight.sum() else None,
                    pct90=float(np.quantile(weight,.9)),maximum=weight.max(),
                    delta=dd.mean(),better=int(field("better").sum()),worse=int(field("bigger").sum()),
                    negative_even_if_aligned=int(((dd>TOL)&(field("align")==1)).sum()),
                    no_effect=int((~ix).sum()),stay_delta=field("stay").sum(),
                    earlier=int((field("stay")<0).sum()),later=int((field("stay")>0).sum()),
                    **{k:int(field(k).sum()) for k in ("hard_gain","hard_loss","held_gain","held_loss")})
                summaries.append(row)
    return summaries


def batch_summary(data):
    out=[]
    for label in (*JOBS,"h","sq","all"):
        for group in ("same","other"):
            for name in NAMES:
                sel=[r for r in data if label in ("all",r["arm"],r["label"]) and
                     r["sample"]==group and r["method"]==name]
                col=lambda k: np.asarray([r[k] for r in sel])
                out.append(dict(label=label,sample=group,method=name,n_batch=len(sel),
                     avg_delta=col("delta").mean(),median_delta=np.median(col("delta")),
                     first10=np.quantile(col("delta"),.1),last10=np.quantile(col("delta"),.9),
                     wins_reverse=col("wins").sum(),better=col("improve").sum(),worse=col("worse").sum(),
                     rms=np.sqrt(np.mean(col("rms")**2)),dominant=(col("dominance")>.9).sum(),
                     cos=np.median(col("cos")),flips=(col("cos")<0).sum(),
                     against=(col("opposing")).sum(),pairs=col("pairs").sum(),
                     win0=col("win0").sum(),win=col("win").sum(),
                     injured=col("n").sum(),ok0=col("ok0").sum(),ok=col("ok").sum(),
                     held0=col("held0").sum(),held=col("held").sum(),
                     stay=col("stay").sum()/col("n").sum(),
                     both=col("both").sum(),power=100*np.expm1(col("log_ratio").sum()/col("both").sum())))
    return out


def decompose(name,keys,single,head):
    out=[]
    for j,m in enumerate(NAMES):
        for s,mode in enumerate(("same","other")):
            ix=head["ids"][:,s]
            val=head["time"][:,s,j,0]
            state=head["ok"][:,s,j,0]
            original=single["ok"][ix,0]
            e=head["energy"][:,s,j,0,:,-1]-single["energy"][ix,0,-1]
            delta=val-single["time"][ix,0]
            _,st,hold=history(state)
            _,st0,hold0=history(original)
            status=(state[:,:,-1].astype(int)-original[:,:,-1].astype(int))
            pressure=(hold.astype(int)-hold0.astype(int))
            for a in np.unique(ix):
                graph,edge,n=keys[a]
                hit=ix==a
                out.append(dict(label=name,method=m,sample=mode,graph=graph,edge=edge,
                       side="N" if n else "D",count=hit.sum(),shift_sum=delta[hit].sum(),
                       shift_mean=delta[hit].mean(),shift_max=delta[hit].max(),
                       better=(delta[hit]<-TOL).sum(),worse=(delta[hit]>TOL).sum(),
                       gain=(status[hit]>0).sum(),lost=(status[hit]<0).sum(),
                       held_gain=(pressure[hit]>0).sum(),held_lost=(pressure[hit]<0).sum(),
                       delay=(st-st0)[hit].sum(),logp=e[hit].mean()))
            np.testing.assert_allclose(sum(r["shift_sum"] for r in out if r["method"]==m and r["sample"]==mode),
                                       delta.sum(),rtol=1.e-12,atol=1.e-10)
    return out


def open_job(label,links):
    folder=LAB/("b_"+label)
    ledger={}
    raw={}
    for part in ("one","head"):
        path=folder/(part+".json")
        assert sha(path)==links[part]
        rec=read(path)
        assert rec["lock"]["engine"]==sha(HERE/"p2_passive_probe.py")
        assert rec["lock"]["source"]==sha(LAB/"a_done.json")
        assert rec["data"]==sha(path.with_suffix(".npz"))
        with np.load(path.with_suffix(".npz")) as z:
            values={k:z[k] for k in z.files}
        check_loss(values)
        raw[part]=values
        correction=[dict(chunk=i,**v) for i,x in enumerate(rec["batches"]) for v in x["run"].get("corrections",[])]
        ledger[part]=dict(digest=rec["data"],systems=rec["systems"],seconds=rec["seconds"],corrections=correction,
           mass=max(v["run"]["cost"]["peak_mass"] for v in rec["batches"]),
           baseline=max(v["run"].get("baseline",{}).get("time",0.) for v in rec["batches"]))
    return raw["one"],raw["head"],ledger


def report(dest):
    receipt=read(LAB/"b_done.json")
    assert receipt["gate"]==sha(LAB/"b_gate.json")
    assert receipt["code"]==sha(HERE/"p2_passive_continue.py")
    assert receipt["refine"]==sha(HERE/"p2_factors_refine.py")
    assert receipt["source"]==sha(LAB/"a_done.json")
    action=[]; batches=[]; attr=[]; all_cost={}
    for label in JOBS:
        single,head,all_cost[label]=open_job(label,receipt["jobs"][label]["files"])
        with np.load(LAB/f"census_{label}.npz") as z:
            census={k:z[k] for k in z.files}
        action+=action_rows(label,census,single)
        batches+=batch_rows(label,census,single,head)
        attr+=decompose(label,census["key"],single,head)
    assert len(action)==60480 and len(batches)==6144
    a=action_summary(action)
    b=batch_summary(batches)
    for v in a:
        if v["group"]=="all" and v["loss"]=="time":
            print("action",v["label"],v["n"],v["flip"],v["wrong_mass"],v["delta"])
    for v in b:
        if v["label"]=="all":
            print("batch",v["sample"],v["method"],v["better"],v["avg_delta"],v["ok"]-v["ok0"],v["held"]-v["held0"])
    dest.mkdir(exist_ok=False)
    for key,entries in (("ACTIONS",a),("BATCH",b),("BATCH_DETAIL",batches),("EVENTS",attr),("DECISIONS",action)):
        table(dest,key,entries)
    dump(dest/(STEM+"_DETAIL.json"),dict(cost=all_cost,seal=sha(LAB/"b_done.json"),
                      code=sha(Path(__file__)),aggregation=sha(HERE/"p2_passive_cross.py"),
                      trial=read(LAB/"b_gate.json")))


if __name__=="__main__":
    report(Path(sys.argv[1]))
