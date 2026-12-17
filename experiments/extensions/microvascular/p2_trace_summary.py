"""Read-only X7 evidence tables, with topology-clustered intervals and event-level provenance."""
from collections import defaultdict
from pathlib import Path
import csv
import sys

from p2_trace_probe import (np, A, HERE, ROOT, SRC, STEM, X3, JOBS, PANEL, sha, verify,
                            read, dump, table, concordant, metric, intervals)

MAIN=["read/logit","read/margin","lin/physical","lin/global","lin/edge0","lin/edge2",
      "lin/prev","lin/retain","lin/current","lin/proposal","lin/p_encoded","lin/p_pooled",
      "lin/p_joint","lin/p_feature","lin/six_aux","lin/z_feature","lin/shuffle_current",
      "rbf/current","rbf/p_feature"]


def key(r):
    return r["label"],r["policy"],r["split"],int(r["index"])


def read_rows(folder,tag):
    with (folder/(STEM+"_"+tag+".csv")).open(encoding="utf8",newline="") as fp:
        return list(csv.DictReader(fp))


def cluster_aggregate(scores,risks):
    # Reuse one bootstrap of base graphs across heads. The estimand is the
    # equal-weight mean of within-head AUCs, never a pool of scores or labels.
    setup=read(X3/"finished.json")["setup"]
    graphs=sorted(set(setup["id_24"]["keys"]+setup["ood_42"]["keys"]))
    n=len(graphs)
    assert n==40
    W=np.random.default_rng(1214).multinomial(n,np.full(n,1./n),size=5000)
    F=np.vstack((np.ones(n),W))
    out=[]
    for policy,task in (("z","risk"),("z","reduce"),("p","risk"),("p","next3"),("z","next3"),("z","fragile_reduce")):
        cols=[]
        for model in JOBS:
            name="reduce" if task=="fragile_reduce" else task
            subset=[q for q in scores if (q["label"],q["policy"],q["target"])==(model,policy,name)]
            if task=="fragile_reduce":
                subset=[q for q in subset if risks[model,q["index"]]]
            y=np.array([int(r["actual"]) for r in subset])
            m=np.eye(n)[[graphs.index(r["graph"]) for r in subset]]
            pos,neg=m[y==1],m[y==0]
            denominator=(F@pos.sum(0))*(F@neg.sum(0))
            mats=[]
            for name in MAIN:
                estimate=np.array([float(r[name]) for r in subset])
                mats.append(pos.T@concordant(y,estimate)@neg)
            powers=(F[:,:,None]*F[:,None,:]).reshape(len(F),-1)@np.array(mats).reshape(len(MAIN),-1).T
            cols.append(np.divide(powers,denominator[:,None],where=denominator[:,None]>0,
                                   out=np.full_like(powers,np.nan)))
        all_groups=np.array(cols)
        for arm,parts in (("h",[0,1]),("sq",[2,3]),("both",[0,1,2,3])):
            m=all_groups[parts].mean(0)
            for ix,name in enumerate(MAIN):
                if not np.isfinite(m[0,ix]):
                    continue
                record=dict(policy=policy,target=task,arm=arm,probe=name,mean=m[0,ix],**intervals(m[1:,ix]))
                for short,cmp in (("logit","read/logit"),("gru","lin/current"),("physical","lin/physical"),
                                  ("pooled","lin/p_pooled"),("margin","read/margin")):
                    diff=m[:,ix]-m[:,MAIN.index(cmp)]
                    record.update({short:diff[0],short+"_lo":intervals(diff[1:])["lo"],
                                   short+"_hi":intervals(diff[1:])["hi"]})
                out.append(record)
    return out


def count_paths(data):
    out=[]
    for which in ("entry","last"):
        pts=[v["steps"][0 if which=="entry" else -1] for v in data]
        col=lambda k: np.array([v[k] for v in pts])
        out.append(dict(point=which,n=len(pts),immediate=(col("delay")==1).sum(),
                 covered=col("in_set").sum(),top=col("top").sum(),strongest=col("top_w").sum(),
                 mean_weight=col("mass").mean(),median_weight=np.median(col("mass")),
                 missing_or_low=(col("mass")<.05).sum(),chance=col("chance").mean(),
                 chance_weight=col("uniform").mean(),effective=col("neff").mean(),
                 fraction=np.mean(col("active")/col("n")),theta=col("theta").mean(),
                 above_half=(col("theta")>.5).sum(),minimum=col("theta").min()))
    return out


def count_logits(data):
    col=lambda k:np.array([v[k] for v in data])
    theta=1/(1+np.exp(-col("value")))
    risk=col("exit")<=15
    z=col("value")
    centered=z-col("base")
    return dict(n=len(z),stable=(~risk).sum(),lost=risk.sum(),bias=col("bias").mean(),
                reference=col("base").mean(),mean=z.mean(),spread=z.std(),ln_min=z.min(),ln_max=z.max(),
                positive=(z>0).sum(),without_bias=((z-col("bias"))>0).sum(),
                mean_theta=theta.mean(),theta_min=theta.min(),theta_max=theta.max(),
                stable_theta=theta[~risk].mean(),fragile_theta=theta[risk].mean(),
                centered_up=(centered[~risk]>0).sum(),centered_down=(centered[risk]<0).sum(),
                **{f:col(f).std() for f in ("pool","energy","mass")},
                **{f+"_avg":col(f).mean() for f in ("pool","energy","mass")})


def count_endpoint(sub):
    col=lambda k:np.array([r[k] for r in sub])
    hit=col("actual")>0
    other=col("other")>0
    s=col("s")>0
    f=col("f")>0
    a=col("hat_s")>0
    b=col("hat_f")>0
    count=lambda cond:int(cond.sum())
    rec=dict(n=len(sub),lost=count(hit),other_prevent=count(hit&~other),other_new=count(~hit&other),
        pure_s_rescue=count(hit&~s),pure_f_rescue=count(hit&~f),
        s_only=count(hit&~s&f),f_only=count(hit&s&~f),neither=count(hit&s&f),both=count(hit&~s&~f),
        possible=count(hit&~(s&f&other)),no_case=count(hit&s&f&other),
        s_sole_forecast_correct=count(hit&~s&f&~a&b),f_sole_forecast_correct=count(hit&s&~f&a&~b),
        endpoints_differ=count(s!=f),forecast_picks_right=count((s!=f)&(s==a)&(f==b)),
        no_warning=count(hit&~a&~b),replace_harmed=count(hit&other&(col("other_remain")==0)),
        moved_both=count(hit&other&(col("other_new")>0)),theta_up=count(col("theta")>.5))
    assert rec["possible"]+rec["no_case"]==rec["lost"]
    for match,decision,name in ((~s&f,col("ms")>col("mf"),"s"),(s&~f,col("mf")>col("ms"),"f")):
        rec.update({name+"_only_safe":count(match),name+"_ranked":count(match&decision),
                    name+"_ranked_on_loss":count(match&decision&hit)})
    # The continuous margin is available to the head; the alarm threshold is diagnostic only.
    for name,bad,score in (("s",s,-col("ms")),("f",f,-col("mf")),("actual",hit,-col("m0")),
                           ("actual_s",hit,-col("ms")),("actual_f",hit,-col("mf")),
                           ("actual_theta",hit,-col("theta"))):
        meter=metric(bad.astype(int),score,col("t"))
        rec[name+"_auc"]=meter["auc"]
        rec[name+"_ap"]=meter["ap"]
    for actual,pred,name in ((s,a,"s"),(f,b,"f")):
        rec.update({name+"_tp":count(actual&pred),name+"_tn":count(~actual&~pred),
                    name+"_fp":count(~actual&pred),name+"_fn":count(actual&~pred)})
    return rec


def read_artifacts():
    probe=A/"probe"
    doc=read(probe/"receipts.json")
    assert doc["lock"]==verify()
    assert all(sha(probe/q)==s for q,s in doc["files"].items())
    assert sha(SRC/"routes.json")=="202e765c89608748b389cd004b2473c986d8dd8c22f3770ebbb08196ad5e6a41"
    assert sha(SRC/"endpoint.json")=="f5dbc0f5efce14583affc81807d3c9db471a8844abc067f5834610e8312a099a"
    route,ep=read(SRC/"routes.json"),read(SRC/"endpoint.json")
    assert route["code"]==sha(HERE/"p2_trace_paths.py")
    # The original X7 ledger predates unique output names across rule and seed.
    assert ep["script"]==sha(A/"sealed_code/p2_trace_endpoint.py")
    assert ep["plan"]==sha(ROOT/"experiments/protocols"/(STEM.replace("TRACE","TRACE_ENDPOINT")+".md"))
    assert route["source"]==ep["source"]==doc["lock"]["input"]
    log=[x for m in JOBS for x in route["results"][m]["logits"]]
    events=[x for m in JOBS for x in route["results"][m]["events"]]
    return log,events,ep


def link(log,events,tags,states):
    # The per-split local event number is not the pooled row number in SCORES.
    index={key(r):r for r in log}
    states={key(dict(r,split=r["part"])):r for r in states if r["part"] in PANEL}
    assert len(index)==len(log)==536 and index.keys()==states.keys()
    data={}
    for label in JOBS:
        with np.load(SRC/(label+".npz")) as src:
            for pol in ("z","p"):
                for split in PANEL:
                    sub=split+"/"+pol+"/d/"
                    fields=np.stack([src[sub+k] for k in ("min0","min_s","min_f","shadow","accept")],-1)
                    for j,i in enumerate(src[sub+"row"]):
                        data[label,pol,split,i]=fields[j]
    window=defaultdict(list)
    for r in tags:
        k=key(r)
        m0,ms,mf,logit,alpha=data[k][r["t"]]
        assert abs(1/(1+np.exp(-logit))-r["theta"])<1.e-11
        assert (r["hat_s"]==0)==(ms>=0) and (r["hat_f"]==0)==(mf>=0)
        assert (r["actual"]>0)==(states[k]["states"][r["t"]+1]=="0")
        assert r["first"]==(r["t"]==index[k]["tau"])
        for var in ("s","f","other","hat_s","hat_f"):
            assert r[var]==r[var+"_remain"]+r[var+"_new"]
        r.update(graph=states[k]["graph"],edge=states[k]["edge"],m0=m0,ms=ms,mf=mf,executed=alpha)
        window[k].append(r)
    assert window.keys()==index.keys()
    for k,row in index.items():
        state=states[k]
        row.update(graph=state["graph"],edge=state["edge"])
        assert row["tau"]==int(state["t"]) and (row["exit"]<16)==bool(int(state["risk"]))
        assert abs(row["value"]-row["base"]-row["pool"]-row["energy"]-row["mass"])<1.e-10
        assert [a["t"] for a in window[k]]==list(range(row["tau"],min(15,row["exit"])))
        assert abs(window[k][0]["theta"]-float(state["shadow"]))<1.e-11
    assert set(map(key,events))=={k for k,v in index.items() if v["exit"]<=15}
    steps=[]
    for r in events:
        k=key(r)
        for v,a in zip(r["steps"],window[k],strict=True):
            assert v["t"]==a["t"] and abs(v["theta"]-a["executed"])<1.e-11
            assert abs(v["m0"]-a["m0"])<1.e-11
            assert (v["lag"]==1)==(a["actual"]>0)
            item=dict(**a,tau=r["tau"],exit=r["exit"])
            item.update({"trace_"+q:w for q,w in v.items() if q not in ("t","theta","m0")})
            steps.append(item)
    return steps


def actions(states,scores):
    chosen=[r for r in states if r["policy"]=="z" and r["part"] in PANEL]
    rows=[]
    for label in (*JOBS,"all"):
        sub=[s for s in chosen if label in (s["label"],"all")]
        for risk in (0,1):
            for best in (-1,0,1):
                fit=[s for s in sub if int(s["risk"])==risk and int(s["best"])==best]
                after=lambda k:sum("0" not in s[k][int(s["t"])+1:] for s in fit)
                last=lambda k:sum(int(s[k][-1]) for s in fit)
                rows.append(dict(label=label,risk=risk,best=best,n=len(fit),
                                 above_half=sum(float(s["shadow"])>.5 for s in fit),
                                 below_half=sum(float(s["shadow"])<.5 for s in fit),
                                 hold49=after("less_ok"),hold50=after("states"),hold51=after("more_ok"),
                                 last49=last("less_ok"),last50=last("states"),last51=last("more_ok")))
    risk={(s["label"],s["index"]):int(s["actual"]) for s in scores if s["policy"]=="z" and s["target"]=="risk"}
    table2=[]
    for j in JOBS:
        sample=[s for s in scores if s["policy"]=="z" and s["target"]=="reduce" and s["label"]==j]
        fit=[s for s in sample if risk[j,s["index"]]]
        assert len(fit)==sum(int(s["risk"]) for s in chosen if s["label"]==j)
        for name in MAIN:
            y=np.array([int(s["actual"]) for s in fit])
            x=np.array([float(s[name]) for s in fit])
            t=np.array([int(s["t"]) for s in fit])
            table2.append(dict(label=j,probe=name,**metric(y,x,t)))
    return rows,risk,table2


def account(ep):
    gate=read(A/"gate.json")
    checks=[trial for model in gate["checks"].values() for trial in model.values()]
    staged=[v for run in checks for v in run["cost"]]
    jobs=read(A/"done.json")["jobs"]
    parts=[block for name in JOBS for block in read(SRC/(name+".json"))["pack"]["details"].values()]
    runs=[r for s in parts for r in s["receipt"]["runs"].values()]
    receipts=[r["cost"] for r in ep["ledger"]]
    total=lambda v:sum(x["equilibria"] for x in v)
    ledgers=lambda q:[x["ledger"] for x in q]
    main=ledgers(runs)
    guard=ledgers(staged)
    all_ledger=main+guard+receipts
    assert all(k["all_systems"]==k["equilibria"] and k["adjoints"]==0 for k in all_ledger)
    assert total(main)==4*(2*455+2*79)*16 and total(receipts)==3*len(ep["records"])
    assert sum(len(v["corrections"]) for v in staged+runs)==0
    return dict(gate=total(guard),main=total(main),endpoint=total(receipts),total=total(all_ledger),
                reported_mass=max(x["peak_mass"] for x in all_ledger),
                independent_mass=max(s["checks"][p]["max_residual"] for s in parts for p in ("z","p")),
                independent_pair=max(s["checks"].get("sides",0) for s in parts),
                rebuild=max(max(s["checks"][p]["rebuild"].values()) for s in parts for p in ("z","p")),
                gate_seconds=sum(x["seconds"] for x in staged),run_seconds=sum(x["seconds"] for x in runs),
                by_job_seconds={k:q["seconds"] for k,q in jobs.items()},endpoint_seconds=ep["seconds"],
                gate_discrepancies={item:[max(v["checks"][item][i] for v in checks
                                               if len(v["checks"][item])>i) for i in range(4)]
                                    for item in checks[0]["checks"]})


def main(dest):
    log,events,ep=read_artifacts()
    states=read_rows(A/"probe","STATES")
    scores=read_rows(A/"probe","SCORES")
    steps=link(log,events,ep["records"],states)
    actions_table,risks,subset=actions(states,scores)
    results=dict(ACTIONS=actions_table,FRAGILE=subset,LOGIT_RAW=log,STEPS=steps,
                 DECISIONS=ep["records"],BOOT=cluster_aggregate(scores,risks))
    paths=[];doses=[];endpoint=[]
    for pol in ("z","p"):
        for label in (*JOBS,"h","sq","all"):
            select=lambda c:[r for r in c if pol==r["policy"] and label in (r["label"],r["label"][:-1],"all")]
            prefix=dict(label=label,policy=pol)
            ev=select(events)
            doses.append(dict(**prefix,**count_logits(select(log))))
            for variant,x in (("all",ev),("delayed",[r for r in ev if r["exit"]-r["tau"]>1])):
                for y in count_paths(x):
                    paths.append(dict(**prefix,scope=variant,**y))
            slots=select(ep["records"])
            for variant,x in (("all",slots),("entry",[r for r in slots if r["first"]]),
                              ("later",[r for r in slots if not r["first"]])):
                endpoint.append(dict(**prefix,scope=variant,**count_endpoint(x)))
    results.update(ROUTES=paths,LOGITS=doses,ENDPOINT=endpoint)
    # Spot-check the vectorized four-way bootstrap against the separate fits.
    probes=read_rows(A/"probe","PROBES")
    for r in results["BOOT"]:
        if r["arm"]!="both" or r["target"]=="fragile_reduce":
            continue
        matches=[float(x["auc"]) for x in probes if x["panel"]=="external" and x["policy"]==r["policy"]
                 and x["target"]==r["target"] and x["model"]+"/"+x["feature"]==r["probe"]]
        assert len(matches)==4 and abs(np.mean(matches)-r["mean"])<1.e-12
    stats=account(ep)
    dest.mkdir(exist_ok=False)
    for group,rows in results.items():
        table(dest,group,rows)
    doc=dict(cost=stats,code=sha(Path(__file__)),references={p.name:sha(p) for p in
            (SRC/"verified.json",SRC/"routes.json",SRC/"endpoint.json",A/"probe"/"receipts.json")},
            rows={k:len(v) for k,v in results.items()},sha256={p.name:sha(p) for p in sorted(dest.glob("*.csv"))})
    dump(dest/(STEM+"_SUMMARY.json"),doc)
    print(doc["rows"],stats)


if __name__=="__main__":
    main(Path(sys.argv[1]))
