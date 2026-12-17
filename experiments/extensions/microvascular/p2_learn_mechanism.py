"""Post-hoc decomposition of archived learning results. No model or simulator calls."""
from collections import defaultdict
from pathlib import Path
import json
import sys
import numpy as np

from p2_results import ROOT,DEST,sha,read,table,TEST,EVENTS,TOL
from p2_x2_stats import read_rows,cast

X2 = Path(sys.argv[3]).resolve()
X1 = Path(sys.argv[4]).resolve()
ANA = ROOT/"analysis"
SCALE = read(ROOT/"sealed.json")["entries"]["h0"]["scale"]


def describe(a):
    if len(a)==0:
        return {"n":0}
    z = np.asarray(a)
    return dict(n=len(z),mean=float(np.mean(z)),median=float(np.median(z)),
                q10=float(np.quantile(z,.1)),q90=float(np.quantile(z,.9)))


def census():
    gates = read(ROOT/"audited.json")
    data = defaultdict(list)
    detail = []
    for key,meta in gates["cases"].items():
        rec = read(ROOT/f"e0_{key}.json")
        assert rec["unique"]==meta["unique"]
        for r in rec["records"]:
            for mode in ("exposure","unique"):
                data[key[:-1],r["side"],mode].extend([r]*(r["repeats"] if mode=="exposure" else 1))
            if r["edge"]<0 or not r["exit"]:
                continue
            for t in range(r["first"],r["exit"]):
                detail.append(dict(arm=key[:-1],seed=key[-1],side=r["side"],graph=r["graph"],
                   edge=r["edge"],repeats=r["repeats"],first=r["first"],lost=r["exit"],
                   t=t,lag=r["exit"]-t,fall=r["exit_vjp"][t],eff=r["eff"][t],
                   service=r["gap"][t],total=r["complete"][t]))
    table("e0_exit.csv",detail)
    def signs(v):
        arr = np.asarray(v)
        return dict(**describe(v),up=int((arr<-1.e-12).sum()),down=int((arr>1.e-12).sum()))
    out = {}
    for (arm,side,mode),rr in data.items():
        start=[r for r in rr if r["edge"]<0]
        occ=[r for r in rr if r["edge"]>=0]
        lost=[r for r in occ if r["exit"]]
        prev=[(r,t) for r in lost for t in range(r["first"],r["exit"]-1)]
        v=dict(first=signs([r["direct"] for r in start]),full=signs([r["complete"][0] for r in start]),
               eff=signs([r["eff"][0] for r in start]),n=len(occ),lost=len(lost),
               any=sum(r["first"] is not None for r in occ),earlier=signs([r["exit_vjp"][t] for r,t in prev]),
               earlier_total=signs([r["complete"][t] for r,t in prev]),
               earlier_pressure=signs([r["gap"][t] for r,t in prev]),
               earlier_energy=signs([r["eff"][t] for r,t in prev]),
               reversed=sum(r["exit_vjp"][t]>1.e-12 and r["complete"][t]<-1.e-12 for r,t in prev),
               direct=signs([r["exit_vjp"][r["exit"]-1] for r in lost]))
        out[f"{arm}/{side}/{mode}"]=v
    return out


def objective(part,s,side,arm):
    name = f"{part}_damage_gated{s}.npz"
    if arm=="h":
        src,prefix=X1/"runs"/name,side+"_half_"
    elif arm=="rq":
        src,prefix=X2/"runs"/name,side+"_rq_"
    else:
        stem={"hl":"h","sql":"sq","sq0":"halfsoft"}[arm]
        src,prefix=ROOT/"runs"/f"{part}_{stem}{s}.npz",side+"_"
    assert sha(src)==read(src.parents[1]/"finished.json")["files"][src.name]
    with np.load(src) as z:
        cap = z[prefix+"tgt"]
        req = z[side+"_qmin"]
        q = z[prefix+"Q"]
        pw = z[prefix+"power"]
        missed = np.where(cap,np.maximum(0.,req-abs(q)),0.)
        np.testing.assert_allclose(missed,z[prefix+"cap_deficit"],rtol=0.,atol=1.e-11)
        penalty = SCALE*np.log1p((np.maximum(0.,missed[1:]-TOL)/np.maximum(req,.1)).max(2))
        cost = np.log(pw[1:]/pw[:1])
        ok = missed.max(-1)<=TOL
        assert np.array_equal(penalty==0.,ok[1:])
        return dict(pressure=penalty,eff=cost,score=penalty+cost,ok=ok,
                    short=(np.maximum(0.,missed-TOL)/np.maximum(req,.1)).max(2),
                    short0=missed.max(2))


def audit_loss():
    rows = []
    panel = {}
    for part in (*TEST,*EVENTS):
        for s in (0,1):
            for side in (("D",) if part in EVENTS else ("D","N","M")):
                panel = {k:objective(part,s,side,k) for k in ("h","sq0","rq","hl","sql")}
                for before,after in (("h","hl"),("sq0","sql"),("rq","hl"),("rq","sql")):
                    a,b = panel[before],panel[after]
                    for j in range(a["ok"].shape[1]):
                        def lifecycle(r):
                            ok=r["ok"][:,j]
                            first=ok.argmax() if ok.any() else -1
                            held=first>=0 and ok[first:].all()
                            fell=ok[:-1]&(~ok[1:])
                            return int(first),int(ok[-1]),int(held),int(1+fell.argmax()) if fell.any() else -1
                        f0,o0,h0,t0=lifecycle(a)
                        f1,o1,h1,t1=lifecycle(b)
                        v={k:(b[k]-a[k])[:,j] for k in ("eff","pressure","score")}
                        t=t1-1 if t1>0 else None
                        rows.append(dict(before=before,after=after,seed=s,split=part,idx=j,
                           side="event" if part in EVENTS else side,first0=f0,first=f1,
                           ok0=o0,ok=o1,held0=h0,held=h1,exit0=t0,exit=t1,
                           short=b["short"][t1,j] if t1>0 else None,
                           gap=b["short0"][t1,j] if t1>0 else None,
                           eff=v["eff"].mean(),pressure=v["pressure"].mean(),change=v["score"].mean(),
                           source=a["score"][:,j].mean(),actual=b["score"][:,j].mean(),
                           hit_cost=v["score"][t] if t is not None else None,
                           hit_eff=v["eff"][t] if t is not None else None,
                           hit_pen=v["pressure"][t] if t is not None else None,
                           final_eff=v["eff"][-1],final_pen=v["pressure"][-1],final_cost=v["score"][-1]))
    table("objective.csv",rows)
    groups = defaultdict(list)
    for r in rows:
        group = r["before"]+":"+r["after"]+"/"+r["side"]
        groups[group+"/all"].append(r)
        if r["held0"] and not r["held"]:
            groups[group+"/drop"].append(r)
            if r["exit"]>0:
                groups[group+"/relapse"].append(r)
        if r["ok0"] and not r["ok"]:
            groups[group+"/lost"].append(r)
    stats={}
    for name, group in groups.items():
        cols=("eff","pressure","change","hit_cost","hit_pen","hit_eff",
              "short","gap","final_cost","source","actual")
        stats[name]=dict(n=len(group),lower=sum(int(r["change"]<0) for r in group),
                         first_lower=sum(int(r["hit_cost"] is not None and r["hit_cost"]<0) for r in group),
                         terminal_lower=sum(int(r["final_cost"]<0) for r in group),
                         **{k:describe([v[k] for v in group if v[k] is not None]) for k in cols})
    return stats


def forecast():
    data=read(ROOT/"forecast.json")
    audit=read(ROOT/"work.json")
    assert data["data"]==sha(ROOT/"forecast.csv") and audit["file"]==sha(ROOT/"work.csv")
    assert audit["runner"]==sha(ROOT/"p2_learn_work.py") and data["runner"]==sha(ROOT/"p2_learn_forecast.py")
    assert audit["forecast"]==sha(ROOT/"forecast.json") and data["source"]==sha(ROOT/"finished.json")
    assert data["systems"]["equilibria"]==audit["ledger"]["equilibria"]==0
    z = read_rows(ROOT/"forecast.csv")
    grouped=defaultdict(list)
    for v in z:
        part = "event" if v["split"] in EVENTS else v["side"]
        row = {k:float(f) for k,f in v.items() if k not in ("split","graph","side")}
        pred, true = row["pred"], row["truth"]
        row["match"]=float(true*pred>0)
        row["bias"]=pred-true
        row["true_f_saves"]=float(true>0)
        grouped[part+"/all"].append(row)
        if row["t"]==0:
            grouped[part+"/initial"].append(row)
        if row["ok"] and row["good_s"] and not row["good_f"]:
            grouped[part+"/risk"].append(row)
            if row["mf"]<0<=row["ms"]:
                grouped[part+"/seen"].append(row)
        if row["ok"] and row["good_s"] and row["good_f"]:
            grouped[part+"/safe"].append(row)
    report={}
    for k,group in grouped.items():
        data={col:describe([r[col] for r in group]) for col in
              ("pred","truth","h","sq","risk_trend","h_hist","sq_hist","h_gain","sq_gain","m0","ms","mf","b")}
        for a in ("h","sq"):
            data[a].update(below=sum(v[a]<.5 for v in group),min=min(v[a] for v in group),
                  trend_abs=float(np.mean([abs(r[a+"_hist"]) for r in group])),
                  gain_abs=float(np.mean([abs(r[a+"_gain"]) for r in group])))
        report[k]=dict(n=len(group),sign=int(sum(r["match"] for r in group)),
                       fsaves=int(sum(v["true_f_saves"] for v in group)),
                       alert=sum(v["mf"]<0 for v in group),
                       closer_s=sum(v["mf"]<v["ms"] for v in group),**data)
    return report


def transitions():
    data=[cast(v) for v in read_rows(ANA/"paths.csv")]
    selected=("h","sq0","rq","hl","sql")
    paths = {(r["arm"],r["split"],r["seed"],r["index"]):r for r in data
             if r["split"] in EVENTS and r["arm"] in selected}
    states = read_rows(ANA/"signals.csv")
    track = {(r["arm"],r["split"],int(r["seed"]),int(r["index"]),int(r["t"])):r
             for r in states if r["split"] in EVENTS}
    rows = []
    audit={}
    for before,after in (("h","hl"),("sq0","sql"),("rq","hl"),("rq","sql"),("hl","sql"),("h","sq0")):
        keys=[k[1:] for k in paths if k[0]==before]
        assert len(keys)==158
        outcome={}
        for anchor in (5,10):
            both=[(paths[(before,*k)]["states"][anchor:], paths[(after,*k)]["states"][anchor:])
                  for k in keys]
            active=[(a,b) for a,b in both if a[0]==b[0]=="1"]
            outcome[str(anchor)]=dict(n=len(active),left=sum("0" not in a for a,b in active),
                                      right=sum("0" not in b for a,b in active))
        for seed in ("both",0,1):
            pairs=[(paths[(before,*k)],paths[(after,*k)]) for k in keys if seed=="both" or seed==k[1]]
            entry={}
            for flag in ("held","ok"):
                entry[flag]=dict(gain=sum(not x[flag] and y[flag] for x,y in pairs),
                                 loss=sum(x[flag] and not y[flag] for x,y in pairs))
            outcome[str(seed)]=entry
        for k in keys:
            x,y=paths[(before,*k)],paths[(after,*k)]
            if not x["held"] or y["held"] or y["first"]<0:
                continue
            at=y["states"].find("0",y["first"])
            assert at>0
            for t in range(max(0,at-3),at):
                v = track[after,*k,t]
                rows.append(dict(before=before,after=after,split=k[0],seed=k[1],index=k[2],graph=y["graph"],
                                first=y["first"],lost=at,t=t,lag=at-t,
                                **{j:float(v[j]) for j in
                                   ("m0","mf","ms","theta","B","dist","room","trend","gain")}))
        selected_rows=[r for r in rows if r["before"]==before and r["after"]==after]
        for lag in (1,2,3):
            rr=[r for r in selected_rows if r["lag"]==lag]
            if rr:
                outcome[f"lag{lag}"]=dict(n=len(rr),below=sum(r["theta"]<.5 for r in rr),
                        predicted=sum(r["mf"]<0 for r in rr),
                        safer=sum(r["mf"]<r["ms"] for r in rr),
                        **{k:describe([r[k] for r in rr]) for k in ("m0","mf","theta","room","dist","trend","gain")})
        audit[before+":"+after]=outcome
    table("exits.csv",rows)
    return audit


if __name__=="__main__":
    study = dict(source=sha(ANA/"summary.json"),code=sha(Path(__file__)),g0=census(),
                 objective=audit_loss(),forecast=forecast(),bounds=read(ROOT/"work.json")["result"],
                 transitions=transitions())
    study.update(files={f.name:sha(f) for f in DEST.glob("*.csv")})
    with (DEST/"mechanism.json").open("x",encoding="utf8") as f:
        json.dump(study,f,allow_nan=False,indent=1)
    for name in ("h:hl","sq0:sql","rq:hl","rq:sql"):
        z=study["transitions"][name]
        print(name,z["both"],z["5"],z["10"])
        for group in ("D","N","event"):
            for how in ("all","relapse","lost"):
                r=study["objective"].get(f"{name}/{group}/{how}")
                if r:
                    print(group,how,r["n"],"lower",r["lower"],r["first_lower"],r["terminal_lower"],
                          *(round(r[k]["mean"],5) for k in ("eff","pressure","change")))
