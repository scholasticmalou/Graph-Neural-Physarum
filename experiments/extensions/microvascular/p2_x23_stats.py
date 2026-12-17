"""Audit and summarize X23 from the immutable server receipts and unrounded CSVs."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT/"archive/micro_rebalance_20261216/audit"
SPEC = "GENFP_MICRO_REBALANCE_2026-12-16"
OUT = ROOT/"results"
METHODS = ("old","S","H","T")
SEED = 231216


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def read_data():
    index = RAW/"complete.json"
    assert digest(index) == "13ef7eea07b96849a24b7c045b9f7162e6e51fbbe98f9160d03d4fde83d17594"
    data = json.loads(index.read_text())
    assert digest(Path(__file__).with_name("p2_x23_rebalance.py"))==data["sig"]["code"]
    assert digest(ROOT/f"experiments/protocols/{SPEC}.md")==data["sig"]["spec"]
    raw = []
    for job in data["jobs"]:
        file = RAW/(job["name"]+".csv")
        assert job["sig"]==data["sig"] and digest(file)==job["csv"]
        df = pd.read_csv(file, float_precision="round_trip", keep_default_na=False)
        assert len(df)==job["rows"]==job["budgets"]["equilibria"]
        raw.append(df)
    assert len(raw)==24
    costs = dict(wall=data["elapsed"],numerics={},clock={},counts={})
    for j in data["jobs"]:
        for k,v in j["checks"].items():
            costs["numerics"][k] = max(v,costs["numerics"].get(k,0.))
        for k,v in j["timing"].items():
            costs["clock"][k] = costs["clock"].get(k,0.)+v
        for k,v in [("factors",j["factors"]),("rhs",j["rhs"]),("truth",j["rows"]),
                    ("setup",j["src"]["setup"].get("equilibria",0))]:
            costs["counts"][k] = costs["counts"].get(k,0)+v
    return pd.concat(raw,ignore_index=True),costs


def paired(a,b,graphs):
    # Paired, event-weighted difference. Resample original graph IDs, not candidate actions.
    _, group = np.unique(graphs,return_inverse=True)
    n = group.max()+1
    counts = np.bincount(group)
    delta = np.bincount(group,weights=a.astype(float)-b.astype(float))
    ix = np.random.default_rng(SEED).integers(n,size=(10000,n))
    lo,hi = np.quantile(delta[ix].sum(1)/counts[ix].sum(1),[.025,.975])
    return dict(graphs=int(n),difference=delta.sum()/counts.sum(),lo=lo,hi=hi)


def decide(x):
    out = []
    for _, group in x.groupby(["pair","group"],sort=False):
        g = group.reset_index(drop=True)
        f = g.iloc[0]
        assert f.arm=="original"
        assert len(g.drop_duplicates(["arm","param"])) == len(g)
        steps = g.index[g.arm=="R"]
        assert g.loc[steps,"param"].is_monotonic_decreasing
        gain, truth = g.gain.to_numpy(),g.truth.to_numpy()
        success = (truth>=0)&(gain>1e-8)&(gain>=.5*max(0.,f.gain))
        meta = {k:f[k] for k in ("pair","group","graph","batch","side","seed","t","j")}
        for k in METHODS:
            pred = g[k].to_numpy()
            choices = np.r_[0,steps]
            allowed = choices[pred[choices]>=0]
            for rule,idx in [("max",pred.argmax()),("R",allowed[0] if len(allowed) else -1)]:
                hold = idx<0
                out.append(dict(**meta,method=k,rule=rule,chosen="hold" if hold else g.arm[idx],
                                param=0 if hold else g.param[idx],gain=0 if hold else gain[idx],
                                ok=bool(hold or truth[idx]>=0),hold=hold,witness=bool(not hold and success[idx]),
                                available=bool(success.any() if rule=="max" else success[choices].any()),
                                calls=len(pred) if rule=="max" else int(1+np.where(choices==idx)[0][0])
                                if not hold else len(choices)))
    return pd.DataFrame(out)


def main():
    x,costs = read_data()
    print(costs)
    summary,intervals,cuts,policy,details = [],[],[],[],[]
    for (c,s),d in x.groupby(["cohort","side"],sort=False):
        key = dict(cohort=c,side=s)
        a = d[d.arm=="original"].set_index(["pair","group"])
        b = d[(d.arm=="R")&(d.param==.5)].set_index(["pair","group"]).loc[a.index]
        assert a.graph.equals(b.graph) and a.target.equals(b.target)
        risk = a.index.get_level_values("group")=="first"
        assert (a.truth.lt(0)==risk).all() and risk.sum()*2==len(a)
        pos = risk & (b.truth>=0)
        centered = a.prop/(a.prop+a.finite)
        pack = a.reset_index()
        for name in (*METHODS,"truth"):
            for suffix in ("","_i"):
                pack["half_"+name+suffix] = b[name+suffix].to_numpy()
        cuts.append(pack)
        print(c,s,risk.sum(),"eligible",pos.sum(),"graphs",a.graph[risk].nunique(),
              "median prop",np.median(centered[risk]))
        def interval(name,u,v,mask):
            intervals.append(dict(**key,metric=name,**paired(u[mask],v[mask],a.graph[mask])))
        ok = {}
        for k in METHODS:
            correct = b[k]>a[k]+1e-12
            ok[k] = correct
            reverse = a[k]>b[k]+1e-12
            service = a[k]<0
            result = dict(**key,method=k,first=int(risk.sum()),eligible=int(pos.sum()),
                          correct=int(correct[pos].sum()),reverse=int(reverse[pos].sum()),
                          same_i=int((b[k+"_i"]>a[k+"_i"]+1e-12)[pos].sum()),
                          fixed=int((correct & (a.S>b.S+1e-12))[pos].sum()),
                          broken=int((~correct & ok["S"])[pos].sum()) if k in ("H","T") else 0,
                          hit=int(service[risk].sum()),false_alarm=int(service[~risk].sum()),
                          both=int((service & (b[k]>=0))[pos].sum()),
                          false_safe=int(((a[k]>=0)&(b[k]>=0))[pos].sum()),
                          pair=int((a[k].xs("first",level=1)<a[k].xs("stable",level=1)-1e-12).sum()),
                          mae_goal=float((a[k+"_i"]-a.truth_i)[risk].abs().median()),
                          med_bias=float((a[k]-a.truth)[risk].median()),
                          prop_med=float(centered[risk].median()))
            summary.append(result)
            print(k,*(result[m] for m in ["correct","reverse","same_i","fixed","broken","hit",
                                          "false_alarm","both","false_safe","pair","mae_goal","med_bias"]))
        interval("rank H-S",ok["H"],ok["S"],pos)
        interval("alert H-S",a.H<0,a.S<0,risk)
        interval("false H-S",a.H<0,a.S<0,~risk)
        if c=="direct":
            selected = decide(d)
            details.append(selected)
            for rule in ("max","R"):
                menu = selected[selected.rule==rule]
                choices = {k:menu[menu.method==k].set_index(["pair","group"]).loc[a.index] for k in METHODS}
                common = choices["H"].ok & choices["S"].ok & risk
                for k,v in choices.items():
                    r = dict(**key,rule=rule,method=k,available=int(v.available[risk].sum()),
                             safe=int(v.ok[risk].sum()),wins=int(v.witness[risk].sum()),
                             kept=int((v.witness & choices["S"].witness)[risk].sum()),
                             lost=int((~v.witness & choices["S"].witness)[risk].sum()),
                             harm=int((~v.ok[~risk]).sum()),hold=int(v.hold[risk].sum()),
                             controlloss=int((~v.witness[~risk] & v.available[~risk]).sum()),
                             control_hold=int(v.hold[~risk].sum()),calls=int(v.calls.sum()),
                             common=int(common.sum()),
                             mean_gain_HS=float(v.gain[common].mean()) if common.any() and k in ["H","S"] else None)
                    policy.append(r)
                    print(rule,k,*list(r.values())[4:])
                interval(rule+" gain H-S",choices["H"].witness,choices["S"].witness,risk)
    attribution = []
    for pair,g in x[(x.cohort=="direct")&(x.group=="first")].groupby("pair"):
        g = g.reset_index(drop=True)
        base = g.iloc[0]
        assert base.arm=="original"
        win = (g.truth>=0)&(g.gain>1e-8)&(g.gain>=.5*max(base.gain,0))
        ray = g.arm.isin(["original","R"])
        assert win.any()==(win&(ray|(g.arm=="Vhalf"))).any()
        r = dict(side=base.side, pair=pair, seed=base.seed, graph=base.graph,
                 ray=int((win&ray).any()),other_only=int(win.any() and not (win&ray).any()),
                 none=int(not win.any()), perfect_max=int(win[g.truth.idxmax()]))
        for k in METHODS:
            flag = g[k]>=0
            idx = g.index[ray&flag]
            assert len(idx)
            i = idx[0]
            r[k+"_ray_win"] = int(win[i])
            r[k+"_ray_badstep"] = int((win&ray).any() and g.truth[i]<0)
            r[k+"_ray_lowgain"] = int((win&ray).any() and g.truth[i]>=0 and not win[i])
            r[k+"_kept"] = int((win&flag).any())
            r[k+"_kept_other"] = int((win&flag&(g.arm=="Vhalf")).any() and r["other_only"])
            r[k+"_flagged_all"] = int(win.any() and not (win&flag).any())
            r[k+"_max_cost_up"] = int(g.gain[g[k].idxmax()]<0)
        attribution.append(r)
    for name,table in [("SUPPORT",attribution),("RANK",summary),("CHOICE",policy),("INTERVAL",intervals),
                       ("CUTS",pd.concat(cuts)),("DETAIL",pd.concat(details))]:
        pd.DataFrame(table).to_csv(OUT/f"{SPEC}_{name}.csv",index=False)
    (OUT/f"{SPEC}_COST.json").write_text(json.dumps(costs,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
