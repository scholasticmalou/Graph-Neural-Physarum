"""U11: paired topology-level analysis; do not pool domains or heterogeneous endpoints."""
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from collect_budget import OUT,U11,read,digest

KEY = ["case","seed"]
DTYPE = {k:str for k in ("graph","cluster","label","block")}
RAW = {"heat","source","mix25","mix50","mix75"}


def delta(family, x):
    return x if family in RAW else np.expm1(x)*100


@lru_cache(None)
def resamples(layout):
    rng = np.random.default_rng(161216)
    out = np.zeros((5000,len(layout)),dtype=np.int16)
    for group in sorted(set(layout)):
        ids = np.flatnonzero(np.array(layout)==group)
        out[:,ids] = rng.multinomial(len(ids),np.full(len(ids),1./len(ids)),len(out))
    return out


def interval(d, values, use=None):
    clusters = d[["graph","cluster"]].drop_duplicates().sort_values("graph")
    assert clusters.graph.is_unique
    codes = pd.Index(clusters.graph).get_indexer(d.graph)
    w = np.ones(len(d)) if use is None else np.asarray(use,dtype=float)
    if w.sum()==0:
        return np.full(3,np.nan)
    x = np.where(w>0,np.asarray(values,dtype=float),0.)
    assert np.isfinite(x).all()
    n = np.bincount(codes,weights=w)
    num = np.bincount(codes,weights=x)
    sim = resamples(tuple(clusters.cluster))
    counts = sim @ n
    ratio = (sim @ num)[counts>0]/counts[counts>0]
    return np.r_[num.sum()/n.sum(), np.quantile(ratio,[.025,.975])]


def compare(g, family, a, b, x, y):
    common = a & b
    cost = delta(family, interval(g,x-y,common))
    success = interval(g,100.*(a.astype(float)-b.astype(float)))
    return dict(n=len(g), graphs=g.graph.nunique(), a=int(a.sum()), b=int(b.sum()),
                new=int((a&~b).sum()), lost=int((b&~a).sum()),
                diff=success[0], low=success[1], high=success[2], common=int(common.sum()),
                cheaper=int(((x<y-1.e-10)&common).sum()), cost=cost[0], lo=cost[1], hi=cost[2])


def tabulate(d):
    g = d.copy()
    for k in ("last","best"):
        g[k+"_pass"] = g[k+"_win"].where(g.family!="event",g[k+"_ok"])
        g[k+"_improve"] = (g.j0-g[k]).where(g[k+"_ok"])
    g["early"] = (g.best_at<g.t)&g.best_pass
    g["missing"] = g.best_pass & ~g.last_pass
    g["lost_service"] = g.best_ok & ~g.last_ok
    g["restored"] = ~g.i0 & g.best_ok
    g["t_best"] = g.best_at.where(g.best_pass)
    g["t_first"] = g["first"].where(g.best_ok)
    g["t_first_recovered"] = g["first"].where(g.restored)
    for strata, fn in (([],"curve"),(["seed"],"seeds"),(["label","n"],"strata")):
        frame = g if not strata else g[g.t>=15]
        out = frame.groupby(["family","arm","t"]+strata,dropna=False).agg(
            ncases=("graph","size"),graphs=("graph","nunique"),ok0=("i0","sum"),
            last=("last_pass","sum"), best=("best_pass","sum"), held=("held","sum"),
            served=("last_ok","sum"), found=("best_ok","sum"),restored=("restored","sum"),
            loss=("lost_service","sum"), missing=("missing","sum"), early=("early","sum"),
            median_best=("t_best","median"),median_first=("t_first","median"),
            median_restored=("t_first_recovered","median"), rejected=("rejected","sum"),
            mean_last_gain=("last_improve","mean"),mean_best_gain=("best_improve","mean"))
        out.to_csv(OUT/(fn+".csv"))
    joins = []
    for first,second in [("power","source"),("D","N")]:
        ids = ["seed","arm","pair","t","graph","cluster"]
        m = g[g.family==first].merge(g[g.family==second],on=ids,suffixes=("_a","_b"),validate="1:1")
        assert len(m)==(g.family==first).sum()==(g.family==second).sum()
        joint = m[ids].copy()
        joint["family"] = first+"+"+second
        for col in ("last_pass","best_pass","last_ok","best_ok","held"):
            joint[col] = m[col+"_a"] & m[col+"_b"]
        joins.append(joint)
    pairs = pd.concat(joins)
    pairs.groupby(["family","arm","t"]).agg(n=("graph","size"),graphs=("graph","nunique"),
             last=("last_pass","sum"),best=("best_pass","sum"),held=("held","sum"),
             served=("last_ok","sum"),found=("best_ok","sum")).to_csv(OUT/"joint.csv")
    return g


def contrasts(g):
    rows, pieces = [], []
    current = g[(g.arm=="shared") & (g.t==15)]
    for (arm, t),h in g[(g.arm!="shared") & (g.t>=15)].groupby(["arm","t"]):
        m = current.merge(h,on=KEY+["family","graph","cluster"],suffixes=("_a","_b"),validate="1:1")
        assert len(m) == len(h)
        for family,d in m.groupby("family"):
            tags = dict(family=family,ref=arm,paid=t+1)
            for k in ("last","best"):
                a,b = d[k+"_pass_a"], d[k+"_pass_b"]
                service = d[k+"_ok_a"] & d[k+"_ok_b"]
                x,y = d[k+"_a"],d[k+"_b"]
                stats = compare(d,family,a,b,x,y)
                # Primary cost comparison includes all jointly feasible outputs, even unchanged x0.
                price = delta(family,interval(d,x-y,service))
                rows.append(dict(**tags,rule=k,**stats,both=int(service.sum()),
                      lower=int((service&(x<y-1.e-10)).sum()),price=price[0],p025=price[1],p975=price[2],
                      first_a=int(d.i0_a.sum()),recover_a=int((~d.i0_a&d[k+"_ok_a"]).sum()),
                      recover_b=int((~d.i0_b&d[k+"_ok_b"]).sum())))
            keep = d.last_ok_a & d.last_ok_b & d.best_ok_a & d.best_ok_b
            q = d[keep]
            if q.empty:
                continue
            last = q.last_a-q.last_b
            a = q.last_a-q.best_a
            b = q.last_b-q.best_b
            best = q.best_a-q.best_b
            np.testing.assert_allclose(last-a+b, best, atol=1.e-12)
            pieces.append(dict(**tags,both=len(q),last=last.mean(),a_saves=a.mean(),b_saves=b.mean(),
                        best=best.mean(),last_effect=delta(family,last.mean()),best_effect=delta(family,best.mean())))
    pd.DataFrame(rows).to_csv(OUT/"effects.csv",index=False)
    pd.DataFrame(pieces).to_csv(OUT/"retention.csv",index=False)

def movement(g):
    audit = read(U11/"distance.json")
    assert digest(U11/"distance.csv")==audit["data"] and digest(U11/"raw/complete.json")==audit["raw"]
    assert digest(Path(__file__).with_name("budget_travel.py"))==digest(U11/"budget_travel.py")==audit["script"]
    assert digest(U11/"GENFP_U11_TRAVEL_2026-12-16.md")==audit["protocol"]
    u = pd.read_csv(OUT/"directions.csv",dtype=DTYPE)
    v = pd.read_csv(U11/"distance.csv")
    joint = u.merge(v,on=KEY,validate="1:1",suffixes=("_first","_travel"))
    assert len(joint)==len(u)==len(v)==audit["equilibria"]
    assert np.allclose(joint.mass,np.minimum(joint.a_tv,joint.b_tv))
    assert np.allclose(joint.cap,np.minimum(joint.a_length,joint.b_length))
    both = g[(g.t==15)&g.arm.isin(["shared","MD"])]
    for a,arm in zip(("a","b"),("shared","MD")):
        h = both[both.arm==arm].set_index(KEY).loc[pd.MultiIndex.from_frame(joint[KEY])]
        np.testing.assert_allclose(joint.j0,h.j0,atol=1.e-9)
        assert np.array_equal(joint.graph,h.graph)
        for mark in ("_j","_best"):
            # U8 stores the dimensionless increment, not the absolute objective.
            for family, loc in joint.groupby("family").groups.items():
                col = a+mark
                raw = joint.loc[loc,col]
                if family=="power":
                    joint.loc[loc,col] = raw+joint.loc[loc,"j0"]
                elif family=="source":
                    joint.loc[loc,col] = 10*raw+joint.loc[loc,"j0"]
                elif family not in RAW:
                    joint.loc[loc,col] = np.log(raw)
        full = joint[a+"_at"].eq(15).to_numpy()
        np.testing.assert_allclose(joint[a+"_j"][full],h["last"][full],atol=1.e-8)
        np.testing.assert_allclose(joint[a+"_best"][full],h.best[full],atol=1.e-8,equal_nan=True)
        joint[a+"_full"] = h.best.to_numpy()
    rows = []
    for family,d in joint.groupby("family"):
        tags = dict(family=family,tv1a=d.a_tv.mean(),tv1b=d.b_tv.mean(),tv1=d.mass.mean(),
                    move_a=d.a_length.mean(),move_b=d.b_length.mean(),move=d.cap.mean(),
                    stop_a=d.a_at.mean(),stop_b=d.b_at.mean())
        for stage in ("first","travel","best"):
            x,y = (d[k+{"first":"","travel":"_j","best":"_best"}[stage]] for k in "ab")
            ok = [s.notna() for s in (x,y)] if stage=="best" else [d[k+"_ok_"+stage] for k in "ab"]
            rows.append(dict(**tags, stage=stage, **compare(d,family,*ok,x,y)))
        # Hold sample support fixed. An interpolated endpoint need not be visited by the full run.
        use = d[["a_best","b_best","a_full","b_full"]].notna().all(axis=1)
        for stage, x, y in (("fixed_travel",d.a_best,d.b_best), ("fixed_full",d.a_full,d.b_full)):
            rows.append(dict(**tags,stage=stage,**compare(d,family,use,use,x,y)))
    pd.DataFrame(rows).to_csv(OUT/"movement.csv",index=False)


def audit(g):
    h = g[g.t==15]
    assert not (g.last_pass & ~g.best_pass).any()
    assert len(h[h.arm=="shared"])==3342
    for group, expected in dict(D=(224,224,223),N=(223,224,211),event=(409,414,408),
        M=(209,396,192),heat=(282,282,282),power=(256,256,256),source=(256,256,256),
        elec=(256,256,256),water_eq=(60,60,60),water_mix=(62,62,62)).items():
        d = h[(h.arm=="shared")&(h.family==group)]
        assert (d.last_pass.sum(),d.best_pass.sum(),d.held.sum())==expected
    check = h[(h.family=="M")].groupby("arm").agg(last=("last_pass","sum"),best=("best_pass","sum"))
    for a,k in dict(parent=(374,391),separate=(47,340),signed=(161,385)).items():
        assert tuple(check.loc[a])==k
    for label,q in g[g.arm.isin(["MD","BT","Unit"])].groupby("arm"):
        assert (q.groupby(["case","t"]).nunique()[["last","last_ok","best_ok","best_at","lost"]]<=1).all().all()
    b = pd.read_csv(OUT/"ledger.csv")
    z = b.iloc[:,5:].mul(b.number,axis=0).groupby(b.arm).sum()
    assert tuple(z.loc["shared"])==(53472,200520,100260,29440,6720,0)
    assert z.loc["MD","solves"]==z.loc["BT","solves"]==30096
    assert z.loc["Unit","solves"]==10352
    q = pd.read_csv(OUT/"joint.csv")
    for group,expected in {"D+N":(223,224), "power+source":(256,256)}.items():
        row = q[(q.arm=="shared")&(q.family==group)&(q.t==15)]
        assert tuple(row[["last","best"]].iloc[0])==expected
    z.to_csv(OUT/"costs.csv")
    intro = h[h.arm=="shared"].groupby("family")["case"].count()
    assert intro.sum()==2*(b[b.arm=="MD"].number.sum())
    print("PASS",len(g),"rows;",intro.sum(),"paired; distinct physical settings",intro.sum()//2)


if __name__=="__main__":
    df = pd.read_csv(OUT/"paths.csv.gz",dtype=DTYPE)
    frame = tabulate(df)
    contrasts(frame)
    movement(frame)
    audit(frame)
