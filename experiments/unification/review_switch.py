"""Match U5 alarms to U4 intervention outcomes. Attribute only matched pre-action states."""
from review_drive import BASE, HERE, sha, read
import pandas as pd
import numpy as np
from review_readback import extract, family

ROOT=BASE/"archive/genfp_switch_20261216"
REPORT=ROOT/"report"


def verified():
    seal=read(ROOT/"out/complete.json")
    assert len(seal["logs"])==232 and seal["lock"][-2]==sha(HERE/"common_switch.py")
    assert seal["lock"][-1]==sha(BASE/"experiments/protocols/GENFP_U5_SUBSTITUTION_2026-12-16.md")
    errors=[]
    steps=[]
    paths=[]
    for job,h in seal["logs"].items():
        path=ROOT/f"out/{job}.json"
        assert sha(path)==h
        record=read(path)
        prior=[*seal["lock"][:3],sha(ROOT/"meter_before.py"),seal["lock"][-1]]
        scopes=[seal["lock"],prior] if job.startswith(("elec","micro")) else [seal["lock"]]
        assert record["lock"] in scopes and record["raw"]==sha(path.with_suffix(".npz"))
        with np.load(path.with_suffix(".npz")) as a:
            for section in record["sets"]:
                group=section["group"]
                seed=section["seed"]
                keys=section["keys"]
                assert section["original"]["response"]==section["intervened"]["response"]
                errors.append((section["peak"],section["flips"]))
                for arm in ("base","test"):
                    root=f"{group}/{seed}/{arm}/"
                    d={k[len(root):]:a[k] for k in a if k.startswith(root)}
                    margin=d["marg"]
                    ok=margin>=0
                    alarm=ok[:-1]&(d["py"]<0)&(d["pb"]>=0)
                    np.testing.assert_array_equal(d["warn"],alarm)
                    if arm=="base":
                        note=pd.DataFrame({k:v.ravel() for k,v in d.items() if v.shape==alarm.shape})
                        note["mask"]=ok[1:].ravel()
                        note["i"]=np.tile(np.arange(len(keys)),15)
                        note["t"]=np.repeat(np.arange(1,16),len(keys))
                        note["seed"]=seed
                        note["graph"]=np.tile(keys,15)
                        note["group"]=group
                        steps.append(note)
                    for i,key in enumerate(keys):
                        st=ok[:,i]
                        power=d["power"][:,i]
                        joint=(power < power[0]-1e-6) if group.startswith("heat") else (power < power[0]*(1-1e-8))
                        reg=int((st[:-1]&~st[1:]).sum())
                        paths.append(dict(arm=arm,seed=seed,graph=key,group=group,i=i,family=family(group),
                            start=st[0],init=power[0],power=power[-1],holds=int(st.any() and not reg),exits=reg,
                            joint=int(joint[-1] and st[-1]),last=int(st[-1]),alerts=int(alarm[:,i].sum()),
                            ever=int(st.any()),peak=float(d["gap"][1:,i].max()),area=float(d["gap"][1:,i].sum()),
                            scaled=float((-margin[1:,i]).clip(min=0).sum()),cum=float(d["move"][:,i].sum())))
    print("Maximum trajectory error, service mismatches",max(x[0] for x in errors),sum(x[1] for x in errors))
    return pd.concat(steps),pd.DataFrame(paths)


def classify(steps):
    k=["graph","group","seed","i","t"]
    m=extract().merge(steps,on=k,validate="one_to_one")
    assert len(m)==len(steps)==38610
    assert ((m.actual>=0)==m["mask"]).all()
    np.testing.assert_allclose(m.pred_actual,m.py,atol=1.e-6,rtol=1e-6)
    np.testing.assert_allclose(m.pred_orig,m.pa,atol=1.e-6,rtol=1e-6)
    m["avoidable"]=(m.now>=0)&(m.actual<0)&(m.equal>=0)
    m["caught"]=m.avoidable&m.warn
    m["false_hit"]=m.warn&(m.actual>=0)
    m["induced"]=m.warn&(m.actual>=0)&(m.equal<0)
    m["prior_changed"]=m.avoidable&(m.ia!=m.iy)&(m.ga>1e-9)&(m.gy>1e-9)
    m["target_changed"]=m.avoidable&(m.ib!=m.iy)&(m.gb>1e-9)&(m.gy>1e-9)
    m["actual_change"]=m.avoidable&(m.id_equal!=m.id_actual)
    m["correct_identity"]=m.avoidable&(m.iy==m.id_actual)
    m[m.avoidable|m.warn].to_csv(REPORT/"cases.csv",index=False)
    cols=["avoidable","caught","warn","false_hit","induced","prior_changed","target_changed","actual_change","correct_identity"]
    out=m.groupby("family")[cols].sum()
    out.to_csv(REPORT/"alarms.csv")
    print(out.to_string())


def compare(paths):
    paths.to_csv(REPORT/"paths.csv",index=False)
    keys=["group","graph","seed","i","family"]
    pair=paths[paths.arm=="base"].merge(paths[paths.arm=="test"],on=keys,validate="one_to_one")
    assert len(pair)==2574
    np.testing.assert_array_equal(pair.alerts_x>0,pair.alerts_y>0)
    np.testing.assert_allclose(pair.init_x,pair.init_y)
    rows=[]
    for name,g in pair.groupby("family"):
        valid=(g.last_x>0)&(g.last_y>0)
        h=g[valid]
        change=(h.power_y-h.power_x).mean() if name=="heat" else 100*np.expm1(np.log(h.power_y/h.power_x).mean())
        row=dict(family=name,n=len(g),impacted=(g.alerts_y>0).sum(),graphs=g[g.alerts_y>0].graph.nunique(),
                 common=len(h),cost=change,added=(g.holds_y>g.holds_x).sum(),lost=(g.holds_y<g.holds_x).sum())
        for field in ("alerts","joint","last","holds","exits","area","scaled"):
            for suffix in ("x","y"):
                key=field+"_"+suffix
                row[key]=g[key].sum()
        rows.append(row)
    result=pd.DataFrame(rows)
    result.to_csv(REPORT/"summary.csv",index=False)
    print(result.round(4).to_string(index=False))
    pair[pair.alerts_y>0].to_csv(REPORT/"affected.csv",index=False)
    for arm,d in paths[paths.family.isin(["micro_D","micro_N"])].groupby("arm"):
        q=d.pivot(index=["graph","seed"],columns="family",values="joint").min(axis=1)
        print(arm,q.sum(),q.groupby(level="graph").min().sum())


if __name__=="__main__":
    REPORT.mkdir(exist_ok=True)
    s,p=verified()
    classify(s)
    compare(p)
