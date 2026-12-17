"""U9 review: absolute delivery first. Recompute all counts from the archived tables."""
from review_drive import BASE, HERE, boot, read, sha
import pandas as pd
import numpy as np

ROOT=BASE/"archive/genfp_delivery_20261216"
U8=BASE/"archive/genfp_function_20261216"
REPORT=ROOT/"report"


def origins():
    assert sha(U8/"track.csv")=="2d83be0df4855a10143a2a18caf3f9e4de101243a026b158657b2835d85fa7c7"
    t=pd.read_csv(U8/"track.csv")
    keys=["graph","n","seed","guard","arm","w"]
    q=t.pivot(index=keys,columns="t",values=["p","u","gap","tv"])
    assert len(q)==1536
    rows=[]
    curve=[]
    for (arm,w),v in q.groupby(level=["arm","w"]):
        a=v["p" if w else "u"]
        z=100*(a.div(a[0],axis=0)-1) if w else a.sub(a[0],axis=0)
        ok=v["gap"]<=1.e-6
        best=z.where(ok).idxmin(axis=1)
        for step in (1,2,3,5,10,15):
            incumbent=z.where(ok).loc[:,:step].min(1)
            fallback=z.where(ok).loc[:,:15].min(1)
            diff=(z[step]-incumbent).where(ok[step])
            curve.append(dict(arm=arm,power=w,t=step,n=len(a),valid=ok[step].sum(),
                         current=z.loc[ok[step],step].mean(),history=incumbent.mean(),
                         excess=diff.mean(),lost_gain=(fallback-incumbent).mean(),
                         max_excess=diff.max(),at_earlier=(diff>1.e-7).sum()))
            valid=ok[step]&ok[15]
            rows.append(dict(arm=arm,power=w,t=step,n=len(a),served=int(ok[step].sum()),
                       held=ok.loc[:,:step].all(1).sum(),raw=z[step].mean(),
                       joint_cost=z.loc[ok.all(axis=1),step].mean(),
                       ready=int(valid.sum()),later_better=(valid&(z[15]<z[step]-1.e-7)).sum(),
                       later_worse=(valid&(z[15]>z[step]+1.e-7)).sum(),
                       best_by=(best<=step).sum(),best_here=(best==step).sum(),tv=v["tv"][step].mean()))
    summary=pd.DataFrame(rows)
    pd.DataFrame(curve).to_csv(REPORT/"archive_value.csv",index=False)
    late=q.xs(("early",1),level=("arm","w"))
    cases=[]
    for index,g in late.iterrows():
        ok=g["gap"]<=1.e-6
        if ok.all():
            continue
        cut=g["p"].where(ok).idxmin()
        cases.append(dict(graph=index[0],seed=index[2],best_step=cut,p0=g["p"][0],
                          p_best=g["p"][cut],p15=g["p"][15],gap15=g["gap"][15],
                          best_gain=100*(1-g["p"][cut]/g["p"][0]),first_exit=ok[~ok].index.min()))
    pd.DataFrame(cases).to_csv(REPORT/"service_cases.csv",index=False)
    summary.to_csv(REPORT/"budget.csv",index=False)
    print(summary[summary.arm=="early"].round(4).to_string(index=False))
    raw=t[t.arm=="early"]
    k=keys[:-1]+["t"]
    q=raw[raw.w==1].merge(raw[raw.w==0],on=k,validate="one_to_one")
    panel=q.pivot(index=k[:-1],columns="t",values=["p_x","p_y","u_x","u_y","gap_x","gap_y"])
    valid=(panel.gap_x<=1.e-6)&(panel.gap_y<=1.e-6)
    special=valid&(panel.p_y.sub(panel.p_x).div(panel.p_x[0],axis=0)>1.e-8)&((panel.u_x-panel.u_y)>1.e-7)
    hist=[]
    for a,b in ((1,2),(2,3),(1,3),(1,5),(1,10),(1,15),(3,15),(5,15),(10,15)):
        lost=special[a]&~special[b]
        both=(panel.p_x[b]<panel.p_x[a]-1e-8*panel.p_x[0])&(panel.u_y[b]<panel.u_y[a]-1e-7)
        same_p=(panel.p_x[b]<panel.p_y[b])&(panel.u_x[b]<panel.u_y[b])
        same_u=(panel.p_x[b]>panel.p_y[b])&(panel.u_x[b]>panel.u_y[b])
        hist.append(dict(before=a,after=b,old=special[a].sum(),new=special[b].sum(),lost=lost.sum(),
                  gained=(~special[a]&special[b]).sum(),unserved=(lost&~valid[b]).sum(),
                  both_improve=(lost&valid[b]&both).sum(),other=(lost&valid[b]&~both).sum(),
                  p_dominates=(lost&valid[b]&same_p).sum(),u_dominates=(lost&valid[b]&same_u).sum(),
                  all_improve=(both&valid[b]&valid[a]).sum()))
    flow=pd.DataFrame(hist)
    flow.to_csv(REPORT/"switches.csv",index=False)
    print(flow.to_string(index=False))


def packets(group):
    dr=ROOT/group
    seal=read(dr/"seal.json")
    name="delivery_pair.py" if group=="paired" else "delivery_transfer.py"
    assert seal["lock"]==[sha(ROOT/"gate.json"),sha(HERE/name)]
    assert sha(HERE/name)==sha(ROOT/name)
    assert len(seal["files"])==(32 if group=="paired" else 200)
    totals=[]
    dfs=[]
    for key,h in seal["files"].items():
        path=dr/key
        assert sha(path.with_suffix(".json"))==h
        meta=read(path.with_suffix(".json"))
        assert meta["lock"]==seal["lock"] and meta["raw"]==sha(path.with_suffix(".npz"))
        assert meta["table"]==sha(path.with_suffix(".csv"))
        d=pd.read_csv(path.with_suffix(".csv"))
        assert len(d)==meta["rows"]
        with np.load(path.with_suffix(".npz")) as pack:
            if group=="paired":
                base=pack["base/x"]
                assert np.max(abs(base.sum(2)-1))<1.e-10
                for (cut,arm),rows in d.groupby(["cut","mode"]):
                    tag=f"{cut}/{arm}/"
                    traj=pack[tag+"x"]
                    old=base[cut-1:]
                    np.testing.assert_array_equal(traj[0],old[0])
                    assert np.max(abs(traj.sum(2)-1))<1.e-10
                    np.testing.assert_allclose(abs(traj[1]-traj[0]).sum(1)/2,rows.tv_alt,atol=1e-11)
                    np.testing.assert_allclose(abs(old[1]-old[0]).sum(1)/2,rows.tv_ref,atol=1e-11)
                    np.testing.assert_allclose(np.minimum(rows.tv_ref,rows.tv_alt),rows.amount,atol=1e-11)
                    for k in ("power","source","gap"):
                        np.testing.assert_allclose(pack[tag+k][-1],rows[k+"_alt15"],atol=1.e-10)
                        np.testing.assert_allclose(pack["base/"+k][-1],rows[k+"_base15"],atol=1.e-10)
                    if cut==2 and arm=="hidden":
                        np.testing.assert_array_equal(traj,old)
                extra=meta["extra"]
                totals.append(dict(key=key,err=extra["error"],setup=extra["setup"],seconds=extra["seconds"],**extra["bill"]))
            else:
                for seed,rows in d.groupby("seed"):
                    np.testing.assert_allclose(pack[f"{seed}/j"][-1],rows.alt_cost)
                    np.testing.assert_array_equal(pack[f"{seed}/m"][-1]>=0,rows.alt_ok)
                    x=pack[f"{seed}/x"]
                    assert np.max(abs(x.sum(2)-1))<1.e-10
                    e=meta["extra"][str(seed)]
                    totals.append(dict(key=key,seed=seed,seconds=e["seconds"],forward=e["response"][0],
                              transpose=e["response"][1],ref=e["response"][2],**e["physical"]))
        dfs.append(d)
    pd.DataFrame(totals).to_csv(REPORT/f"{group}_ledger.csv",index=False)
    return pd.concat(dfs,ignore_index=True)


def relative(g,a,b,valid,heat):
    # Effects are intervention minus unchanged. Negative is a cost reduction.
    delta=boot(g,a-b,valid) if heat else 100*np.expm1(boot(g,np.log(a/b),valid))
    return dict(n_valid=valid.sum(),cost=delta[0],lo=delta[1],hi=delta[2],cheaper=(valid&(a<b-1.e-8)).sum())


def effects(d):
    assert len(d)==8192 and d.notna().all().all()
    d.to_csv(REPORT/"interventions.csv",index=False)
    rows=[]
    for (arm,k,task),v in d.groupby(["mode","cut","task"]):
        g=v.copy()
        g["group"]=g.n
        for stage,a,b in (("equal","alt","ref"),("raw","alt1","base1"),("final","alt15","base15")):
            alt=g["gap_"+a]<=1.e-6
            old=g["gap_"+b]<=1.e-6
            rec=relative(g,g[task+"_"+a],g[task+"_"+b],alt&old,task=="source")
            rec.update(arm=arm,cut=k,task=task,stage=stage,n=len(g),movement=g.raw.mean(),
                       placement=g.reroute.mean(),final=g.future.mean(),mean_before=g.tv_ref.mean(),
                       mean_after=g.tv_alt.mean(),rescued=(alt&~old).sum(),harm=(old&~alt).sum(),
                       kept=g.held_alt.sum(),area=g.area_alt.sum(),peak=g.peak_alt.max())
            rows.append(rec)
    total=pd.DataFrame(rows)
    total.to_csv(REPORT/"effects.csv",index=False)
    print(total[(total.stage=="final")][["arm","cut","task","movement","placement","cost","lo","hi","rescued","harm","kept","area"]].round(4).to_string(index=False))
    d[(d.peak_base>1.e-6)|(d.peak_alt>1.e-6)].to_csv(REPORT/"protected.csv",index=False)


def external(d):
    assert len(d)==768
    d.to_csv(REPORT/"external_paths.csv",index=False)
    d["task"]=d.domain
    m=d.domain=="water"
    d.loc[m,"task"]=d.label[m]
    out=[]
    for k,v in d.groupby("task"):
        g=v.copy()
        g["group"]=g.n
        valid=g.alt_ok.eq(1)&g.base_ok.eq(1)
        rec=relative(g,g.alt_cost,g.base_cost,valid,k=="heat")
        rec.update(domain=k,n=len(v),base=g.base_win.sum(),alt=g.alt_win.sum(),old_held=g.base_held.sum(),
                   new_held=g.alt_held.sum(),rescued=(g.alt_ok>g.base_ok).sum(),harm=(g.alt_ok<g.base_ok).sum())
        out.append(rec)
    result=pd.DataFrame(out)
    result.to_csv(REPORT/"external.csv",index=False)
    print(result.round(4).to_string(index=False))


def visible():
    file=ROOT/"visible.csv"
    assert sha(file)=="86d014fc66f5674a54087af6ea0e5187f7273b77bd271e47aeb7dcbe8d2a9938"
    d=pd.read_csv(file)
    assert len(d)==3840
    active=d[d.current>=-1.e-6]
    events=active[active.actual< -1.e-6]
    assert len(events)==2 and len(active)==3818
    assert int((active.prior< -1.e-6).sum())==3 and int((active.readback< -1.e-6).sum())==1
    e=pd.read_csv(REPORT/"interventions.csv")
    e=e[(e["mode"]=="opposite")&e.cut.eq(3)&e.held_base.eq(0)&e.held_alt.eq(1)]
    cases=pd.read_csv(REPORT/"service_cases.csv").merge(events,on=["graph","seed"],validate="one_to_one")
    cases=cases.merge(e[["graph","seed","power_alt15","peak_alt"]],on=["graph","seed"],validate="one_to_one")
    assert len(cases)==2 and cases.first_exit.eq(cases.step).all()
    cases["witness_gain"]=100*(1-cases.power_alt15/cases.p0)
    cases.to_csv(REPORT/"crossings.csv",index=False)


if __name__=="__main__":
    REPORT.mkdir(exist_ok=True)
    origins()
    gate=read(ROOT/"gate.json")
    assert gate["pin"]["spec"]==sha(BASE/"experiments/protocols/GENFP_U9_DELIVERY_2026-12-16.md")
    assert gate["pin"]["core"]==sha(HERE/"delivery_core.py")==sha(ROOT/"delivery_core.py")
    assert gate["code"]==sha(HERE/"delivery_gate.py")==sha(ROOT/"delivery_gate.py")
    effects(packets("paired"))
    external(packets("transfer"))
    visible()
