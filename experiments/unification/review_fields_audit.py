"""Archived best feasible structures and the two U10 mechanistic audits."""
from review_fields import *
from review_drive import boot
import json

U2=BASE/"archive/genfp_execution_20261216"


def feasible_history():
    rows=[]
    for meta in (ROOT/"micro").glob("local?_M_*.json"):
        old=U2/"eval"/meta.name
        assert sha(old.with_suffix(".npz"))==read(old)["raw"]
        assert sha(meta.with_suffix(".npz"))==read(meta)["data"]
        with np.load(meta.with_suffix(".npz")) as now,np.load(old.with_suffix(".npz")) as prior:
            ref=pd.read_csv(old.with_suffix(".csv"))
            for block,g in ref.groupby("group"):
                for arm in ("U2",*ARMS):
                    if arm=="U2":
                        p=prior[block+"/power"]
                        ok=prior[block+"/ok"]
                    else:
                        p=now[block+"/"+arm+"/p"]
                        ok=now[block+"/"+arm+"/m"]>=0
                    assert ok[0].all() and len(g)==p.shape[1]
                    best=np.where(ok,p,np.inf).argmin(0)
                    j=p[best,np.arange(len(g))]
                    assert (j<=p[0]).all()
                    for i,z in enumerate(g.itertuples()):
                        assert i==z.i
                        rec=dict(arm=arm,group=block,seed=z.seed,graph=z.graph,i=i,init=p[0,i],
                              best=best[i],j=j[i],delta=100*(j[i]/p[0,i]-1),win=int(j[i]<p[0,i]*(1-1.e-8)),
                              ok=1,stratum=block[2:-3])
                        for t in (1,2,3,5,10,15):
                            rec["served"+str(t)]=int(ok[t,i])
                            rec["won"+str(t)]=int(ok[t,i] and p[t,i]<p[0,i]*(1-1.e-8))
                        rows.append(rec)
    d=pd.DataFrame(rows)
    assert len(d)==1600
    d.to_csv(OUT/"incumbent_paths.csv",index=False)
    m=d.groupby("arm").agg(first=("won1","sum"),second=("won2","sum"),third=("won3","sum"),
                five=("won5","sum"),ten=("won10","sum"),last=("won15","sum"),incumbent=("win","sum"),
                at=("best","median"),avg_change=("delta","mean"))
    m.to_csv(OUT/"incumbent.csv")
    print(m.round(2).to_string())
    r=pd.DataFrame(comparisons(d,["group","graph","i","seed"],"power","M",[(a,"U2") for a in ARMS]))
    r.to_csv(OUT/"incumbent_effects.csv",index=False)
    print(r.round(3).to_string(index=False))


def restoration():
    z=read(ROOT/"restore.json")
    assert z["code"]==sha(HERE/"fields_restore.py") and z["data"]==sha(ROOT/"restored.csv")
    d=pd.read_csv(ROOT/"restored.csv")
    results=[]
    for arm,g in d.groupby("arm"):
        assert len(g)==400
        g=g.copy()
        g["group"]=g.group.str[2:-3]
        for phase in ("raw","first","equal","end"):
            row=dict(arm=arm,phase=phase)
            for side in ("alt","base"):
                m=g[side+"_"+phase+"_def"]<=1.e-6
                row[side+"_served"]=m.sum()
                row[side+"_win"]=(m&(g[side+"_"+phase+"_power"]<g.start*(1.-1.e-8))).sum()
            both=(g["alt_"+phase+"_def"]<=1e-6)&(g["base_"+phase+"_def"]<=1.e-6)
            eff=100*np.expm1(boot(g,np.log(g["alt_"+phase+"_power"]/g["base_"+phase+"_power"]),both))
            row.update(common=both.sum(),power=eff[0],lo=eff[1],hi=eff[2])
            results.append(row)
    s=pd.DataFrame(results)
    print(s.round(2).to_string(index=False))
    s.to_csv(OUT/"restored.csv",index=False)


def audit():
    d=pd.read_csv(ROOT/"direction.csv")
    assert len(d)==3072
    rows=[]
    for (arm,ref,task,t),g in d.groupby(["arm","ref","task","step"]):
        g=g.copy()
        g["group"]=g.n
        both=g.a_ok.eq(1)&g.b_ok.eq(1)
        v=(100*np.expm1(boot(g,np.log(g.a_cost/g.b_cost),both)) if task=="power"
           else boot(g,g.a_cost-g.b_cost,both))
        rows.append(dict(arm=arm,ref=ref,task=task,t=t,n=both.sum(),value=v[0],lo=v[1],hi=v[2],
                         a_step=g.a_at.mean(),b_step=g.b_at.mean(),won=(both&(g.a_cost<g.b_cost)).sum()))
    table=pd.DataFrame(rows)
    table.to_csv(OUT/"travel.csv",index=False)
    print(table.round(3).to_string(index=False))
    d=pd.read_csv(ROOT/"stages.csv")
    m=d.groupby(["relation","arm"])[["old","new","sum","action","cancelled","recovered",
                                      "downstream_gain","downstream_loss"]].mean()
    t=pd.read_csv(OUT/"ranking.csv")
    np.testing.assert_allclose(t[t.level=="y"].set_index(["relation","arm"]).sort_index().dual,m.action,atol=1.e-10)
    print(m.round(4).to_string())
    m.to_csv(OUT/"stages.csv")


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    feasible_history()
    restoration()
    audit()
