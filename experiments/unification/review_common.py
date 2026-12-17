"""Recompute U3 service, efficiency, stability and expense from the signed packets."""
import numpy as np
import pandas as pd
from review_drive import read, sha, BASE, HERE, boot

ROOT=BASE/"archive/genfp_common_20261216"
REPORT=ROOT/"report"


def unpack():
    sealed=read(ROOT/"output/sealed.json")
    assert len(sealed["files"])==208
    assert sealed["proof"]==[sha(ROOT/"checks.json"),sha(HERE/"common_eval.py")]
    assert sha(HERE/"common_eval.py")==sha(ROOT/"common_eval.py")
    for k,h in read(ROOT/"checks.json")["proof"].items():
        assert sha(ROOT/k)==h
        if k.endswith(".py"):
            assert h==sha((BASE if k.startswith("src/") else HERE)/k)
    gate=read(ROOT/"micro_gate.json")
    assert len(gate)==16 and max(r["errors"]["y"] for r in gate.values())<1.e-10
    rows,cost=[],[]
    for file,h in sealed["files"].items():
        path=ROOT/"output"/file
        assert sha(path.with_suffix(".json"))==h
        rec=read(path.with_suffix(".json"))
        assert sha(path.with_suffix(".npz"))==rec["data"] and rec["lock"]==sealed["proof"]
        domain,label,n=rec["domain"],rec["label"],rec["n"]
        variant=dict(elec=label.split("_")[0],heat=label.split("_")[-1],water=label)[domain]
        family=domain+"_"+variant
        with np.load(path.with_suffix(".npz")) as packet:
            x0=None
            for k,ledger in rec["ledger"].items():
                x,j,m=[packet[k+"/"+z] for z in ("x","j","margin")]
                assert np.max(abs(x.sum(2)-1))<1.e-10 and np.isfinite(x).all() and j.shape==m.shape
                ok=m>=0
                if x0 is None:
                    x0=x[0],j[0],m[0]
                for a,b in zip((x[0],j[0],m[0]),x0):
                    np.testing.assert_array_equal(a,b)
                amount=.5*np.abs(x[1:]-x[:-1]).sum(2)
                mov=amount.sum(0)
                assert x.shape[:2]==(16,len(rec["keys"]))
                assert ledger["solve"]["loaded"]==16*len(rec["keys"])
                cost.append(dict(file=file,arm=k[:-1],family=family,n=n,seed=int(k[-1]),
                                 batch=len(rec["keys"]),sec=ledger["sec"],**ledger["solve"],**ledger["response"]))
                for i,key in enumerate(rec["keys"]):
                    good=ok[:,i]
                    track=j[:,i]
                    reduction=track[0]-track[-1]
                    assert np.isfinite(track).all()
                    delta=-reduction if domain=="heat" else -reduction/track[0]*100
                    rows.append(dict(domain=domain,family=family,n=n,label=label,file=file,graph=key,i=i,
                        arm=k[:-1],seed=int(k[-1]),start=int(good[0]),last=int(good[-1]),
                        joint=int(good[-1] and delta< -1.e-6),held=int(good.any() and not (good[:-1]&~good[1:]).any()),
                        ever=int(good.any()),first=good.argmax() if good.any() else 16,
                        before=track[0],power=track[-1],best=track[good].min() if good.any() else np.nan,
                        initial_gap=m[0,i],gap=m[-1,i],move=mov[i],change=delta,
                        states="".join(str(int(v)) for v in good)))
    assert len(rows)==(384+64+192)*6
    return pd.DataFrame(rows),pd.DataFrame(cost).fillna(0)


def tab(p,keys):
    out=[]
    for key,g in p.groupby(keys):
        matched=g[g["last"]==1]
        pairs=g.pivot(index=["graph","label"],columns="seed",values="joint")
        out.append(dict(**dict(zip(keys,key)),count=len(g),graphs=g.graph.nunique(),start=g.start.sum(),
            safe=(g.start*g.held).sum(),rescued=((1-g.start)*g["last"]).sum(),last=g["last"].sum(),
            held=g.held.sum(),joint=g.joint.sum(),ever=g.ever.sum(),both=pairs.min(axis=1).sum(),
            mean_delta=g.change.mean(),median_delta=g.change.median(),safe_delta=matched.change.mean(),
            tv=g.move.mean(),end_mean=g.power.mean(),initial_mean=g.before.mean()))
    return pd.DataFrame(out)


def matched(p):
    rows=[]
    for family,g in p.groupby("family"):
        for k in ("global","drive"):
            h=g[g.arm=="local"].merge(g[g.arm==k],on=["graph","label","seed","n"],validate="one_to_one")
            h["group"]=h.n
            assert np.array_equal(h.before_x,h.before_y)
            common=(h.last_x==1)&(h.last_y==1)
            for metric in ("held","last","joint","cost"):
                if metric=="cost":
                    if not common.any():
                        continue
                    delta=h.power_x-h.power_y
                    stat=(boot(h,delta,common) if family.startswith("heat") else
                          100*np.expm1(boot(h,np.log(h.power_x/h.power_y),common)))
                    n=common.sum()
                else:
                    stat=100*boot(h,h[metric+"_x"]-h[metric+"_y"])
                    n=len(h)
                rows.append(dict(family=family,model="local",ref=k,metric=metric,
                                 n=n,value=stat[0],lo=stat[1],hi=stat[2]))
    return pd.DataFrame(rows)


if __name__=="__main__":
    REPORT.mkdir(exist_ok=True)
    p,bill=unpack()
    p.to_csv(REPORT/"paths.csv",index=False)
    bill.to_csv(REPORT/"cost.csv",index=False)
    matched(p).to_csv(REPORT/"paired.csv",index=False)
    table=tab(p,["family","arm"])
    table.to_csv(REPORT/"summary.csv",index=False)
    tab(p,["domain","label","n","arm"]).to_csv(REPORT/"strata.csv",index=False)
    print(table.round(3).to_string(index=False))
