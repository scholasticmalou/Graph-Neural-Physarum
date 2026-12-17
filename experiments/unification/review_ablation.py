"""Paired U7 summaries. Positive change means worse with the drive increment."""
from review_drive import sha, read, BASE, HERE, boot
import pandas as pd
import numpy as np

ROOT=BASE/"archive/genfp_ablation_20261216"
REPORT=ROOT/"report"


def variant(group):
    if group.startswith("M_"):
        return "micro_"+group[-2:]
    if group.startswith("water"):
        return "water_"+group.split("_")[-1]
    if group.startswith("heat"):
        return "thermal_"+group.split("_")[2]
    return "electric_M"


def collect():
    sealed=read(ROOT/"out/complete.json")
    assert len(sealed["logs"])==210
    assert sealed["lock"][-2]==sha(HERE/"common_ablation.py")
    assert sealed["lock"][-1]==sha(BASE/"experiments/protocols/GENFP_U7_DRIVE_ABLATION_2026-12-16.md")
    prior=pd.read_csv(BASE/"archive/genfp_switch_20261216/report/paths.csv")
    prior=prior[prior.arm=="base"]
    rows=[]
    for file,signature in sealed["logs"].items():
        path=ROOT/f"out/{file}.json"
        info=read(path)
        assert sha(path)==signature and info["data"]==sha(path.with_suffix(".npz"))
        assert sealed["lock"]==info["lock"]
        with np.load(path.with_suffix(".npz")) as a:
            for run in info["sets"]:
                group,seed=run["label"],run["seed"]
                prefix=f"{group}/{seed}/"
                r={k[len(prefix):]:a[k] for k in a if k.startswith(prefix)}
                assert run["offline"]["loaded"]==2*len(run["keys"])
                assert np.abs(r["x"].sum(2)-1).max()<1.e-10
                for i,key in enumerate(run["keys"]):
                    ok=r["margin"][:,i]>=0
                    c=r["cost"][:,i]
                    improved=(c[0]-c[-1]>1.e-6 if group.startswith("heat") else c[-1]<c[0]*(1-1.e-8))
                    rows.append(dict(group=group,family_u=variant(group),seed=seed,i=i,graph=key,
                        orig=c[0],j=c[-1],ok=int(ok[-1]),success=int(ok[-1] and improved),
                        keep=int(ok.any() and not (ok[:-1]&~ok[1:]).any()),
                        **{k:v[i] for k,v in r.items() if v.ndim==1}))
    data=pd.DataFrame(rows).merge(prior,on=["group","seed","i","graph"],validate="one_to_one")
    assert len(data)==400+256+128+384
    np.testing.assert_allclose(data.orig,data.init,atol=1.e-9,rtol=1.e-9)
    return data


def summarize(d):
    records=[]
    for name,p in d.groupby("family_u"):
        h=p.copy()
        h["group"]=h.group.str.split("_").str[1] if name.startswith("micro") else "all"
        def effect(a,b,mask):
            if not mask.any():
                return np.full(3,np.nan)
            if name.startswith("thermal"):
                return boot(h,a-b,mask)
            return 100*np.expm1(boot(h,np.log(a/b),mask))
        m=h.ok_original&h.ok_ablated
        k=(h.ok==1)&(h["last"]==1)
        a=effect(h.j_original,h.j_ablated,m)
        b=effect(h.power,h.j,k)
        records.append(dict(name=name,n=len(h),without=h.success.sum(),enabled=h.joint.sum(),
            without_ok=h.ok.sum(),enabled_ok=h["last"].sum(),without_hold=h.keep.sum(),enabled_hold=h.holds.sum(),
            without_rescue=(~h.start&h.ok.eq(1)).sum(),enabled_rescue=(~h.start&h["last"].eq(1)).sum(),
            first_common=m.sum(),first_beat=(m&(h.j_original<h.j_ablated-1e-8)).sum(),first=a[0],
            first_lo=a[1],first_hi=a[2],joint=k.sum(),better=(k&(h.power<h.j-1e-8)).sum(),
            value=b[0],lo=b[1],hi=b[2]))
    return pd.DataFrame(records)


if __name__=="__main__":
    REPORT.mkdir(exist_ok=True)
    d=collect()
    d.to_csv(REPORT/"paths.csv",index=False)
    result=summarize(d)
    result.to_csv(REPORT/"summary.csv",index=False)
    print(result.round(4).to_string(index=False))
