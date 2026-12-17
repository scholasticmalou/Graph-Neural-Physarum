"""Recompute U4 intervention outcomes and attribute losses on common origins."""
import pandas as pd
import numpy as np
from review_drive import BASE, HERE, read, sha

ROOT=BASE/"archive/genfp_readback_20261216"
REPORT=ROOT/"report"


def family(name):
    kind=name.split("_")[0]
    if kind in ("water","heat","elec"):
        return kind
    return "micro_"+("M" if kind=="M" else name.split("_")[-1])


def extract():
    seal=read(ROOT/"output/complete.json")
    assert seal["lock"][2]==sha(HERE/"common_readback.py")==sha(ROOT/"common_readback.py")
    assert seal["lock"][3]==sha(BASE/"experiments/protocols/GENFP_U4_READBACK_2026-12-16.md")
    files=[]
    for name,h in seal["proof"].items():
        path=ROOT/"output"/name
        assert sha(path.with_suffix(".json"))==h
        d=read(path.with_suffix(".json"))
        assert d["lock"]==seal["lock"] and d["csv"]==sha(path.with_suffix(".csv"))
        assert d["counterfactual"]==2*d["n"]
        x=pd.read_csv(path.with_suffix(".csv"))
        assert len(x)==d["n"]
        files.append(x)
    frame=pd.concat(files,ignore_index=True)
    assert len(frame)==(894+400+2*640)*15 and frame.notna().all().all()
    frame["family"]=frame.group.map(family)
    identifiers=["group","seed","graph","i","t"]
    assert not frame.duplicated(identifiers).any()
    frame=frame.sort_values(identifiers)
    np.testing.assert_allclose(frame.actual.values.reshape(-1,15)[:,:-1],
                               frame.now.values.reshape(-1,15)[:,1:],atol=1e-10)
    return frame


def summary(frame):
    rows=[]
    for (family,start),block in frame.groupby(["family",frame.now>=0]):
        a,b,c=[block[z]>=0 for z in ("orig","equal","actual")]
        common=b&c
        hit=~c
        v=block[common]
        diff=v.cost_actual-v.cost_equal
        value=(diff.mean() if family=="heat" else 100*np.expm1(np.log(v.cost_actual/v.cost_equal).mean()))
        rows.append(dict(family=family,starts_ok=int(start),n=len(block),orig=a.sum(),equal=b.sum(),actual=c.sum(),
              hits=hit.sum(),amount_help=(~a&b).sum(),amount_harm=(a&~b).sum(),
              order_help=(~b&c).sum(),order_harm=(b&~c).sum(),A0B0=(~a&~b&hit).sum(),
              A0B1=(~a&b&hit).sum(),A1B0=(a&~b&hit).sum(),A1B1=(a&b&hit).sum(),
              anticipated=((block.pred_actual<0)&hit).sum(),prior_risk=((block.pred_orig<0)&hit).sum(),
              switch=((block.id_orig!=block.id_actual)&hit).sum(),matched=int(common.sum()),
              change=value,cheaper=(diff< -1e-9).sum()))
    return pd.DataFrame(rows)


if __name__=="__main__":
    REPORT.mkdir(exist_ok=True)
    d=extract()
    s=summary(d)
    s.to_csv(REPORT/"steps.csv",index=False)
    exits=d[(d.now>=0)&(d.actual<0)]
    exits.to_csv(REPORT/"lost.csv",index=False)
    print(s.round(4).to_string(index=False))
    deep=d[(d.group=="M_150_03")&(d.seed==1)&d.i.isin([4,17])]
    deep.to_csv(REPORT/"tail.csv",index=False)
    print(deep[deep.now.ge(0)&deep.actual.lt(0)].round(4).drop(columns=["graph","group","seed"]).to_string(index=False))
    cases=d[d.family=="micro_M"].copy()
    cases["excess"]=(-cases.actual).clip(lower=0)
    print("scaled gap",cases.excess.sum(),cases.groupby(["seed","group","i"]).excess.sum().nlargest(4))
