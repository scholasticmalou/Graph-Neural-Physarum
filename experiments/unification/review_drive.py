"""Verify U1 provenance and compute paired, topology-clustered delivery statistics."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parents[2]
DIR=BASE/"archive/genfp_unified_20261216"
HERE=Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def boot(df, v, eligible=None):
    # One sampling weight per topology, maintaining paired seeds.
    labels, idx = np.unique(df.graph, return_inverse=True)
    use = np.ones(len(df)) if eligible is None else np.asarray(eligible,dtype=float)
    num = np.bincount(idx, weights=use*np.asarray(v))
    den = np.bincount(idx, weights=use)
    assert den.sum()>0
    rng=np.random.default_rng(161216)
    blocks=[]
    for tag,part in df.groupby("group"):
        loc=np.flatnonzero(np.isin(labels,part.graph.unique()))
        weights=rng.multinomial(len(loc),np.full(len(loc),1./len(loc)),5000)
        blocks.append(np.stack([weights@num[loc],weights@den[loc]]))
    totals=np.stack(blocks).sum(0)
    good=totals[1]>0
    sim=totals[0,good]/totals[1,good]
    return np.r_[num.sum()/den.sum(),np.quantile(sim,[.025,.975])]


def summary(df,out,comparisons):
    # No pooling of distinct M anchor pairs or linear constitutive settings.
    df=df.copy()
    df["panel"]=df.group.replace({"M_id_24_03":"original","M_ood_42_03":"original"})
    results,delta=[],[]
    for panel, group in df.groupby("panel"):
        for key, a in group.groupby("arm"):
            for tag in ("all",0,1):
                p=a if tag=="all" else a[a.seed==tag]
                cols=["first","last","served","held","losses"]
                wins=p.pivot(index="graph",columns="seed",values="last")
                results.append(dict(panel=panel,arm=key,seed=tag,n=len(p),
                    **{k:int(p[k].sum()) for k in cols},
                    both=int(wins.min(axis=1).sum()) if tag=="all" else "",
                    power=100*np.expm1(np.log(p.relative).mean()),avg=100*(p.relative.mean()-1),
                    median=100*(p.relative.median()-1),p95=100*(p.relative.quantile(.95)-1),
                    cumulative=100*p["cum"].mean()))
        for a,b in comparisons:
            ids=["group","graph","seed","i"]
            l=group[group.arm==a];r=group[group.arm==b]
            if not len(l) or not len(r):
                continue
            pair=l.merge(r,on=ids,validate="one_to_one")
            assert len(pair)==len(l)==len(r)
            np.testing.assert_allclose(pair.start_x,pair.start_y,rtol=1e-9)
            for field in ("last","served","held","first","cost"):
                if field=="cost":
                    v=np.log(pair.power_x/pair.power_y)
                    valid=pair.served_x.astype(bool)&pair.served_y.astype(bool)
                    if not valid.any():
                        continue
                    stat=np.expm1(boot(pair,v,valid))
                    gain=(v<0)&valid
                    loss=(v>0)&valid
                else:
                    v=pair[field+"_x"]-pair[field+"_y"]
                    valid=v.notna()
                    stat=boot(pair,v)
                    gain,loss=v>0,v<0
                delta.append(dict(panel=panel,model=a,ref=b,metric=field,n=int(valid.sum()),
                                  gain=int(gain.sum()),loss=int(loss.sum()),value=100*stat[0],
                                  lo=100*stat[1],hi=100*stat[2]))
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(delta).to_csv(out/"paired.csv",index=False)
    table=pd.DataFrame(results)
    table.to_csv(out/"summary.csv",index=False)
    df.to_csv(out/"paths.csv",index=False)
    print(table[table.seed=="all"][["panel","arm","n","first","last","served","held","both","power","p95"]].round(3).to_string(index=False))


def verify():
    gate=read(DIR/"gate.json")
    for file, digest in gate["proof"]["code"].items():
        p=BASE/("src" if file.startswith("genfp_") else "experiments/protocols" if file.endswith(".md")
                else "experiments/unification")/file
        assert sha(DIR/file)==sha(p)==digest
    lock=read(DIR/"fit/sealed.json")
    assert lock["lock"]["gate"]==sha(DIR/"gate.json")
    assert len(lock["files"])==4
    jobs, graphs = {},set()
    for name,digest in lock["files"].items():
        home=DIR/"fit"/name
        assert sha(home/"done.json")==digest
        proof=read(home/"done.json")
        assert proof["lock"]==lock["lock"]
        assert proof["history"]==sha(home/"history.json") and proof["model"]==sha(home/"e24.pt")
        hist=read(home/"history.json")
        graphs.update(proof["train"])
        assert len(hist)==192 and all(r["costs"]["extra_rhs"]==120 for r in hist)
        assert all(r["costs"]["ledger"]["equilibria"]==128 for r in hist)
        assert all(r["costs"]["response"]["forward"]==360 and r["costs"]["response"]["transpose"]==120 for r in hist)
        jobs[name]=[[r[k] for k in ["ids","lr","step"]] for r in hist]
        for i in range(0,192,8):
            assert sorted(j for r in hist[i:i+8] for j in r["ids"])==list(range(64))
    for seed in (0,1):
        assert jobs["total"+str(seed)]==jobs["split"+str(seed)]
    e=DIR/"eval"
    seal=read(e/"complete.json")
    assert seal["fit"]==sha(DIR/"fit/sealed.json")
    assert seal["code"]==sha(HERE/"drive_eval.py")==sha(DIR/"drive_eval.py")
    assert seal["spec"]==sha(BASE/"experiments/protocols/GENFP_U1_SYNTHETIC_2026-12-16.md")
    assert len(graphs)==64
    for label,keys in seal["panels"].items():
        assert graphs.isdisjoint(keys)
        graphs.update(keys)
    assert seal["pure_graph_seeds"]==894 and len(seal["parts"])==36
    dfs=[]
    for k,digest in seal["parts"].items():
        record=e/(k+".json")
        assert sha(record)==digest
        info=read(record)
        for field,extension in [("csv",".csv"),("arrays",".npz")]:
            assert info[field]==sha(record.with_suffix(extension))
        df=pd.read_csv(record.with_suffix(".csv"),dtype={"states":str})
        assert len(df)==info["n"]
        with np.load(record.with_suffix(".npz")) as raw:
            for label,part in df.groupby("group"):
                z=raw[label+"/power"]
                np.testing.assert_allclose(z[-1]/z[0],part.relative)
                ok=raw[label+"/ok"] if label.startswith("M_") else np.ones(z.shape,dtype=bool)
                assert np.array_equal(ok[-1],part.served) and np.array_equal(ok.all(0),part.held)
                assert np.array_equal(ok[-1]&(z[-1]/z[0]<1-1e-8),part["last"])
                np.testing.assert_allclose(raw[label+"/x"].sum(-1),1.,atol=1e-10,rtol=0)
        dfs.append(df)
    return pd.concat(dfs,ignore_index=True)


if __name__=="__main__":
    summary(verify(),DIR/"analysis",[("split","total"),("split","B04"),("total","B04")])
