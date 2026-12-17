"""U2 checks from arrays; paired topology statistics and the original D/N gates."""
from pathlib import Path
import numpy as np
import pandas as pd
from review_drive import BASE, sha, read, summary, boot

HOME = BASE/"archive/genfp_execution_20261216"
OLD = BASE/"archive/micro_retreat_20261216/report/GENFP_MICRO_RETREAT_2026-12-16_PATHS.csv"
HERE = Path(__file__).resolve().parent
REPORT = HOME/"report"


def verify():
    gate=read(HOME/"gate.json")
    for k,sig in gate["lock"]["code"].items():
        p=BASE/"src" if k.startswith("genfp") else HERE
        assert sha(p/k)==sig==sha(HOME/k)
    assert gate["lock"]["spec"]==sha(BASE/"experiments/protocols/GENFP_U2_EXECUTION_2026-12-16.md")
    seal=read(HOME/"fit/sealed.json")
    assert seal["gate"]==sha(HOME/"gate.json")
    histories={}
    for key,h in seal["files"].items():
        path=HOME/"fit"/key
        done=read(path/"done.json")
        assert sha(path/"done.json")==h and sha(path/"e24.pt")==done["model"]
        assert done["history"]==sha(path/"history.json")
        history=read(path/"history.json")
        assert len(history)==192
        histories[key]=[[v[k] for k in ("step","ids","event","lr")] for v in history]
        for frame in history:
            assert frame["info"]["ledger"]["equilibria"]==192
            assert frame["info"]["response"]["forward"]==720
            assert frame["info"]["response"]["transpose"]==360
    for seed in range(2):
        assert histories["global"+str(seed)]==histories["local"+str(seed)]
    e=HOME/"eval"
    release=read(e/"complete.json")
    assert release["code"]==sha(HERE/"execute_eval.py")==sha(HOME/"execute_eval.py")
    assert release["fit"]==sha(HOME/"fit/sealed.json")
    packets=[]
    for key,h in release["jobs"].items():
        p=e/(key+".json")
        doc=read(p)
        assert sha(p)==h and doc["csv"]==sha(p.with_suffix(".csv"))
        assert doc["raw"]==sha(p.with_suffix(".npz"))
        frame=pd.read_csv(p.with_suffix(".csv"),dtype={"states":str})
        with np.load(p.with_suffix(".npz")) as d:
            for g,z in frame.groupby("group"):
                ok=d[g+"/ok"]
                assert np.array_equal(ok[-1],z.served)
                assert np.array_equal(ok.any(0)&~(ok[:-1]&~ok[1:]).any(0),z.held)
                assert np.array_equal((ok[:-1]&~ok[1:]).sum(0),z.harm)
                assert np.array_equal(ok[-1]&(d[g+"/power"][-1]/d[g+"/power"][0]<1-1e-8),z["last"])
                assert (np.abs(d[g+"/x"].sum(-1)-1)<1e-10).all()
                assert doc["groups"][g]["ledger"]["ledger"]["equilibria"]==16*len(z)
        packets.append(frame)
    return pd.concat(packets,ignore_index=True)


def pure_results(pure):
    prior=pd.read_csv(OLD,low_memory=False)
    prior=prior[prior.arm=="B04"].copy()
    prior["group"]=prior.batch.astype(str)+"_"+prior.side
    prior=prior.rename(columns={"j":"i"})
    keys=["group","graph","seed","i"]
    before=prior.drop(columns="first").rename(columns={"T1":"first","T15":"last","ok":"served","p0":"start"})
    frame=pd.concat([before[keys+["arm","first","last","served","held","start","power"]],pure],ignore_index=True)
    frame["side"]=frame.group.str.split("_").str[-1]
    df=frame.merge(prior[keys+["rq_power","rq_ok","panel","power","ok"]].rename(columns={"power":"ref","ok":"valid"}),
                   on=keys,validate="many_to_one")
    assert len(df)==3*894
    np.testing.assert_allclose(df.start,df.merge(before[keys+["start"]],on=keys,how="left",suffixes=("","_b")).start_b)
    records=[]
    for arm,v in df.groupby("arm"):
        for panel in ("legacy","42","150","300","all"):
            g=v if panel=="all" else v[v.panel==panel]
            d,n,e=[g[g.side==s].sort_values(["graph","seed","i"]) for s in ("D","N","event")]
            assert len(d)>0 and d[["graph","seed","i"]].equals(n[["graph","seed","i"]].set_axis(d.index))
            assert d.seed.tolist()==[0,1]*(len(d)//2)
            a=d["first"].values*n["first"].values
            b=d["last"].values*n["last"].values
            inter=b.reshape(-1,2).all(1).sum()
            common=[]
            for z in (d,n,e):
                k=z[(z.served==1)&(z.valid==1)]
                common.append(np.log(k.power/k.ref).mean())
            rec=dict(arm=arm,panel=panel,n=len(d),T1=a.sum(),T15=b.sum(),intersection=inter,
                     minimum_seed=min(b[::2].sum(),b[1::2].sum()),events=len(e),served=e.served.sum(),
                     held=e.held.sum(),common_pct=100*np.expm1(np.mean(common)))
            if panel=="legacy":
                graphs=sorted(g.graph.unique())
                weights=np.vstack([np.ones(40),np.random.default_rng(1214).multinomial(40,[1/40]*40,5000)])
                part=[]
                for z in (d,n,e):
                    q=z[(z.served==1)&(z.rq_ok==1)]
                    agg=np.log(q.power/q.rq_power).groupby(q.graph).agg(["sum","size"]).reindex(graphs,fill_value=0)
                    part.append((weights@agg["sum"])/(weights@agg["size"]))
                score=100*np.expm1(np.mean(part,axis=0))
                rec.update(rq=score[0],upper=np.quantile(score[1:],.975))
            records.append(rec)
    result=pd.DataFrame(records)
    result.to_csv(REPORT/"dn.csv",index=False)
    print(result.round(3).to_string(index=False))
    return df


if __name__=="__main__":
    full=verify()
    REPORT.mkdir(exist_ok=True)
    mixed=full[full.group.str.startswith("M_")]
    expected=2*(40+2*(24+24+32))
    assert mixed.groupby("arm").size().to_dict()==dict.fromkeys(("parent","global","local"),expected)
    summary(mixed,REPORT,[("local","global"),("local","parent"),("global","parent")])
    pure=pure_results(full[~full.group.str.startswith("M_")])
    metrics=full.assign(mix=full.group.str.startswith("M_")).groupby(["arm","mix"]).agg(
        trajectories=("seed","size"),risky=("cross","sum"),cleared=("cleared","sum"),
        exits=("harm","sum"),missed=("missed","sum"),stall=("stall","sum"),rate=("rate","mean"),
        moved=("cum","mean"),reshaped=("reshaped","sum"),deficit=("deficit","mean"))
    metrics.to_csv(REPORT/"mechanism.csv")
    print(metrics.round(4))
