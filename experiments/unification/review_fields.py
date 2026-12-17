"""U10 verification and cluster-paired comparisons. Only graph-level resampling."""
import numpy as np
import pandas as pd
from review_drive import sha,read,BASE,HERE,boot

ROOT=BASE/"archive/genfp_fields_20261216"
U8=BASE/"archive/genfp_function_20261216"
OUT=ROOT/"report"
ARMS=("separate","shared","signed")
COMPARE=(("shared","separate"),("signed","separate"),("signed","shared"))


def verify():
    gate=read(ROOT/"gate.json")
    assert len(gate["checks"])==4
    for k,h in gate["lock"]["files"].items():
        src=BASE/("src" if k.startswith("genfp_") else "experiments/protocols") if k.endswith(".md") or k.startswith("genfp_") else HERE
        assert sha(src/k)==sha(ROOT/k)==h
    fit=read(ROOT/"fit/seal.json")
    assert fit["gate"]==sha(ROOT/"gate.json") and len(fit["models"])==6
    for name,h in fit["models"].items():
        dr=ROOT/"fit"/name
        assert sha(dr/"end.pt")==h and sha(dr/"history.json")==fit["histories"][name]
        prior=read(U8/f"fit/early{name[-1]}/history.json")
        cur=read(dr/"history.json")
        assert len(cur)==len(prior)==64
        assert all(a["spec"]==b["spec"] and a["lr"]==b["lr"] for a,b in zip(cur,prior))
        if name.startswith("separate"):
            assert [a["loss"] for a in prior]==[a["loss"] for a in cur]


def packets(which,count):
    dr=ROOT/which
    seal=read(dr/"complete.json")
    assert len(seal["files"])==count and seal["lock"][0]==sha(ROOT/"fit/seal.json")
    assert seal["lock"][1]==sha(ROOT/"fields_eval.py")==sha(HERE/"fields_eval.py")
    if which!="paired":
        script="fields_"+which+".py"
        assert seal["lock"][2]==sha(ROOT/script)==sha(HERE/script)
    dfs=[]
    cost=[]
    for k,h in seal["files"].items():
        stem=dr/k
        info=read(stem.with_suffix(".json"))
        assert h==sha(stem.with_suffix(".json")) and info["lock"]==seal["lock"]
        assert sha(stem.with_suffix(".csv"))==info["table"]
        assert sha(stem.with_suffix(".npz"))==info["raw" if which=="paired" else "data"]
        d=pd.read_csv(stem.with_suffix(".csv"))
        with np.load(stem.with_suffix(".npz")) as a:
            if which=="paired":
                d["arm"]=k.split("/")[0]
                assert info["loaded"]==16*len(d)==2560
                assert np.abs(a["x"].sum(-1)-1).max()<1.e-10
                def state(z):
                    return a[z][:,-1].reshape(4,5,8).transpose(0,2,1).flatten()
                np.testing.assert_allclose(state("power"),d.power)
                np.testing.assert_allclose(state("potential"),d.potential)
                np.testing.assert_array_equal(state("violation")<=1.e-6,d.served)
                cost.append({j:info[j] for j in ("loaded","reference","forward","transpose","panel_init","offline","seconds")})
            elif which=="transfer":
                for label,logs in info["ledger"].items():
                    subset=d[(d.arm==label[:-1])&(d.seed==int(label[-1]))]
                    np.testing.assert_allclose(subset.cost,a[label+"/j"][-1])
                    np.testing.assert_array_equal(subset["last"],a[label+"/m"][-1]>=0)
                    assert np.abs(a[label+"/x"].sum(-1)-1).max()<1.e-10
                    cost.append(dict(label=label,sec=logs["seconds"],**logs["physical"],
                                     forward=logs["responses"][0],transpose=logs["responses"][1]))
            else:
                for (block,arm),sub in d[d.arm!="U2"].groupby(["group","arm"]):
                    prefix=block+"/"+arm+"/"
                    np.testing.assert_allclose(sub.cost,a[prefix+"p"][-1])
                    valid=a[prefix+"m"]>=0
                    np.testing.assert_array_equal(sub.served,valid[-1])
                    np.testing.assert_array_equal(sub.held,valid.any(0)&~(valid[:-1]&~valid[1:]).any(0))
                    assert np.abs(a[prefix+"x"].sum(-1)-1).max()<1.e-10
                    log=info["ledger"][block][arm]
                    cost.append(dict(arm=arm,block=block,deviation=log["deviation"],bal=log["physical"]["equilibria"],
                              seconds=log["seconds"],forward=log["responses"][0],transpose=log["responses"][1],
                              reference=log["responses"][2]))
        dfs.append(d)
    d=pd.concat(dfs,ignore_index=True)
    d.to_csv(OUT/(which+"_raw.csv"),index=False)
    pd.DataFrame(cost).to_csv(OUT/(which+"_ledger.csv"),index=False)
    return d


def coordinate_checks():
    dr=ROOT/"paired"
    seal=read(dr/"complete.json")
    for k in ("axes","stars"):
        assert sha(dr/(k+".csv"))==seal[k]
    stars=pd.read_csv(dr/"stars.csv")
    for field in ("prior","residual","increment","s","f","p","y"):
        stars[field]=(stars[field]*stars.ideal>1e-9).astype(int)
    summary=stars.groupby(["arm","size"])[["prior","residual","increment","s","f","p","y"]].sum()
    summary.to_csv(OUT/"stars.csv")
    print(summary.to_string())
    axes=pd.read_csv(dr/"axes.csv")
    assert len(axes)==6144 and axes.fd.max()<1.e-6
    tbl=axes.groupby(["level","relation","arm"])[["dual","flipped","energy","source"]].mean()
    tbl.to_csv(OUT/"ranking.csv")
    print(tbl.loc["y"].round(4).to_string())
    pairs=[]
    for label,g in axes[axes.level=="y"].groupby("relation"):
        g=g.pivot(index=["n","graph","seed","guard"],columns="arm",values="dual").reset_index()
        g["group"]=g.n
        for a,b in COMPARE:
            e=100*boot(g,g[a]-g[b])
            pairs.append(dict(mode=label,arm=a,ref=b,change=e[0],lo=e[1],hi=e[2]))
    pd.DataFrame(pairs).to_csv(OUT/"ranking_effects.csv",index=False)


def comparisons(g,keys,metric,tag,refs=COMPARE):
    # Each graph belongs to one stratum. Multiple endpoint roles and seeds stay together.
    rows=[]
    for arm,ref in refs:
        m=g[g.arm==arm].merge(g[g.arm==ref],on=keys,validate="one_to_one",suffixes=("_a","_b"))
        assert len(m)==len(g[g.arm==arm]) and len(m)>0
        m["group"]=m.stratum_a
        assert m.groupby("graph").group.nunique().max()==1
        np.testing.assert_allclose(m.init_a,m.init_b,atol=1.e-9,rtol=1.e-9)
        ok=m.ok_a.eq(1)&m.ok_b.eq(1)
        assert ok.any()
        eff=(boot(m,m.j_a-m.j_b,ok) if metric=="temp" else
             100*np.expm1(boot(m,np.log(m.j_a/m.j_b),ok)))
        wins=100*boot(m,m.win_a-m.win_b)
        rows.append(dict(task=tag,arm=arm,ref=ref,n=len(m),common=ok.sum(),
            cheaper=((m.j_a<m.j_b-1e-8)&ok).sum(),change=eff[0],lo=eff[1],hi=eff[2],
            gained=(m.win_a>m.win_b).sum(),lost=(m.win_a<m.win_b).sum(),
            delta=wins[0],win_lo=wins[1],win_hi=wins[2]))
    return rows


def primary(d):
    assert len(d)==3840
    keys=["graph","n","guard","seed","arm"]
    q=d[d.weight.eq(1)].merge(d[d.weight.eq(0)],on=keys,suffixes=("_P","_U"),validate="one_to_one")
    q["joint"]=q.served_P.eq(1)&q.served_U.eq(1)&(q.gain_P>1e-8)&(q.gain_U>1e-8)
    q["held"]=q.held_P*q.held_U
    q["both"]=q.served_P*q.served_U
    q["first"]=(q.p_adv_P>1e-8)&(q.u_adv_P>1e-8)&q.okp_P&q.oku_P
    q["special"]=q.joint&(q.power_U-q.power_P>1e-8*q.p0_P)&(q.potential_P-q.potential_U>1e-7)
    q["cost"]=100*(q.power_P/q.p0_P-1)
    q["temp"]=q.potential_U-q.u0_U
    q["gaps"]=q.area_P+q.area_U
    for name,group in [("main",["arm"]),("strata",["arm","n","guard","seed"])]:
        tbl=q.groupby(group).agg(ncase=("graph","size"),first=("first","sum"),special=("special","sum"),
             joint=("joint","sum"),served=("both","sum"),held=("held","sum"),power=("cost","mean"),
             source=("temp","mean"),gap=("gaps","sum"),tvP=("tv_P","mean"),tvU=("tv_U","mean"))
        tbl.to_csv(OUT/(name+".csv"))
        if name=="main":
            print(tbl.round(4).to_string())
    q.to_csv(OUT/"endpoints.csv",index=False)
    res=[]
    for w,tag in ((1.,"power"),(0.,"temp")):
        g=d[d.weight.eq(w)].copy()
        g["ok"]=g.served
        g["stratum"]=g.n
        g["init"]=g.p0 if w else g.u0
        g["j"]=g.power if w else g.potential
        g["win"]=((g.gain>1e-8)&g.served.eq(1)).astype(int)
        res.extend(comparisons(g,keys[:-1],tag,tag))
    mid=d[~d.weight.isin([0.,1.])].copy()
    mid["win"]=mid.served.eq(1)&mid.gain.gt(1e-8)
    mid.groupby(["arm","weight"]).agg(n=("seed","size"),win=("win","sum"),gain=("gain","mean"),
               held=("held","sum")).to_csv(OUT/"mix.csv")
    return res


def transfer(d):
    assert len(d)==3072
    d=d[d.arm!="parent"].copy()
    d["task"]=np.where(d.family=="water",d.label,d.family)
    d["ok"]=d["last"]
    d["j"]=d.cost
    d["init"]=d.initial
    d["stratum"]=d.n
    d["recovered"]=(1-d.ok0)*d.ok
    table=d.groupby(["task","arm"]).agg(ncase=("graph","size"),win=("win","sum"),served=("ok","sum"),
         held=("held","sum"),recovered=("recovered","sum"),gain=("gain","mean"),moved=("tv","mean"))
    table.to_csv(OUT/"transfer.csv")
    print(table.round(4).to_string())
    return [row for task,g in d.groupby("task") for row in comparisons(g,["file","graph","seed"],
                   "temp" if task=="heat" else "power",task)]


def micro(d):
    assert len(d)==4*(400+894)
    m=d[d.group.str.startswith("M_")].copy()
    m["task"]="M"+m.group.str[-2:]
    m["stratum"]=m.group.str[2:-3]
    m["init"],m["j"],m["ok"]=m.p0,m.cost,m.served
    table=m.groupby(["task","arm"]).agg(n=("seed","size"),win=("win","sum"),ok=("served","sum"),
               held=("held","sum"),loss=("losses","sum"))
    table.to_csv(OUT/"micro.csv")
    print(table.to_string())
    q=d[~d.group.str.startswith("M_")].copy()
    q["side"]=q.group.str.split("_").str[-1]
    for arm,g in q.groupby("arm"):
        dn=g[g.side!="event"].pivot(index=["graph","seed"],columns="side",values="win")
        assert len(dn)==224 and dn.min(axis=1).sum()==223
        occ=g[g.side=="event"]
        assert len(occ)==446 and occ.held.sum()==408 and occ.served.sum()==409
    refs=(*COMPARE,*[(k,"U2") for k in ARMS])
    return [r for tag,g in m.groupby("task") for r in comparisons(g,["group","graph","i","seed"],"power",tag,refs)]


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    verify()
    coordinate_checks()
    stats=primary(packets("paired",24))
    if (ROOT/"micro/complete.json").exists():
        stats+=micro(packets("micro",24))
    if (ROOT/"transfer/complete.json").exists():
        stats+=transfer(packets("transfer",200))
    r=pd.DataFrame(stats)
    r.to_csv(OUT/"effects.csv",index=False)
    print(r[["task","arm","ref","common","change","lo","hi","gained","lost"]].round(3).to_string(index=False))
