"""U12. Reuse U11 delivery and cost conventions, without additional physics calls."""
import pandas as pd
import numpy as np
from collect_budget import ARCHIVE,OUT as SOURCE,U11,read,digest,select,CUTS
from review_budget import interval,delta,DTYPE

U12 = ARCHIVE/"genfp_swap_20261216"
OUT = U12/"report"
KEYS = ["packet","block","seed"]
IDS = ["case","seed"]


def convert(z, frame):
    if frame.family.iloc[0]=="heat":
        return z.copy()
    if frame.family.iloc[0]=="power":
        assert len(frame)==40
        out=z.copy()
        out[:,:8] += frame.j0.to_numpy()[:8]
        out[:,8:16] = frame.j0.to_numpy()[8:16] + 10*z[:,8:16]
        return out
    assert np.nanmin(z)>0
    return np.log(z)


def collect():
    D = pd.read_csv(SOURCE/"paths.csv.gz",dtype=DTYPE)
    orig = D[(D.t<=15)&D.arm.isin(["shared","MD"])].copy()
    orig["arm"] = orig.arm.map({"shared":"NN","MD":"GG"})
    batches = orig[(orig.t==15)&(orig.arm=="NN")].groupby(KEYS)
    expected = read(U12/"raw/complete.json")
    assert digest(U12/"raw/complete.json")=="408b91d3d34627c10a4db075604c0bbf815d1e24404625801c3ea450e1e56546"
    assert digest(U12/"gate.json")==expected["code"]["gate"]
    for k,h in (read(U12/"gate.json")["inputs"]|{"swap_run.py":expected["code"]["script"]}).items():
        assert digest(U12/k)==h
    assert digest(U11/"raw/complete.json")=="afa1269ae7ba9c93fb725f73715ea4f1457b0ffb56da47608bef40cd78507b2e"
    assert len(expected["files"])==432
    columns = "graph cluster n label packet block slot pair case family seed i0 j0".split()
    core = "arm t last_ok last best_ok best held lost best_at first".split()
    new,local,ledger = [],[],[]
    md_volume = {}
    for key,h in expected["files"].items():
        f=U12/"raw"/key
        info=read(f.with_suffix(".json"))
        assert digest(f.with_suffix(".json"))==h and info["code"]==expected["code"]
        assert digest(f.with_suffix(".npz"))==info["data"]
        with np.load(f.with_suffix(".npz")) as data:
            for b,desc in info["blocks"].items():
                d = batches.get_group((info["name"],b,info["seed"])).sort_values("slot")[columns].reset_index(drop=True)
                n=len(d)
                assert n==desc["size"] and np.array_equal(d.slot, np.arange(n))
                if info["seed"]==0:
                    with np.load(U11/"raw"/(info["name"]+".npz")) as gg:
                        displacement = np.abs(np.diff(gg[b+"/MD/x"][:16],axis=0)).sum(-1)*.5
                    for t in CUTS:
                        md_volume.update(zip(zip(d.case,[t]*n),displacement[:t].sum(0)))
                for arm in ("GN","NG","local"):
                    ledger.append(dict(key=key,block=b,arm=arm,size=n,**desc[arm]))
                prefix = b+"/local/"
                record = d.iloc[np.tile(np.arange(n),15)].reset_index(drop=True)
                record["step"] = np.repeat(np.arange(1,16),n)
                for k in data.files:
                    if k.startswith(prefix):
                        v = data[k]
                        short = k[len(prefix):]
                        if short in ("init","GN","NN","GG","NG"):
                            v = convert(v,d)
                        record[("volume_"+short) if short in ("n","g") else short] = v.ravel()
                local.append(record)
                for arm in ("GN","NG"):
                    packet = b+"/"+arm+"/"
                    x, raw, ok, request, got, hit, err = [data[packet+k] for k in
                                            ("x","j","ok","request","got","hit","err")]
                    assert np.isfinite(x).all() and x.min()>=0. and err.max()<1.e-9
                    np.testing.assert_allclose(x.sum(-1),1.,atol=1.e-11,rtol=0.)
                    np.testing.assert_allclose(np.abs(np.diff(x,axis=0)).sum(-1)*.5,got,atol=1.e-11)
                    assert (got<=request+1.e-9).all()
                    assert (abs(got-request)[~hit]<1.e-9).all()
                    j = convert(raw,d)
                    np.testing.assert_allclose(j[0],d.j0,atol=1.e-9)
                    np.testing.assert_array_equal(ok[0],d.i0)
                    _,best,first,lost = select(raw,ok)
                    vals = []
                    for t in CUTS:
                        idx = best[t]
                        loss = lost[t]
                        result = np.where(idx>=0,j[idx,np.arange(n)],np.nan)
                        vals.append(dict(arm=arm,t=t,last_ok=ok[t],last=j[t],
                            best_ok=idx>=0,best=result,held=(idx>=0)&(loss==0),lost=loss,
                            best_at=idx,first=first[t],requested=request[:t].sum(0),tv=got[:t].sum(0),
                            caps=hit[:t].sum(0),shortfall=(request[:t]-got[:t]).sum(0),
                            max_err=err[:t].max(0)))
                    cols = {k:np.concatenate([np.broadcast_to(z[k],n) for z in vals]) for k in vals[0]}
                    new.append(pd.concat([d.iloc[np.tile(np.arange(n),len(vals))].reset_index(drop=True),
                                          pd.DataFrame(cols)],axis=1))
    out = pd.concat([orig[columns+core],*new],ignore_index=True)
    anchors = pd.concat(local,ignore_index=True)
    assert len(out)==3342*4*6 and len(anchors)==3342*15
    assert not anchors.duplicated(IDS+["step"]).any() and not out.duplicated(IDS+["arm","t"]).any()
    for side,src in (("GN","n"),("NG","g")):
        expected = out[(out.arm==side)&(out.t==1)].merge(anchors[anchors.step==1],on=IDS,validate="1:1")
        np.testing.assert_allclose(expected.requested,expected["volume_"+src],atol=1.e-9)
        np.testing.assert_allclose(expected["last"],expected[side],atol=1.e-8)
        np.testing.assert_array_equal(expected.last_ok,expected[side+"_ok"])
    # G on the fixed neural trajectory differs from G on its own trajectory.
    orig_vol = anchors.groupby(IDS)["volume_n"].cumsum()
    key = pd.MultiIndex.from_frame(anchors[IDS+["step"]])
    use = out.arm=="NN"
    out.loc[use,"tv"] = pd.Series(orig_vol.to_numpy(),index=key).loc[
        pd.MultiIndex.from_frame(out.loc[use,IDS+["t"]])].to_numpy()
    use = out.arm=="GG"
    out.loc[use,"tv"] = [md_volume[row] for row in zip(out.loc[use,"case"],out.loc[use,"t"])]
    assert out.tv.notna().all()
    for k in ("best","last"):
        tol=out.family.map({"heat":1.e-6,"source":1.e-7}).fillna(1.e-8)
        out[k+"_pass"]=out[k+"_ok"]&((out.family=="event")|((out.j0-out[k])>tol))
    assert not (out.last_pass&~out.best_pass).any()
    out.to_csv(OUT/"paths.csv.gz",index=False)
    anchors.to_csv(OUT/"anchors.csv.gz",index=False)
    pd.DataFrame(ledger).to_csv(OUT/"ledger.csv",index=False)
    return out, anchors

def summarize(d, anchors):
    terminal = d[d.t==15].copy()
    for name,z,parts in (("curve",d,["t"]),("seed",terminal,["seed"]),("label",terminal,["n","label"])):
        z.groupby(["family","arm"]+parts,dropna=False).agg(ncase=("case","size"),graphs=("graph","nunique"),
           ok0=("i0","sum"),last=("last_pass","sum"),best=("best_pass","sum"),ok=("best_ok","sum"),
           served=("last_ok","sum"),held=("held","sum"),tv=("tv","mean"),cap=("caps","sum"),
           max_err=("max_err","max")).to_csv(OUT/(name+".csv"))
    duos=[]
    for a,b in [("D","N"),("power","source")]:
        cols = ["seed","pair","arm","t","graph"]
        v = d[d.family==a].merge(d[d.family==b],on=cols,validate="1:1")
        assert len(v)==(d.family==a).sum()
        for tag,g in v.groupby(["arm","t"]):
            duos.append(dict(family=a+"+"+b,arm=tag[0],t=tag[1],n=len(g),
                **{k:int((g[k+"_x"]&g[k+"_y"]).sum()) for k in ("last_pass","best_pass","held")}))
    pd.DataFrame(duos).to_csv(OUT/"joint.csv",index=False)
    rows,interactions=[],[]
    for family,grp in terminal.groupby("family"):
        arms={arm:g.set_index(IDS).sort_index() for arm,g in grp.groupby("arm")}
        shared=arms["NN"]
        assert all(shared.index.equals(v.index) for v in arms.values())
        for rule in ("last","best"):
            for a,b in (("GN","NN"),("NG","NN"),("GG","NN"),("GN","GG"),("NG","GG"),("NG","GN")):
                x,y=arms[a],arms[b]
                s,t=x[rule+"_pass"],y[rule+"_pass"]
                good=x[rule+"_ok"] & y[rule+"_ok"]
                gap=interval(shared,100.*s-100.*t)
                price=delta(family,interval(shared,x[rule]-y[rule],good))
                rows.append(dict(family=family,rule=rule,a=a,b=b,n=len(x),new=int((s&~t).sum()),
                       lost=int((t&~s).sum()),diff=gap[0],low=gap[1],high=gap[2],
                       joint=int(good.sum()),lower=int((good&(x[rule]<y[rule]-1.e-10)).sum()),
                       cost=price[0],lo=price[1],hi=price[2]))
            ok=np.logical_and.reduce([z[rule+"_ok"].to_numpy() for z in arms.values()])
            for field in ("cost","success","held"):
                if rule=="best" and field=="held":
                    continue
                if field=="cost":
                    values={k:v[rule] for k,v in arms.items()}
                    mask=ok
                else:
                    values={k:100.*v["held" if field=="held" else rule+"_pass"] for k,v in arms.items()}
                    mask=np.ones(len(shared),bool)
                nn,gn,ng,gg = (values[k] for k in ("NN","GN","NG","GG"))
                row=dict(family=family,rule=rule,field=field,n=int(mask.sum()))
                for key,arr in (("direction_n",nn-gn),("direction_g",ng-gg),
                                ("volume_n",nn-ng),("volume_g",gn-gg),("interaction",nn-gn-ng+gg)):
                    val=interval(shared,arr,mask)
                    row.update({key:val[0],key+"_lo":val[1],key+"_hi":val[2]})
                interactions.append(row)
    pd.DataFrame(rows).to_csv(OUT/"contrasts.csv",index=False)
    pd.DataFrame(interactions).to_csv(OUT/"interaction.csv",index=False)
    labels = np.where(anchors.step==1,"initial",np.where(anchors.ok,"safe","deficit"))
    sets = []
    for (family,stage),g in anchors.groupby(["family",labels]):
        for one,two in (("NN","GN"),("NG","GG")):
            a,b=g[one+"_ok"],g[two+"_ok"]
            good=a&b
            gap=interval(g,100.*a-100.*b)
            price=delta(family,interval(g,g[one]-g[two],good))
            sets.append(dict(family=family,stage=stage,amount=one[-1],n=len(g),
                   graphs=g.graph.nunique(),ok0=int(g.ok.sum()),n_ok=int(a.sum()),g_ok=int(b.sum()),
                   new=int((a&~b).sum()),lost=int((~a&b).sum()),
                   diff=gap[0],low=gap[1],high=gap[2],joint=int(good.sum()),
                   cheaper=int((good&(g[one]<g[two]-1.e-10)).sum()),cost=price[0],lo=price[1],hi=price[2]))
    pd.DataFrame(sets).to_csv(OUT/"anchor_pairs.csv",index=False)
    size=terminal[terminal.arm.isin(["NG","GN"])]
    print("caps",size.caps.sum(),anchors.hit_g.sum(),anchors.hit_n.sum(),"err",size.max_err.max())
    billing=pd.read_csv(OUT/"ledger.csv").groupby("arm").sum(numeric_only=True)
    assert billing.loc["local","loaded"]==4*len(anchors)
    for arm in ("GN","NG"):
        assert tuple(billing.loc[arm,["loaded","grad","forward","transpose","ref_col","ref_full"]]) == (
                53472,50130,250650,150390,29040,6720)
    billing.to_csv(OUT/"costs.csv")
    print("PASS",len(d),len(anchors),len(rows),len(interactions))


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    summarize(*collect())
