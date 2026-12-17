"""Recompute U8 from sealed physical trajectories. Cluster all related rows by base graph."""
from review_drive import BASE, HERE, sha, read, boot
import numpy as np
import pandas as pd

ROOT=BASE/"archive/genfp_function_20261216"
OUT=ROOT/"report"
WEIGHTS=[1.,0.,.25,.5,.75]


def verify():
    gate=read(ROOT/"gate.json")
    assert len(gate["rows"])==4
    pin=gate["lock"]
    for k,h in pin["code"].items():
        source=BASE/("src" if k=="genfp_goal.py" else "experiments/protocols") if k.endswith(".md") or k=="genfp_goal.py" else HERE
        assert sha(source/k)==sha(ROOT/k)==h
    assert pin["parent"]==sha(BASE/"archive/genfp_common_20261216/checks.json")
    sealed=read(ROOT/"fit/seal.json")
    assert len(sealed["models"])==4 and sealed["gate"]==sha(ROOT/"gate.json")
    for seed in (0,1):
        specs=[]
        for arm in ("early","late"):
            key=f"{arm}{seed}"
            dr=ROOT/"fit"/key
            assert sha(dr/"end.pt")==sealed["models"][key]
            assert sha(dr/"history.json")==sealed["histories"][key]
            records=read(dr/"history.json")
            assert len(records)==64
            specs.append([z["spec"] for z in records])
        assert specs[0]==specs[1]
        tally=np.zeros((64,2),dtype=int)
        for spec in specs[0]:
            tally[spec["ids"],np.array(spec["guard"],int)]+=1
        assert (tally==8).all()
    fn=ROOT/"paired/panels.json"
    graphs=read(fn)
    assert len(graphs)==128 and len({g["topology"] for g in graphs.values()})==128
    assert sha(fn)==read(ROOT/"paired/seal.json")["panels"]


def packets(which):
    folder=ROOT/which
    manifest=read(folder/"seal.json")
    lock=[sha(ROOT/"fit/seal.json"),sha(HERE/"goal_eval.py")]
    paired=which=="paired"
    if not paired:
        lock.append(sha(HERE/"goal_transfer.py"))
    assert manifest["lock"]==lock and len(manifest["logs"])==(24 if paired else 200)
    dfs=[]
    stars=[]
    for k,sig in manifest["logs"].items():
        stem=folder/k
        assert sha(stem.with_suffix(".json"))==sig
        r=read(stem.with_suffix(".json"))
        assert r["lock"]==lock and sha(stem.with_suffix(".csv"))==r["table"]
        assert sha(stem.with_suffix(".npz"))==r["raw" if paired else "data"]
        df=pd.read_csv(stem.with_suffix(".csv"))
        with np.load(stem.with_suffix(".npz")) as a:
            if paired:
                assert r["loaded"]==16*len(df) and len(df)==160
                def field(z,t):
                    return a[z][:,t].reshape(4,5,8).transpose(0,2,1).flatten()
                for k0,v in (("power","power"),("potential","potential"),("gain","gain")):
                    np.testing.assert_allclose(df[v],field(k0,-1),atol=1e-12)
                assert np.max(abs(a["x"].sum(-1)-1))<1e-10
                valid=a["violation"]<=1e-6
                assert np.array_equal(df.served,field("violation",-1)<=1e-6)
                assert np.array_equal(df.held,valid.all(1).reshape(4,5,8).transpose(0,2,1).flatten())
                p0=df.power.to_numpy()/df.p0.to_numpy()
                g=-df.weight*np.log(p0)-(1-df.weight)*(df.potential-df.u0)/10
                np.testing.assert_allclose(g,df.gain,atol=1.e-12)
                if not df.guard.iloc[0] and df.n.iloc[0]==24:
                    for side,v in enumerate(r["star"]):
                        for name,axis in v["axis"].items():
                            sign=1-2*side
                            stars.append(dict(arm=df.arm.iloc[0],seed=df.seed.iloc[0],side=side,name=name,
                                p=axis[0],u=axis[1],pc=int(sign*axis[0]<-1.e-8),uc=int(sign*axis[1]>1.e-8)))
            else:
                for name,z in r["ledger"].items():
                    q=df[(df.arm==name[:-1])&(df.seed==int(name[-1]))]
                    np.testing.assert_allclose(q.cost,a[name+"/j"][-1])
                    assert np.array_equal(q["last"],a[name+"/m"][-1]>=0)
                    assert z["responses"][:2]==[60*len(q),30*len(q)]
            dfs.append(df)
    if stars:
        pd.DataFrame(stars).to_csv(OUT/"star.csv",index=False)
    return pd.concat(dfs,ignore_index=True)


def endpoints(d):
    keys=["arm","graph","seed","n","guard"]
    z=d[d.weight==1].merge(d[d.weight==0],on=keys,suffixes=("_P","_U"),validate="one_to_one")
    assert len(z)==768
    for name in ("s_tv","p_tv","y_tv","p_adv","u_adv","equal_mass","p0","u0"):
        np.testing.assert_array_equal(z[name+"_P"],z[name+"_U"])
    z["same_mass"]=(z.p_adv_P>1.e-8)&(z.u_adv_P>1.e-8)
    z["first_safe"]=z.same_mass&z.okp_P&z.oku_P
    z["t15_spec"]=(z.power_P<z.power_U-1.e-8*z.p0_P)&(z.potential_U<z.potential_P-1.e-7)
    z["joint"]=(z.gain_P>1e-8)&(z.gain_U>1e-8)&z.served_P.eq(1)&z.served_U.eq(1)
    z["service"]=z.served_P*z.served_U
    z["kept"]=z.held_P*z.held_U
    z["retained_spec"]=z.t15_spec&z.joint
    z["p_rel"]=100*(z.power_P/z.p0_P-1)
    z["u_rel"]=z.potential_U-z.u0_U
    z["gap"]=z.area_P+z.area_U
    z.to_csv(OUT/"endpoints.csv",index=False)
    for name,group in (("summary",["arm","guard"]),("by_seed",["arm","guard","seed"]),("scale",["arm","guard","n"])):
        table=z.groupby(group).agg(count=("seed","size"),s=("s_tv_P","mean"),p=("p_tv_P","mean"),
                y=("y_tv_P","mean"),equal=("same_mass","sum"),safe=("first_safe","sum"),
                specific=("t15_spec","sum"),paired=("joint","sum"),end=("service","sum"),
                held=("kept","sum"),joint_specific=("retained_spec","sum"),power=("p_rel","mean"),
                temp=("u_rel","mean"),gap=("gap","sum"))
        table.to_csv(OUT/f"{name}.csv")
        if name=="summary":
            print(table.round(4).to_string())
    records=[]
    for guard,p in z.groupby("guard"):
        keys=["graph","seed","n"]
        for ref in ("late","parent"):
            t=p[p.arm=="early"].merge(p[p.arm==ref],on=keys,validate="one_to_one")
            t["group"]=t.n
            for k in ("first_safe","retained_spec","joint","kept","t15_spec","power_P","potential_U"):
                eligible=np.ones(len(t),dtype=bool)
                if k=="power_P":
                    eligible=(t.served_P_x*t.served_P_y).astype(bool)
                    stat=100*np.expm1(boot(t,np.log(t.power_P_x/t.power_P_y),eligible))
                elif k=="potential_U":
                    eligible=(t.served_U_x*t.served_U_y).astype(bool)
                    stat=boot(t,t.potential_U_x-t.potential_U_y,eligible)
                else:
                    stat=100*boot(t,t[k+"_x"].astype(float)-t[k+"_y"].astype(float))
                records.append(dict(guard=guard,ref=ref,key=k,n=int(eligible.sum()),value=stat[0],lo=stat[1],hi=stat[2]))
    pd.DataFrame(records).to_csv(OUT/"paired.csv",index=False)


def blend(d):
    # A matched endpoint's physical path can be scored under a different functional.
    keys=["arm","graph","seed","n","guard"]
    p=d[(d.weight>0)&(d.weight<1)].copy()
    for v,name in ((0,"u"),(1,"p")):
        cols=["power","potential","served"]
        p=p.merge(d[d.weight==v][keys+cols].rename(columns={k:k+name for k in cols}),on=keys,validate="many_to_one")
        p[name]=-(p.weight*np.log(p["power"+name]/p.p0)+(1-p.weight)*(p["potential"+name]-p.u0)/10)
    p["all_ok"]=(p.servedp*p.servedu*p.served).eq(1)
    p["beat_both"]=p.all_ok&(p.gain>p[["p","u"]].max(axis=1)+1e-8)
    p["improved"]=p.served.eq(1)&(p.gain>1e-8)
    p["relative"]=(p.gain-p[["p","u"]].max(axis=1)).where(p.all_ok)
    p.to_csv(OUT/"blend_paths.csv",index=False)
    r=p.groupby(["arm","guard","weight"]).agg(n=("graph","size"),ok=("served","sum"),wins=("improved","sum"),
           common=("all_ok","sum"),both=("beat_both","sum"),gain=("gain","mean"),relative=("relative","mean"))
    r.to_csv(OUT/"blend.csv")


def transfer(d):
    d["group"]=d.family+"_"+d.label.str.split("_").str[0]
    d.loc[d.family=="heat","group"]="thermal"
    d.to_csv(OUT/"transfer_paths.csv",index=False)
    t=d.groupby(["group","arm"]).agg(count=("seed","size"),win=("win","sum"),served=("last","sum"),
                    held=("held","sum"),gain=("gain","mean"),travel=("tv","mean"))
    print(t.round(4).to_string())
    t.to_csv(OUT/"transfer.csv")
    rows=[]
    for family,b in d.groupby("group"):
        sub=b[b.arm=="early"].merge(b[b.arm=="late"],on=["file","graph","seed"],validate="one_to_one")
        sub["group"]=sub.n_x
        common=sub.last_x.eq(1)&sub.last_y.eq(1)
        cost=boot(sub,sub.cost_x-sub.cost_y,common) if family=="thermal" else (
                100*np.expm1(boot(sub,np.log(sub.cost_x/sub.cost_y),common)))
        gained=(sub.last_x>sub.last_y)
        lost=(sub.last_y>sub.last_x)
        joint=100*boot(sub,sub.last_x-sub.last_y)
        rows.append(dict(domain=family,n=len(sub),common=common.sum(),gained=gained.sum(),lost=lost.sum(),
                         served=joint[0],lo=joint[1],hi=joint[2],cost=cost[0],cost_lo=cost[1],cost_hi=cost[2]))
    pd.DataFrame(rows).to_csv(OUT/"transfer_effects.csv",index=False)


def distance(d):
    assert sha(ROOT/"travel.csv")=="c1c70da0567593b8e079e343de3854de61119928793258b6ae8ba50a357ccb94"
    assert sha(ROOT/"track.csv")=="2d83be0df4855a10143a2a18caf3f9e4de101243a026b158657b2835d85fa7c7"
    travel=pd.read_csv(ROOT/"travel.csv")
    track=pd.read_csv(ROOT/"track.csv")
    ids=["arm","graph","seed","n","guard","t"]
    q=track[track.w==1].merge(track[track.w==0],on=ids,validate="one_to_one")
    q=q.merge(q.loc[q.t==0,ids[:-1]+["p_x"]].rename(columns={"p_x":"p0"}),
              on=ids[:-1],validate="many_to_one")
    q["valid"]=q.gap_x.le(1e-6)&q.gap_y.le(1e-6)
    q["specific"]=q.valid&(q.p_y-q.p_x>1e-8*q.p0)&(q.u_x-q.u_y>1e-7)
    q["p_dominates"]=q.valid&(q.p_y-q.p_x>1e-8*q.p0)&(q.u_y-q.u_x>1e-7)
    q["u_dominates"]=q.valid&(q.p_x-q.p_y>1e-8*q.p0)&(q.u_x-q.u_y>1e-7)
    q.groupby(["arm","t"]).agg(n=("graph","size"),valid=("valid","sum"),specific=("specific","sum"),
           p_dominates=("p_dominates","sum"),u_dominates=("u_dominates","sum"),
           tvp=("tv_x","mean"),tvu=("tv_y","mean")).to_csv(OUT/"time.csv")
    track[track.gap>1.e-6].groupby(["arm","graph","guard","seed","w"]).agg(
            onset=("t","min"),last=("t","max"),peak=("gap","max"),area=("gap","sum")).to_csv(OUT/"failures.csv")
    rows=[]
    for k,g in travel.groupby("kind"):
        g=g.copy()
        g["group"]=g.n
        common=g.a_ok.eq(1)&g.b_ok.eq(1)
        c=g[common]
        pp=100*np.expm1(boot(g,np.log(g.a_p/g.b_p),common))
        uu=boot(g,g.a_u-g.b_u,common)
        rows.append(dict(kind=k,n=len(g),both=len(c),p=pp[0],p_lo=pp[1],p_hi=pp[2],
                    u=uu[0],u_lo=uu[1],u_hi=uu[2],a_at=c.a_at.mean(),b_at=c.b_at.mean(),
                    a_cheaper=(c.a_p<c.b_p-1e-6).sum(),b_cooler=(c.b_u<c.a_u-1e-7).sum(),
                    specialized=((c.a_p<c.b_p-1e-6)&(c.b_u<c.a_u-1e-7)).sum()))
    pd.DataFrame(rows).to_csv(OUT/"distance.csv",index=False)
    keys=["arm","guard","seed","graph"]
    rows=[]
    for key,g in d.groupby(keys):
        g=g.sort_values("weight")
        assert g.weight.tolist()==[0.,.25,.5,.75,1.]
        valid=g.served.to_numpy(bool)
        power=np.log(g.power.to_numpy()/g.p0.to_numpy())
        temp=(g.potential.to_numpy()-g.u0.to_numpy())/10
        w=g.weight.to_numpy()[:,None]
        all_values=w*power+(1-w)*temp
        regret=np.full(5,np.nan)
        if valid.any():
            regret[valid]=np.diag(all_values)[valid]-all_values[:,valid].min(1)[valid]
        good=(np.diff(power)<=1e-8)&(np.diff(temp)>=-1e-8)
        rows.append(dict(**dict(zip(keys,key)),all_valid=valid.all(),monotone=good.all(),
                         nontrivial=good.all() and power[0]-power[-1]>1e-4 and temp[-1]-temp[0]>1e-4,
                         interior_gap=regret[1:-1].mean(),matches=(regret[1:-1]<1.e-8).sum()))
    result=pd.DataFrame(rows)
    result.to_csv(OUT/"consistency.csv",index=False)
    print(result[result.all_valid].groupby("arm").agg(n=("graph","size"),mono=("monotone","sum"),
               active=("nontrivial","sum"),regret=("interior_gap","mean"),match=("matches","sum")))


def axes():
    file=ROOT/"axes.csv"
    assert sha(file)=="b04979545f866afc8ce5a16972e92df20fb6840b7ab01ff7d035a84609b78b6b"
    d=pd.read_csv(file)
    assert len(d)==6144 and d.fd.max()<1.e-6
    d["share"]=d["count"]/d.available
    columns=["share","reversed","dual","energy","source"]
    summary=d.groupby(["relation","level","arm"])[columns].mean()
    summary.to_csv(OUT/"axes.csv")
    d.groupby(["relation","level","arm","guard","seed"])[columns].mean().to_csv(OUT/"axes_seeds.csv")
    intervals=[]
    for label,df in d[d.level.eq("y")].groupby("relation"):
        pairs=df.pivot(index=["n","graph","guard","seed"],columns="arm",values="dual").reset_index()
        pairs["group"]=pairs.n
        stat=100*boot(pairs,pairs.early-pairs.late)
        intervals.append(dict(relation=label,delta=stat[0],lo=stat[1],hi=stat[2]))
    pd.DataFrame(intervals).to_csv(OUT/"axes_paired.csv",index=False)


if __name__=="__main__":
    verify()
    OUT.mkdir(exist_ok=True)
    d=packets("paired")
    d.to_csv(OUT/"paths.csv",index=False)
    endpoints(d)
    blend(d)
    axes()
    distance(d)
    transfer(packets("transfer"))
