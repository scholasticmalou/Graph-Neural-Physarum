"""Paired N300 X18 analysis. Checks the original event ledger before inference."""
import csv
import json
from pathlib import Path
import hashlib
from itertools import product, permutations
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
RUN=ROOT/"archive/micro_cross_20261215"
SRC=RUN/"audit"
PRE="GENFP_MICRO_HISTORY_CROSS_2026-12-15"
LAST="GENFP_MICRO_ONE_PRICE_2026-12-15"
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
ARMS=["".join(i) for i in product("RP",repeat=3)]
PAIRS=[i[:2] for i in ARMS[::2]]
OUT=RUN/"report"
OUT.mkdir(exist_ok=True)


def write(name,items):
    with (OUT/(PRE+"_"+name+".csv")).open("w",encoding="utf8",newline="") as fp:
        keys=dict.fromkeys(k for row in items for k in row)
        f=csv.DictWriter(fp,fieldnames=keys,lineterminator="\n")
        f.writeheader()
        f.writerows(items)


def arrays():
    fn=ROOT/"results"/(LAST+"_HISTORY.csv")
    assert sha(fn)=="a2a7595866037914c3a1fa30e22073a9e092dcbfcd1fa1c182cd35901d5265a2"
    with fn.open(encoding="utf8") as fp:
        items=[r for r in csv.DictReader(fp) if r["panel"]=="300" and r["side"]=="event"]
    ix=sorted(items,key=lambda r:(int(r["seed"]),int(r["j"])))
    assert len(ix)==96
    doc=read(SRC/"complete.json")
    lock=doc["lock"]
    assert len(doc["jobs"])==8 and lock["code"]==sha(HERE/"p2_x18_cross.py")
    assert lock["spec"]==sha(ROOT/"experiments/protocols"/(PRE+".md"))
    om=read(SRC/"objects.json")
    assert om["hash"]==sha(SRC/"objects.npz") and om["code"]==sha(HERE/"p2_x18_objects.py")
    data,log={},[]
    for key,digest in doc["jobs"].items():
        meta=SRC/(key+".json")
        info=read(meta)
        assert sha(meta)==digest and info["lock"]==lock and info["hash"]==sha(meta.with_suffix(".npz"))
        hist=key[0]
        seed=int(key[1])
        orig=info["origin"]
        assert om["sources"][key[:2]]==orig["raw"]
        for j,e in enumerate(orig["events"]):
            r=ix[48*seed+j]
            assert r["graph"]==orig["history"][e["graph_idx"]] and str(e["occluded_edge"])==r["occluded"]
            assert (seed,j)==(int(r["seed"]),int(r["j"]))
        entry=info["cost"]
        log.append(dict(job=key,**entry["calls"],**entry["error"],fixes=entry["fixes"],
                        seconds=entry["seconds"],source=orig["raw"],raw=info["raw"]))
        with np.load(meta.with_suffix(".npz")) as z:
            for name in z.files:
                mode,arm,k=name.split("/")
                data.setdefault((hist,mode,arm),{}).setdefault(k,{})[seed]=z[name]
    write("COST",log)
    assert sum(r["equilibria"] for r in log)==19200 and not sum(r["adjoints"] for r in log)
    print("cost",sum(r["seconds"] for r in log),"max errors",
          {k:max(r[k] for r in log) for k in ("point","volume","power","flow","equilibrium","fixes")})
    for arm,d in data.items():
        for k,r in d.items():
            d[k]=np.concatenate([r[0],r[1]],axis=1)
            assert d[k].shape==(5,96)
    s={}
    for h,prefix in (("P","now"),("R","prior")):
        s[h]=np.asarray([list(map(int,r[prefix+"_states"])) for r in ix],bool).T
        ref=data[h,"same",h*3]
        np.testing.assert_array_equal(ref["before"]>=0,s[h][10:15])
        for k in ["margin","move","power","theta","alpha"]:
            np.testing.assert_allclose(ref[k],data[h,"follow",h*3][k],atol=1.e-8,rtol=1.e-8)
        for mode,arms in (("same",ARMS),("follow",ARMS),("equal",PAIRS)):
            for arm in arms:
                a=data[h,mode,arm]
                assert np.array_equal(a["bad"]==0,a["margin"]>=0)
                if mode=="follow":
                    np.testing.assert_allclose(a["before"][1:],a["margin"][:-1],atol=1.e-9)
                    np.testing.assert_allclose(a["margin"][0],data[h,"same",arm]["margin"][0],atol=1.e-9)
                else:
                    np.testing.assert_allclose(a["before"],ref["before"],atol=1.e-9)
                if mode=="equal":
                    np.testing.assert_allclose(a["move"],data[h,"equal","PP"]["move"],rtol=0,atol=3.e-12)
        np.testing.assert_array_equal(ref["margin"]>=0,s[h][11:])
    return ix,s,data


def paired(ids):
    graphs=sorted(set(ids))
    assert len(graphs)==24
    g=np.array([graphs.index(j) for j in ids])
    weights=np.random.default_rng(1214).multinomial(24,[1/24]*24,5000)
    def estimate(value,sel,kind):
        w=np.bincount(g,weights=sel.reshape(-1),minlength=24)
        f=np.bincount(g,weights=(sel*value).reshape(-1),minlength=24)
        num,den=weights@f,weights@w
        if w.sum()==0:return [None]*3
        y=np.r_[f.sum()/w.sum(),num[den>0]/den[den>0]]
        if kind=="power":y=np.expm1(y)
        return 100*np.r_[y[0],np.quantile(y[1:],[.025,.975])]
    return estimate


def contrast(rec,est,base,after,pre,power0,power1):
    val,lo,hi=est(after.astype(float)-base,pre,"delta")
    safe=base&after&pre
    pct,low,high=est(np.log(power1/power0),safe,"power")
    rec.update(n=pre.sum(),prior=(base&pre).sum(),success=(after&pre).sum(),
               gain=(after&~base&pre).sum(),lost=(base&~after&pre).sum(),delta=val,lo=lo,hi=hi,
               common=safe.sum(),power=pct,lower=low,upper=high)

def same(ix,states,data):
    est=paired([r["graph"] for r in ix]*5)
    rows,steps,objects=[],[],[]
    with np.load(SRC/"objects.npz") as obj:
        for h,other in [("P","R"),("R","P")]:
            s=states[h]
            ref=data[h,"same",h*3]
            pre=s[10:15]
            base=s[11:]
            assert pre.sum()==(451 if h=="P" else 453)
            exits=pre&~base
            assert exits.sum()==(13 if h=="P" else 2)
            weights=data[h,"equal",h*2]
            reduced=weights["move"]<ref["move"]-1.e-12
            for mode,arms in (("equal",PAIRS),("same",ARMS)):
                native=weights if mode=="equal" else ref
                for arm in arms:
                    a=data[h,mode,arm]
                    good=a["margin"]>=0
                    for seed in ["all",0,1]:
                        mask=pre if seed=="all" else pre&(np.arange(96)//48==seed)
                        row=dict(host=h,mode=mode,arm=arm,seed=seed,
                            reduced=(mask&reduced).sum(),short_rescues=(mask&reduced&~base&good).sum(),
                            victim_ok=(mask&~base&(a["post_target"]>=0)).sum(),
                            tv=100*a["move"][mask].mean(),bad=(mask&~good).sum(),
                            gain_vs_match=(mask&good&(native["margin"]<0)).sum(),
                            lost_vs_match=(mask&~good&(native["margin"]>=0)).sum())
                        contrast(row,est,base,good,mask,ref["power"],a["power"])
                        rows.append(row)
            objkeys=["target","host_pre","host_post","other_pre","other_post","host_t10","other_t10"]
            objd={k:np.concatenate([obj[f"{h}{seed}/{k}"] for seed in [0,1]],axis=1) for k in objkeys}
            np.testing.assert_allclose(objd["host_post"],ref["margin"],atol=1.e-8)
            np.testing.assert_array_equal(objd["target"],ref["target"])
            for t,i in np.ndindex(5,96):
                entry={k:ix[i][k] for k in ("seed","graph","occluded","j")}
                r=dict(**entry,host=h,t=t+11,before=ref["before"][t,i],post=ref["margin"][t,i],
                       start=int(pre[t,i]),exit=int(exits[t,i]),actual=ref["move"][t,i],common=weights["move"][t,i])
                for mode,arms in (("equal",PAIRS),("same",ARMS)):
                    for k in arms:
                        a=data[h,mode,k]
                        for field in ("margin","post_target","bad","power","move","theta","alpha"):
                            r[k+"_"+field]=a[field][t,i]
                steps.append(r)
                if not exits[t,i]:continue
                o={k:v[t,i] for k,v in objd.items()}
                before=o["other_pre"]-o["host_pre"]
                end=o["other_post"]-o["host_post"]
                past=o["other_t10"]-o["host_t10"]
                objects.append(dict(**entry,host=h,t=t+11,**o,history_gap=before,action_gap=end-before,
                                    gap10=past,subsequent_gap=before-past,total=end,
                                    prior_held10=int(ix[i]["prior_held10"]),now_held10=int(ix[i]["now_held10"]),
                                    other_pre_ok=int(states[other][t+10,i]),other_ok=int(states[other][t+11,i])))
    write("STEP",steps)
    write("EXITS",objects)
    write("SAME",rows)
    for r in rows:
        if r["host"]=="P" and r["seed"]=="all":
            print("P",*(r[k] for k in ("arm","bad","gain","lost","reduced","victim_ok")),
                  round(r["power"],3),round(r["lo"],3),round(r["hi"],3))


def closed(ix,states,data):
    est=paired([r["graph"] for r in ix])
    table,details=[],[]
    def kept(z):
        return z.any(0)&~(z[:-1]&~z[1:]).any(0)
    both=states["P"][10]&states["R"][10]
    continuous=kept(states["P"][:11])&kept(states["R"][:11])
    for h in "PR":
        ref=data[h,"follow",h*3]
        for arm in ARMS:
            a=data[h,"follow",arm]
            ok=a["margin"]>=0
            full=np.concatenate([states[h][:11],ok])
            prefix=np.concatenate([states[h][:11],ref["margin"]>=0])
            for name,mask in (("all",np.ones(96,bool)),("both",both),("continuous",continuous)):
                end=ok[-1]
                prior=prefix[-1]
                stay=kept(full) if name=="all" else ok.all(0)
                old=kept(prefix) if name=="all" else prefix[11:].all(0)
                r=dict(host=h,arm=arm,group=name,end=(end&mask).sum(),prior_end=(prior&mask).sum(),
                       held0=(stay&mask&(np.arange(96)<48)).sum(),held1=(stay&mask&(np.arange(96)>=48)).sum(),
                       moved=100*a["move"][:,mask].sum(0).mean(),
                       exits=(full[10:-1,mask]&~ok[:,mask]).sum())
                contrast(r,est,old,stay,mask,ref["power"][-1],a["power"][-1])
                safe=prior&end&mask
                r["end_power"]=100*np.expm1(np.log(a["power"][-1,safe]/ref["power"][-1,safe]).mean())
                table.append(r)
            for i,row in enumerate(ix):
                entry={k:row[k] for k in ("seed","j","graph","occluded")}
                history="".join(str(int(v)) for v in full[:,i])
                if arm==h*3:assert history==row[("prior" if h=="R" else "now")+"_states"]
                details.append(dict(**entry,host=h,arm=arm,states=history,held=int(kept(full)[i]),
                    both=int(both[i]),continuous=int(continuous[i]),late=int(ok[:,i].all()),
                    end=int(ok[-1,i]),power=a["power"][-1,i],start=a["start"][0,i],
                    worst=a["margin"][:,i].min(),m10=a["before"][0,i],
                    move=a["move"][:,i].sum()))
    write("FOLLOW",table)
    write("DETAIL",details)
    for v in table:
        if v["group"]=="all" or v["arm"] in ("PPP","RRR"):
            print(*(v[k] for k in ("host","arm","group","n","end","success","gain","lost","exits")),
                  round(v["end_power"],3))


def effects(ix,s,data):
    """Within each matched cohort, vary one decision or the incoming history."""
    out=[]
    graph=[r["graph"] for r in ix]
    step_est=paired(graph*5)
    seq_est=paired(graph)
    both=s["R"][10]&s["P"][10]
    kept=both.copy()
    for h in "PR":
        kept&=~(s[h][:10]&~s[h][1:11]).any(0)
    for host in "PR":
        base=data[host,"equal",host*2]
        pre=base["before"]>=0
        match=np.abs(base["move"]-base["actual"])<=1.e-12
        for subset,sel in (("all",pre),("no_shrink",pre&match)):
            for arm in PAIRS:
                a=data[host,"equal",arm]
                row=dict(level="step",group=subset,baseline=host+":"+host*2,new=host+":"+arm)
                contrast(row,step_est,base["margin"]>=0,a["margin"]>=0,sel,base["power"],a["power"])
                out.append(row)
    for subset,sel in (("both",both),("continuous",kept)):
        for a,b in [("P:PPP","P:RRR"),("R:PPP","R:RRR"),("P:PPP","R:PPP"),("P:RRR","R:RRR"),
                    ("P:PPP","P:PRP"),("P:PPP","P:RPP"),("P:PPP","P:PPR"),("P:PPP","P:RRP"),
                    ("R:RRR","R:RPR"),("R:RRR","R:PRR"),("R:RRR","R:RRP"),("R:RRR","R:PPR")]:
            x=data[a[0],"follow",a[2:]]
            y=data[b[0],"follow",b[2:]]
            row=dict(level="sequence",group=subset,baseline=a,new=b)
            contrast(row,seq_est,(x["margin"]>=0).all(0),(y["margin"]>=0).all(0),
                     sel,x["power"][-1],y["power"][-1])
            out.append(row)
    write("EFFECT",out)


def attribution(ix,s,data):
    """Post-hoc order-average across all four frozen substitutions."""
    est=paired([r["graph"] for r in ix])
    result=[]
    def kept(z):
        return z.any(0)&~(z[:-1]&~z[1:]).any(0)
    for scope,mask in (("all",np.ones(96,bool)),("both",s["P"][10]&s["R"][10]),
                       ("continuous",kept(s["P"][:11])&kept(s["R"][:11]))):
        value={}
        for h,arm in product("RP",ARMS):
            late=data[h,"follow",arm]["margin"]>=0
            value[h+arm]=(kept(np.concatenate([s[h][:11],late])) if scope=="all"
                          else late.all(0)).astype(float)
        contribution=np.zeros((24,4,96))
        for j,order in enumerate(permutations(range(4))):
            key="PPPP"
            for k in order:
                new=key[:k]+"R"+key[k+1:]
                contribution[j,k]=value[new]-value[key]
                key=new
        mean=contribution.mean(0)
        np.testing.assert_allclose(mean.sum(0),value["RRRR"]-value["PPPP"],rtol=0,atol=1.e-12)
        for k,name in enumerate(("history","amount","placement","execution")):
            delta,lo,hi=est(mean[k],mask,"delta")
            effects=(contribution[:,k]*mask).sum(1)
            result.append(dict(group=scope,n=mask.sum(),factor=name,average=effects.mean(),
                minimum=effects.min(),maximum=effects.max(),positive=(effects>0).sum(),
                delta=delta,lo=lo,hi=hi))
    write("ORDER",result)


if __name__=="__main__":
    ix,s,data=arrays()
    same(ix,s,data)
    closed(ix,s,data)
    effects(ix,s,data)
    attribution(ix,s,data)
