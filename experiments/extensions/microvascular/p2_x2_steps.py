"""Single-step audit on P2-G states; never advances alternative candidates."""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import json
import numpy as np

from p2_x2_stats import ROOT,PREV,DEST,NEW,EVENTS,TEST,TOL,read,sha,table,manifest,pct,med

MATCHES=(("r","rq"),("ha","ra"),("ra","aq"),("ha","aq"),("aq","soft"))
PROBES=(("r","rq"),("h","ha"),("r","ra"),("ha","ra"),("ra","aq"),("rq","aq"),("ha","aq"),
        ("aq","soft"),("r","aq"),("a","xq"),("rq","xq"),("r","soft"),("f","ha"))


def get_rows(new,prev,gate,side,meta):
    def take(key):
        return new[side+"_same_"+key]
    current=lambda k:gate[side+"_"+k]
    label=meta["split"]
    event=label in EVENTS
    target=new[side+"_ha_tgt"]
    qmin=new[side+"_qmin"]
    scale=np.maximum(qmin,.1)
    x=current("x")[:-1]
    def fail(q):
        return (qmin-abs(q)>TOL)&target
    def worst(q):
        return np.where(target,(abs(q)-qmin)/scale,np.inf).min(2)
    gap=current("cap_deficit").max(2)
    served=gap<=TOL
    first=np.where(served.any(0),served.argmax(0),16)
    q0=current("Q")[:-1]
    for k in ("ha","ra","aq","soft"):
        np.testing.assert_allclose(take("theta")[0],new[side+"_"+k+"_theta"][0],atol=1.e-12,rtol=0)
    np.testing.assert_allclose(take("m0"),worst(q0),atol=1.e-11)
    xv,qv,pv={},{},{}
    for op in ("f","s","h","r","a",*NEW,*(() if not event else ("xq",))):
        source=new if op in NEW or op=="xq" else prev
        key=side+("_offline_" if op=="xq" else "_same_")+op+"_"
        xv[op],qv[op],pv[op]=(source[key+col] for col in ("x","q","p"))
    for left,right in MATCHES:
        w=left+"_"+right
        mask=take(w+"_first")
        for op,bigger in ((left,mask),(right,~mask)):
            for data,col in ((xv,"x"),(qv,"q"),(pv,"p")):
                use=bigger if col=="p" else bigger[:,:,None]
                data[w+"_"+op]=np.where(use,take(w+"_"+col),data[op])
    def tv(a,b):
        return .5*abs(a-b).sum(-1)
    for left,right in MATCHES:
        w=left+"_"+right+"_"
        np.testing.assert_allclose(tv(x,xv[w+left]),tv(x,xv[w+right]),rtol=1.e-9,atol=2.e-12)
    for k in (*NEW,*(("xq",) if event else ())):
        theta=.5 if k in ("rq","xq") else take("theta")
        d=tv(xv["f"],xv["s"])
        np.testing.assert_allclose(tv(xv[k],xv["s"]),theta*d,atol=3.e-12,rtol=0)
        np.testing.assert_allclose(tv(xv[k],xv["f"]),(1-theta)*d,atol=3.e-12,rtol=0)
    critical=prev[side+"_same_a_target"]
    np.testing.assert_array_equal(critical,(((abs(qv["f"])-qmin)/scale)<=worst(qv["f"])[...,None]+1.e-12)&target)
    pieces={k:take(k) for k in ("theta","rho","m0","ms","mf","dist","B","room","neff","soft_offset","soft_dist")}
    pieces.update(members=take("members").sum(-1),covered=(take("members")&critical).any(2),
              actual_f=worst(qv["f"]),actual_s=worst(qv["s"]),bad0=fail(q0).any(2),
              actual_min=worst(q0),orig_harm=fail(qv["f"]).any(2))
    if event:
        pieces.update(neff_x=new[side+"_offline_neff"],members_x=new[side+"_offline_members"].sum(-1))
    for op,q in qv.items():
        unavailable=fail(q)
        physical=~unavailable.any(2)
        hgood=~fail(qv["h"]).any(2)
        assert np.isfinite(q).all() and np.isfinite(pv[op]).all() and (pv[op]>0).all()
        r=dict(ok=physical,power=pv[op],move=tv(xv[op],x),target=~(unavailable&critical).any(2),
              new=(unavailable&~fail(q0)).any(2),n_harm=(unavailable&~fail(q0)).sum(2),
              moved_harm=(unavailable&~critical&~fail(qv["h"])).any(2),
              h_lost=hgood&~physical)
        if op in ("rq","aq","soft","xq"):
            control={"rq":"r","aq":"ra","soft":"aq","xq":"a"}[op]
            r["new_control"]=(unavailable&~fail(qv[control])).any(2)
            r["removed_control"]=(~unavailable&fail(qv[control])).any(2)
        pieces.update({op+"_"+k:v for k,v in r.items()})
    for t in range(15):
        for j,graph in enumerate(meta["keys"]):
            mark=("acute" if t<first[j] else "fresh" if t==first[j] else
                 "relapse" if not served[t,j] else "later") if event else "intact"
            yield dict(policy=meta["policy"],seed=meta["seed"],split=label,index=j,graph=graph,side=side,t=t,
                       stage=mark,**{k:float(v[t,j]) for k,v in pieces.items()})


def load_rows():
    src,prior=manifest()
    out=[]
    for f,h in src["files"].items():
        path=ROOT/"runs"/f
        prev=PREV/"runs"/f
        gate=PREV.parent/"micro_gate_20261215"/"scores"/f
        assert sha(path)==h and sha(prev)==prior["files"][f]
        with np.load(path) as z,np.load(prev) as alt,np.load(gate) as d:
            meta=json.loads(str(z["meta"]))
            if meta["split"] not in (*TEST,*EVENTS):
                continue
            assert meta["gate"]==sha(gate)
            for side in (("D",) if meta["split"] in EVENTS else ("D","N","M")):
                def packet(data,tags):
                    return {k:data[k] for k in data.files if any(k.startswith(side+"_"+tag) for tag in tags)}
                out.extend(get_rows(packet(z,("same_","offline_","qmin","ha_tgt","ha_theta","aq_theta","ra_theta","soft_theta")),
                    packet(alt,("same_",)),packet(d,("x","Q","cap_deficit")),side,meta))
    assert len(out)==11940
    return out


@lru_cache(None)
def resample(n):
    return np.random.default_rng(1214).multinomial(n,np.full(n,1./n),size=5000)


def estimate(delta,idx):
    w=resample(idx.max()+1)
    v=(w@np.bincount(idx,weights=delta))/(w@np.bincount(idx))
    return 100*float(np.mean(delta)),*map(float,100*np.quantile(v,[.025,.975]))


def compare_steps(rows,meta):
    vals={k:np.array([r[k] for r in rows]) for k in rows[0] if k not in
          ("policy","seed","graph","index","side","split","stage")}
    names,idx=np.unique([r["graph"] for r in rows],return_inverse=True)
    out=dict(**meta,n=len(rows),graphs=len(names))
    for col in ("theta","rho","B","room","dist","m0","ms","mf","neff","members",
                "neff_x","members_x","soft_offset","soft_dist"):
        if col in vals:
            out[col]=float(vals[col].mean())
    for col,b in (("near_f",vals["theta"]>=.95),("near_s",vals["theta"]<=.05),
                  ("covered",vals["covered"]),("usable",vals["room"]>1.e-12)):
        out[col]=int(b.sum())
    def ok(op):
        return vals[op+"_ok"]>0
    for k in vals:
        if k.endswith("_ok"):
            op=k[:-3]
            out[k]=int(ok(op).sum())
            for col in ("target","new","n_harm","moved_harm","h_lost","new_control","removed_control"):
                if op+"_"+col in vals:
                    out[op+"_"+col]=int(vals[op+"_"+col].sum())
            out[op+"_move"]=float(vals[op+"_move"].mean())
    for a,b in PROBES:
        if b+"_ok" not in vals:
            continue
        for same in (False,True) if (a,b) in MATCHES else (False,):
            key=a+"_"+b
            left,right=(key+"_"+a,key+"_"+b) if same else (a,b)
            x,y=ok(left),ok(right)
            delta,lo,hi=estimate(y.astype(float)-x,idx)
            q=vals[right+"_power"][x&y]/vals[left+"_power"][x&y]
            rec=dict(delta=delta,lo=lo,hi=hi,gain=int((y&~x).sum()),lost=int((x&~y).sum()),
                     power=pct(q),common=int((x&y).sum()))
            out.update({key+("_tv_" if same else "_")+z:v for z,v in rec.items()})
    for group,flag in (("only_s",~ok("f")&ok("s")),("only_f",ok("f")&~ok("s")),
                       ("rq_lose",ok("rq")&~ok("aq")),("aq_gain",~ok("rq")&ok("aq"))):
        x=vals["theta"][flag]
        first=np.minimum(vals["m0"],vals["mf"])[flag]>=.02
        second=(vals["ms"]<=vals["mf"])[flag]
        r=dict(n=int(flag.sum()),theta=med(x),below=int((x<.5).sum()),
               above=int((x>.5).sum()),wide=int(first.sum()),prefer_f=int((~first&second).sum()),
               remainder=int((~first&~second&(x>=.5)).sum()))
        out.update({group+"_"+k:v for k,v in r.items()})
    return out


def uniform_table(name,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    table(name+".csv",[{k:r.get(k) for k in keys} for r in rows])


def main():
    rows=load_rows()
    uniform_table("same",rows)
    groups=defaultdict(list)
    for row in rows:
        side="events" if row["split"] in EVENTS else row["side"]
        tags=[(side,"all"),(side,"broken" if row["bad0"] else "served")]
        if not row["bad0"] and row["orig_harm"]:
            tags.append((side,"lost"))
        if row["t"]==0:
            tags.append((side,"first"))
        if side=="events":
            tags.append((side,row["stage"]))
        elif side in ("D","N") and not row["bad0"] and row["t"]>=8 and row["m0"]<=.02:
            tags.append(("DN","late"))
        for label,phase in tags:
            for s in (row["seed"],"all"):
                groups[row["policy"],label,phase,s].append(row)
    block=[compare_steps(v,dict(policy=pol,side=side,phase=phase,seed=s))
                 for (pol,side,phase,s),v in groups.items()]
    uniform_table("states",block)
    old=read(PREV/"release/GENFP_MICRO_EXCHANGE_2026-12-15_CHECK.json")["phase"]
    stats={}
    for rec in block:
        label,phase=rec["side"],rec["phase"]
        key=f"{rec['policy']}/{label}/{phase}/{rec['seed']}"
        stats[key]=rec
        ref=key.replace("/events/","/event/")
        if ref in old:
            test=old[ref]
            assert test["n"]==rec["n"]
            for op in "fhsra":
                assert test[op+"_served"]==rec[op+"_ok"]
        if rec["policy"]=="damage_gated" and rec["seed"]=="all" and label=="events":
            print(phase,rec["n"],*[rec[k+"_ok"] for k in ("f","r","rq","ha","ra","aq","soft","a","xq")])
    with (DEST/"summary.json").open("x",encoding="utf8") as f:
        json.dump(dict(code=sha(Path(__file__)),source=sha(ROOT/"finished.json"),
                  stats=stats,files={k.name:sha(k) for k in DEST.glob("*.csv")}),f,allow_nan=False,indent=1)


if __name__=="__main__":
    main()
