"""Aggregate the locked P2-X panels with no additional hydraulic or neural computation."""
from collections import defaultdict
import json
import sys
from pathlib import Path
import numpy as np
from p2_results import ROOT,DEST,read,sha,row,extract,table,aggregate,compare,TOL,TEST,EVENTS,STATIC,pct,med

GATE=Path(sys.argv[3]).resolve()
POLS=("gated","damage_gated")
OPS={"f":"original","s":"shared","h":"half","r":"sparse","a":"exact"}
CMP=(("f","s"),("f","h"),("f","r"),("f","a"),("h","r"),("h","a"),("r","a"),("s","h"))


def check():
    data=read(ROOT/"finished.json")
    manifest=read(GATE/"synthetic.json")
    assert sha(ROOT/"finished.json")=="fde3eda76010330b560bc95cacd432a03eb868c96cce8fb8c0daf2ad3b80bb14"
    assert len(data["files"])==20
    sig=data["stamp"]["tests"]["signature"]
    for k,h in sig["previous"].items():
        assert sha(GATE/k)==h
    for dev,h in zip(("cpu","cuda"),data["stamp"]["tests"]["tests"],strict=True):
        assert sha(ROOT/("gate_"+dev+".json"))==h
    for tag,name in (("exchange","p2_x_exchange.py"),("code","p2_x_core.py"),
                     ("protocol","GENFP_MICRO_EXCHANGE_2026-12-15.md")):
        assert sha(ROOT/name)==sig[tag]
    assert sha(ROOT/"p2_x_run.py")==data["stamp"]["run"]
    return data,manifest


def same_steps(z,d,side,info):
    tag=side+"_same_"
    get=lambda k:z[tag+k]
    take=lambda k:d[side+"_"+k]
    valid=z[side+"_valid"]
    tgt=z[side+"_tgt"]
    qmin=z[side+"_qmin"]
    scale=np.maximum(qmin,.1)
    x=take("x")[:-1]
    current=take("cap_deficit").max(-1)
    ok=current<=TOL
    first=np.where(ok.any(0),ok.argmax(0),16)
    at=get("a_target")
    rt=get("r_target")
    def margin(q):
        return (abs(q)-qmin)/scale
    def missed(q):
        return tgt&((qmin-abs(q))>TOL)
    def maximum(q):
        return np.maximum(0.,(qmin-abs(q))*tgt).max(-1)
    def vol(x,y):
        return abs(x-y).sum(-1)*.5
    def select(v):
        return (v*at).sum(-1)/at.sum(-1)
    def low(q):
        return np.where(tgt,margin(q),np.inf).min(-1)
    def worst(q):
        return tgt&(margin(q)<=low(q)[...,None]+1.e-12)
    np.testing.assert_array_equal(tgt,take("tgt"))
    np.testing.assert_allclose(get("f_q"),take("Q")[1:],rtol=1.e-10,atol=1.e-10)
    np.testing.assert_allclose(get("s_p"),take("off_power"),rtol=1.e-10,atol=1.e-10)
    np.testing.assert_allclose(maximum(get("s_q")),take("off_gap"),rtol=1.e-10,atol=1.e-10)
    np.testing.assert_array_equal(at,worst(get("f_q")))
    np.testing.assert_array_equal(rt,worst(get("r_qf")))
    np.testing.assert_allclose((get("a_direct")+get("a_network")),get("f_q")-get("s_q"),
                               rtol=1.e-9,atol=1.e-9)
    np.testing.assert_allclose(get("a_credit").sum(-1),select(margin(get("f_q"))-margin(get("s_q"))),
                               rtol=1.e-8,atol=1.e-8)
    xv,qv,pv=({a:get(a+"_"+col) for a in "fshrab"} for col in ("x","q","p"))
    def leg(v,col,k):
        flag=get(k+"_first_larger")
        value=get(k+"_"+col)
        for h,who in enumerate(k):
            use=flag if h==0 else ~flag
            v[k+who]=np.where(use if col=="p" else use[...,None],value,v[who])
    for k in ("fs","rh","ah"):
        for v,col in ((xv,"x"),(qv,"q"),(pv,"p")):
            leg(v,col,k)
        np.testing.assert_allclose(vol(xv[k+k[0]],x),vol(xv[k+k[1]],x),rtol=1.e-9,atol=1.e-12)
    exchange=vol(xv["s"],xv["f"])
    np.testing.assert_allclose(xv["a"]+xv["b"],xv["s"]+xv["f"],rtol=1.e-9,atol=1.e-12)
    for arm in "hrab":
        for endpoint in "sf":
            np.testing.assert_allclose(vol(xv[arm],xv[endpoint]),exchange/2,rtol=1.e-9,atol=2.e-12)
    actual=missed(qv["f"])
    hfail=missed(qv["h"])
    tm=low(take("Q")[:-1])
    fields=dict(p0=np.broadcast_to(take("power")[0],tm.shape),cur_power=take("power")[:-1],
         ok=ok[:-1],min_margin=tm,exchange=exchange,hit=(at&rt).any(-1),
         local_hit=(at&worst(get("r_local_f"))).any(-1),local_harm=maximum(get("r_local_f"))>TOL,
         sparse_harm=maximum(get("r_qf"))>TOL,local_s_harm=maximum(get("r_local_s"))>TOL,
         sparse_s_harm=maximum(get("r_qs"))>TOL,truth_risk=actual.any(-1),
         a_gain=get("a_gain"),r_gain=get("r_gain"),a_delta=get("a_delta"),r_delta=get("r_delta"),
         a_res=get("a_residual"),r_res=get("r_residual"),
         own_credit=(get("a_credit")*at).sum(-1),
         target_flow=select(abs(qv["f"])),target_flow_s=select(abs(qv["s"])),
         direct_flow=select(abs(qv["s"]+get("a_direct"))-abs(qv["s"])),
         network_flow=select(abs(qv["f"])-abs(qv["s"]+get("a_direct"))),
         r_directed=vol(xv["r"],xv["h"]),a_directed=vol(xv["a"],xv["h"]))
    for arm in qv:
        q=qv[arm]
        fail=missed(q)
        assert np.isfinite(q).all() and np.isfinite(xv[arm]).all() and np.isfinite(pv[arm]).all()
        np.testing.assert_allclose(xv[arm].sum(-1),1.,atol=1.e-10,rtol=0)
        assert not (xv[arm]*(~valid)).any()
        fields.update({arm+"_"+k:v for k,v in dict(p=pv[arm],move=vol(xv[arm],x),
           gap=maximum(q),target=select(margin(q)),hit_ok=~(fail&at).any(-1),
           other=(fail&~at).any(-1),new_other=(fail&~at&~hfail).any(-1),
           any_new=(fail&~missed(take("Q")[:-1])).any(-1)).items()})
    output=[]
    for t in range(15):
        for j,graph in enumerate(info["keys"]):
            isevent=info["split"] in EVENTS
            output.append(dict(policy=info["arm"],seed=info["seed"],split=info["split"],index=j,
              graph=graph,side=side,t=t,first=int(first[j]),
              acute=int(isevent and t<first[j]),fresh=int(isevent and t==first[j]),
              relapse=int(isevent and t>first[j] and not ok[t,j]),
              late=int(t>=8 and ok[t,j] and tm[t,j]<=.02),
              **{k:float(v[t,j]) for k,v in fields.items()}))
    return output


def collect():
    receipt,manifest=check()
    paths,pairs,steps,same,clock=[],[],[],[],[]
    for name,h in receipt["files"].items():
        path=ROOT/"runs"/name
        prior=GATE/"scores"/name
        assert sha(path)==h and sha(prior)==manifest["files"][name]
        with np.load(path) as f, np.load(prior) as before:
            meta=json.loads(str(f["meta"]))
            pinfo=json.loads(str(before["meta"]))
            assert meta["input"]==manifest["files"][name] and meta["stamp"]==receipt["stamp"]
            assert meta["keys"]==pinfo["keys"] and meta["state"]==pinfo["state"]
            assert meta["arm"]==pinfo["label"] and meta["seed"]==pinfo["seed"]
            d={k:before[k] for k in before.files if k.endswith(("_power","_x","_Q","_cap_deficit","_obj","_tgt","_off_gap"))}
            z=dict(f)
        split=meta["split"]
        a,s=meta["arm"],meta["seed"]
        sides=("D",) if split in EVENTS else ("D","N","M")
        for side in sides:
            if split!="equal_pressure_24":
                same.extend(same_steps(z,d,side,meta))
            for label,meas in meta[side].items():
                clock.append(dict(policy=a,seed=s,split=split,side=side,method=label,
                    n=len(meta["keys"]),seconds=meas["seconds"],**meas["systems"]))
        for act,op in OPS.items():
            pack=d if act=="f" else {k.replace("_"+op+"_","_",1):v for k,v in z.items() if "_"+op+"_" in k}
            for j,graph in enumerate(meta["keys"]):
                key=dict(policy=a,arm=act,seed=s,split=split,index=j,graph=graph)
                rec={}
                for side in sides:
                    rec[side]=row(dict(**key,side=side),extract(pack,side,j),steps)
                    paths.append(rec[side])
                if len(sides)>1:
                    d1,n1=rec["D"],rec["N"]
                    u,v=(pack[side+"_x"][1,j]-pack[side+"_x"][0,j] for side in ("D","N"))
                    pairs.append(dict(**key,reverse=int(u@v<0),own1=d1["win1"]*n1["win1"],own15=d1["win"]*n1["win"],
                             both1=d1["t1"]*n1["t1"],both15=d1["ok"]*n1["ok"],
                             bothheld=d1["held"]*n1["held"],p0=d1["p0"]))
    assert len(paths)==(64*3+79)*4*5 and len(steps)==len(paths)*16
    assert len(pairs)==64*4*5 and len(same)==11940
    out={}
    for k,block in (("paths",paths),("steps",steps),("pairs",pairs),("same",same),("costs",clock)):
        table(k+".csv",block)
    for method in ("shared","half","sparse","exact","same"):
        scoped=[v for v in clock if v["method"]==method]
        out[method]={k:sum(v[k] for v in scoped) for k in ("n","seconds","equilibria","adjoints","all_systems")}
        assert out[method]["all_systems"]==dict(shared=16*1084,half=16*1084,sparse=16*1084,
            exact=61*1084,same=11940*9)[method]
    return paths,pairs,steps,same,out


def comparisons(rows,paired=False):
    groups=defaultdict(list)
    for r in rows:
        groups[r["arm"]].append(r)
    data={}
    for a,b in CMP:
        if not paired:
            data[a+b]=compare(groups[a],groups[b])
            aa={(u["graph"],u["index"],u["seed"]):u for u in groups[a]}
            bb={(u["graph"],u["index"],u["seed"]):u for u in groups[b]}
            for key in ("held","ok"):
                keys=[k for k in aa if aa[k][key] and bb[k][key]]
                depth={c:pct([d[k]["power"]/d[k]["p0"] for k in keys]) for c,d in ((a,aa),(b,bb))}
                data[a+b][key+"_depth"]=dict(n=len(keys),graphs=len({k[0] for k in keys}),
                    delta=pct([bb[k]["power"]/aa[k]["power"] for k in keys]),**depth)
        else:
            data[a+b]=compare(groups[a],groups[b],True)
    return data


def closed_summary(paths,pairs,steps):
    out={}
    paired={}
    public=[]
    for policy in POLS:
        subsets={"main":TEST,"events":EVENTS,**{v:(v,) for v in (*STATIC,*EVENTS)}}
        for label,splits in subsets.items():
            for side in ("pair","D","N","M"):
                block=[r for r in (pairs if side=="pair" else paths) if r["policy"]==policy
                    and r["split"] in splits and (side=="pair" or r["side"]==side)]
                if not block:
                    continue
                tag=f"{policy}/{label}/{side}"
                if label in ("main","events"):
                    paired[tag]=comparisons(block,side=="pair")
                for a in OPS:
                    for seed in ("all",0,1):
                        b=[r for r in block if r["arm"]==a and (seed=="all" or r["seed"]==seed)]
                        if side=="pair":
                            record={k:sum(v[k] for v in b) for k in ("own1","own15","both1","both15","bothheld","reverse")}
                            record.update(n=len(b),topologies=len({r["graph"] for r in b}))
                            field="own15"
                        else:
                            record=aggregate(b)
                            field="ok"
                        if seed=="all":
                            keys=defaultdict(list)
                            for r in b:
                                keys[r["split"],r["index"]].append(r[field])
                            assert all(len(v)==2 for v in keys.values())
                            record["bothseeds"]=sum(all(v) for v in keys.values())
                        rec=dict(policy=policy,split=label,side=side,action=a,seed=seed,**record)
                        public.append(rec)
                        out[f"{tag}/{a}/{seed}"]=record
    curves=[]
    for pol in POLS:
        for a in OPS:
            group=[z for z in steps if z["policy"]==pol and z["arm"]==a and z["split"] in (*TEST,*EVENTS)]
            p0={(r["split"],r["index"],r["seed"],r["side"]):r["power"] for r in group if not r["t"]}
            seen=set()
            broken=set()
            for t in range(16):
                entries=[v for v in group if v["t"]==t]
                paired_now=defaultdict(list)
                event=[]
                for r in entries:
                    key=r["split"],r["index"],r["seed"]
                    if r["split"] in EVENTS:
                        event.append(r)
                        if r["ok"]:
                            seen.add(key)
                        elif key in seen:
                            broken.add(key)
                    elif r["side"]!="M":
                        paired_now[key].append(r["ok"] and r["power"]<p0[key+(r["side"],)]*(1.-1.e-8))
                assert len(paired_now)==80 and len(event)==158
                curves.append(dict(policy=pol,action=a,t=t,dual=sum(all(v) for v in paired_now.values()),
                       recovered=sum(r["ok"] for r in event),ever=len(seen),held=len(seen-broken)))
    table("curves.csv",curves)
    keys=list(dict.fromkeys(k for v in public for k in v))
    table("scores.csv",[{k:r.get(k) for k in keys} for r in public])
    return out,paired


if __name__=="__main__":
    paths,pairs,steps,same,costs=collect()
    scores,comparisons_out=closed_summary(paths,pairs,steps)
    for policy in POLS:
        for a in OPS:
            pair=scores[f"{policy}/main/pair/{a}/all"]
            ev=scores[f"{policy}/events/D/{a}/all"]
            mixed=scores[f"{policy}/main/M/{a}/all"]
            print(policy,a,pair["own1"],pair["own15"],ev["ever"],ev["ok"],ev["held"],
                  round(ev["area"],2),mixed["ok"],mixed["win"],flush=True)
    with (DEST/"closed.json").open("x",encoding="utf8") as f:
        json.dump(dict(scores=scores,paired=comparisons_out,costs=costs,script=sha(Path(__file__)),
                     historical=sha(Path(__file__).with_name("p2_results.py")),
                     files={p.name:sha(p) for p in DEST.glob("*.csv")}),f,allow_nan=False,indent=1)
