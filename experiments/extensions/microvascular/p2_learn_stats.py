"""P2-X3 post-seal descriptive analysis with graph-clustered paired contrasts."""
from collections import defaultdict
from pathlib import Path
import json
import sys

import numpy as np

from p2_results import (ROOT, DEST, sha, read, table, row, extract, compare, aggregate,
                        TOL, TEST, STATIC, EVENTS, pct)
from p2_x2_stats import read_rows, cast

ARCH = Path(sys.argv[3]).resolve()
LABELS = {"halfsoft":"sq0", "h":"hl", "sq":"sql"}
OLD = ("f", "s", "h", "r", "rq", "ha", "aq", "soft")
NEW = ("sq0","hl","sql")
PAIRS = (("h","sq0"),("rq","sq0"),("h","hl"),("sq0","sql"),
         ("hl","sql"),("rq","hl"),("rq","sql"),("r","hl"),("r","sql"),("soft","sql"))


def save(name, value):
    with (DEST/name).open("x", encoding="utf8") as fp:
        json.dump(value,fp,allow_nan=False,indent=1)


def verify():
    rec = read(ROOT/"finished.json")
    seal = read(ROOT/"sealed.json")
    e0 = read(ROOT/"audited.json")
    assert sha(ROOT/"sealed.json")==rec["lock"]["seal"]
    assert sha(ROOT/"p2_learn_eval.py")==rec["lock"]["runner"]
    assert sha(ROOT/"p2_learn_fit.py")==seal["stamp"]["program"]
    assert sha(ROOT/"audited.json")==seal["stamp"]["inspection"]
    assert sha(ROOT/"p2_learn_audit.py")==e0["lock"]["audit"]
    g = e0["lock"]["gates"]
    assert sha(ROOT/"p2_learn_gate.py")==g["check"]["tests"]
    s = g["check"]["parent"]
    assert sha(ROOT/"p2_learn.py")==s["code"]
    assert sha(ROOT/"GENFP_MICRO_LEARN_2026-12-15.md")==s["protocol"]
    assert sha(ARCH/"finished.json")==s["x2"]==read(ARCH/"analysis"/"summary.json")["source"]
    for j,dev in enumerate(("cpu","cuda")):
        assert sha(ROOT/f"gate_{dev}.json")==g["devices"][j]
    train = {}
    for key, info in seal["entries"].items():
        assert info["stamp"]==seal["stamp"] and info["solves"]==24576
        assert sha(ROOT/f"e0_{key}.json")==e0["files"][key]
        assert sha(ROOT/key/"e24.pt")==info["weights"]
        assert sha(ROOT/key/"history.json")==info["history"]
        assert [info["backbone"],info["initial"]]==e0["cases"][key]["source"]
        log = read(ROOT/key/"history.json")
        assert len(log)==192 and sum(t["damaged"] for t in log)==768
        assert log[0]["stats"]["hi"]==log[0]["stats"]["lo"]==.5
        assert all(t["systems"]["all_systems"]==128 and t["systems"]["adjoints"]==0 for t in log)
        stats = [v["stats"] for v in log]
        train[key] = dict(weight=info["weights"], seconds=info["seconds"], clip=sum(t["grad"]>1 for t in log),
                          peak=max(t["grad"] for t in log),mass=max(t["mass"] for t in stats),
                          t0_recent=sum(t["open_sum"] for t in stats[-16:])/sum(t["open_n"] for t in stats[-16:]),
                          occ_recent=sum(t["rescue_sum"] for t in stats[-16:])/sum(t["rescue_n"] for t in stats[-16:]))
    for i in (0,1):
        a,b = [read(ROOT/f"{arm}{i}"/"history.json") for arm in ("h","sq")]
        assert all(all(u[k]==v[k] for k in ("ids","lr","step","event","damaged")) for u,v in zip(a,b,strict=True))
    return rec,seal,train


def older(name):
    r = ARCH/"analysis"/(name+".csv")
    assert sha(r)==read(ARCH/"analysis"/"summary.json")["files"][r.name]
    return [cast(v) for v in read_rows(r) if v["policy"]=="damage_gated" and v["arm"] in OLD]


def decisions(pack, side, tag):
    get=lambda k:pack[side+"_"+k]
    xx = get("x")
    ok = get("cap_deficit").max(-1)<=TOL
    first = np.where(ok.any(0),ok.argmax(0),16)
    m = get("features")
    cap, req, w = get("tgt"),get("qmin"),get("weight")
    for k, q in enumerate((get("Q")[:-1], get("qs"), get("qf"))):
        mm = np.where(cap,(abs(q)-req)/np.maximum(req,.1),0.)
        np.testing.assert_allclose(m[..., (0,2,3)[k]],mm,rtol=1.e-10,atol=1.e-10)
    np.testing.assert_allclose(m[...,4],m[...,3]-m[...,2],rtol=0.,atol=1.e-13)
    np.testing.assert_allclose(m[...,5],m[...,3]-m[...,0],rtol=0.,atol=1.e-13)
    np.testing.assert_allclose(m[1:,...,1],np.diff(m[...,0],axis=0),rtol=0.,atol=1.e-13)
    assert not m[0,...,1].any()
    u = np.where(cap,m[...,[0,2,3]].min(-1),np.inf)
    chosen = u<0
    for k in (0,2,3):
        a = np.where(cap,m[...,k],np.inf)
        chosen |= cap & (a<=np.sort(a,axis=-1)[...,1:2]+1.e-12)
    np.testing.assert_array_equal(chosen,get("members"))
    z = -u/.02
    logw = np.where(chosen,np.where(z<-32,z,np.log(np.logaddexp(0,np.maximum(z,-32)))), -np.inf)
    ww = np.exp(logw-logw.max(-1,keepdims=True))
    np.testing.assert_allclose(ww/ww.sum(-1,keepdims=True),w,atol=1.e-11,rtol=1.e-10)
    b = .5*abs(get("source")-get("full")).sum(-1)
    q = get("theta")
    np.testing.assert_allclose(get("B"),b,rtol=0,atol=1.e-13)
    assert np.max(abs(.5*abs(xx[1:]-get("source")).sum(-1)-q*b))<3.e-12
    assert np.max(abs(.5*abs(xx[1:]-get("full")).sum(-1)-(1-q)*b))<3.e-12
    track = (w*m[...,1]).sum(-1)
    movement = .5*abs(np.diff(xx,axis=0)).sum(-1)
    for j,info in enumerate(tag):
        for t in range(15):
            event = info["split"] in EVENTS
            group = ("acute" if t<first[j] else "fresh" if t==first[j] else
                     "relapse" if not ok[t,j] else "safe") if event else (
                     "start" if t==0 else "loose" if get("m0")[t,j]>=.1 else "near" if ok[t,j] else "low")
            yield dict(**info,side=side,group=group,t=t,ok=int(ok[t,j]),after=int(ok[t+1,j]),
                       trend=track[t,j],move=movement[t,j],members=int(chosen[t,j].sum()),
                       **{k:get(k)[t,j] for k in ("gain","theta","B","m0","ms","mf","neff","dist","room","err")})


def collect(rec,seal):
    paths,pairs,steps = [older(k) for k in ("paths","pairs","steps")]
    signals,cost = [],[]
    for name, code in rec["files"].items():
        src = ROOT/"runs"/name
        assert sha(src)==code
        with np.load(src) as z:
            info = json.loads(str(z["meta"]))
            assert info["lock"]==rec["lock"]
            seed, part, a, keys = (info[k] for k in ("seed","split","label","keys"))
            who = seal["entries"][("sq" if a=="halfsoft" else a)+str(seed)]
            assert info["backbone"]==who["backbone"]
            assert info["head"]==who["initial" if a=="halfsoft" else "state"]
            assert rec["setup"][part]["keys"]==keys
            tag = [dict(policy="damage_gated",arm=LABELS[a],seed=seed,split=part,index=j,graph=key)
                   for j,key in enumerate(keys)]
            sides = ("D",) if part in EVENTS else ("D","N","M")
            data = {k:z[k] for k in z.files if k!="meta"}
            for b in sides:
                stat = info[b]
                assert stat["systems"]["all_systems"]==16*len(keys) and stat["memory"]==15
                cost.append(dict(arm=LABELS[a],seed=seed,split=part,side=b,n=len(keys),
                                 seconds=stat["seconds"],**stat["systems"]))
                signals.extend(decisions(data,b,tag))
            for j, ident in enumerate(tag):
                results = {b:row(dict(**ident,side=b),extract(data,b,j),steps) for b in sides}
                paths.extend(results.values())
                if len(sides)>1:
                    d,n = results["D"],results["N"]
                    u,v = [data[b+"_x"][1,j]-data[b+"_x"][0,j] for b in ("D","N")]
                    pairs.append(dict(**ident,reverse=int(u@v<0),own1=d["win1"]*n["win1"],
                        own15=d["win"]*n["win"],both1=d["t1"]*n["t1"],both15=d["ok"]*n["ok"],
                        bothheld=d["held"]*n["held"],p0=d["p0"]))
    assert len(signals)==3*542*15 and len(paths)==542*(len(OLD)+len(NEW)) and len(steps)==len(paths)*16
    return paths,pairs,steps,signals,cost


def groups(paths,pairs):
    scores, delta, all_scores = {}, {}, []
    subsets={"main":TEST,"occ":EVENTS,**{k:(k,) for k in (*STATIC,*EVENTS)}}
    for label, parts in subsets.items():
        for b in ("pair","D","N","M"):
            valid = [r for r in (pairs if b=="pair" else paths) if r["split"] in parts
                     and (b=="pair" or r["side"]==b)]
            if not valid:
                continue
            tag=label+"/"+b
            block = {k:[r for r in valid if r["arm"]==k] for k in (*OLD,*NEW)}
            if label in ("main","occ"):
                delta[tag] = {a+":"+c:compare(block[a],block[c],b=="pair") for a,c in PAIRS}
            for k,group in block.items():
                for seed in ("all",0,1):
                    rr = [r for r in group if seed=="all" or seed==r["seed"]]
                    if b=="pair":
                        result = {v:sum(t[v] for t in rr) for v in ("reverse","own1","own15","both1","both15","bothheld")}
                        result.update(n=len(rr),topologies=len({r["graph"] for r in rr}))
                    else:
                        result = aggregate(rr)
                        result.update(t15first=sum(r["first"]==15 for r in rr),
                                      held_early=sum(r["held"] and r["first"]<=10 for r in rr))
                    if seed=="all":
                        for flag in (("own1","own15") if b=="pair" else ("ok","held")):
                            passed = [{(r["split"],r["index"]) for r in rr if r["seed"]==j and r[flag]} for j in (0,1)]
                            result["stable_"+flag] = len(passed[0]&passed[1])
                    scores[tag+"/"+k+"/"+str(seed)] = result
                    all_scores.append(dict(split=label,side=b,arm=k,seed=seed,**result))
    fields = list(dict.fromkeys(k for r in all_scores for k in r))
    return scores,delta,[{k:r.get(k) for k in fields} for r in all_scores]


def power(paths):
    panel = defaultdict(dict)
    for r in paths:
        if r["split"] not in (*TEST,*EVENTS) or r["side"]=="M":
            continue
        name = "event" if r["split"] in EVENTS else r["side"]
        panel[(name,r["split"],r["index"],r["seed"])][r["arm"]] = r
    allkeys = sorted({v["rq"]["graph"] for v in panel.values()})
    assert len(panel)==318 and len(allkeys)==40
    reps = np.random.default_rng(1214).multinomial(40,[1./40]*40,size=5000)
    weights = np.vstack([np.ones(40),reps])
    out, individual = {}, []
    for a, b in (("rq","hl"),("rq","sql"),("hl","sql"),("h","hl"),("sq0","sql"),("h","sq0"),("rq","sq0")):
        for how in ("ok","held","common"):
            cols = []
            res = {}
            for cat in ("D","N","event"):
                mat = np.zeros((40,2))
                included, left, right = [],[],[]
                per = [[],[]]
                for key,r in panel.items():
                    if key[0]!=cat:
                        continue
                    if how=="common":
                        if not all(r[z]["ok"] for z in ("hl","sql","rq",a,b)):
                            continue
                    elif not (r[a][how] and r[b][how]):
                        continue
                    l,v = r[a],r[b]
                    assert l["graph"]==v["graph"] and abs(l["p0"]-v["p0"])<1.e-8
                    ratio = v["power"]/l["power"]
                    mat[allkeys.index(l["graph"])] += (np.log(ratio),1)
                    included.append(ratio)
                    left.append(l["power"]/l["p0"])
                    right.append(v["power"]/v["p0"])
                    per[key[-1]].append(ratio)
                    individual.append(dict(group=cat,mode=how,ref=a,arm=b,seed=key[-1],index=key[2],
                                      split=key[1],graph=l["graph"],base=l["power"],power=v["power"],ratio=ratio))
                z = weights@mat
                means = np.divide(z[:,0],z[:,1],out=np.full(len(z),np.nan),where=z[:,1]>0)
                cols.append(means)
                res[cat] = dict(n=len(included), graphs=int((mat[:,1]>0).sum()), delta=pct(included),
                                seed=[dict(n=len(r),delta=pct(r)) for r in per], ref=pct(left), power=pct(right),
                                lower=sum(int(v<1.) for v in included),
                                ci=(100*np.expm1(np.nanquantile(means[1:],[.025,.975]))).tolist())
            both = 100*np.expm1(np.mean(cols,axis=0))
            res.update(delta=float(both[0]), ci=np.nanquantile(both[1:],[.025,.975]).tolist(),
                       draws=int(np.isfinite(both[1:]).sum()))
            out[f"{a}:{b}/{how}"] = res
    return out,individual


def summarize(signals):
    cols = []
    for part, b in ((TEST,"D"),(TEST,"N"),(TEST,"M"),(EVENTS,"D")):
        for a in NEW:
            rr=[r for r in signals if r["split"] in part and r["arm"]==a and r["side"]==b]
            for seed in ("all",0,1):
                sub=[v for v in rr if seed=="all" or v["seed"]==seed]
                for group in ("all",*sorted({v["group"] for v in sub})):
                    take=[v for v in sub if group=="all" or v["group"]==group]
                    v=np.array([r["theta"] for r in take])
                    cols.append(dict(group=group,arm=a,seed=seed,side=b if part==TEST else "event",
                         n=len(take),mean=v.mean(),median=np.median(v),lo=np.quantile(v,.1),
                         hi=np.quantile(v,.9),large=int((v>=.95).sum()),small=int((v<.5).sum()),
                         safe=sum(x["ok"] for x in take),lost=sum(x["ok"] and not x["after"] for x in take),
                         **{k:np.mean([r[k] for r in take]) for k in
                            ("B","dist","room","gain","move","members","neff","trend")}))
    return cols


def curves(steps):
    series = defaultdict(list)
    for r in steps:
        if r["split"] in (*TEST,*EVENTS):
            series[r["arm"],r["t"]].append(r)
    out = []
    for a in (*OLD,*NEW):
        seen,broken,p0=set(),set(),{}
        for t in range(16):
            win=defaultdict(list)
            n=0
            for v in series[a,t]:
                k=v["split"],v["index"],v["seed"]
                if v["split"] in EVENTS:
                    if v["ok"]:
                        seen.add(k)
                        n+=1
                    elif k in seen:
                        broken.add(k)
                elif v["side"]!="M":
                    key=k+(v["side"],)
                    if not t:
                        p0[key]=v["power"]
                    win[k].append(v["ok"] and v["power"]<p0[key]*(1-1.e-8))
            assert len(win)==80 and all(len(x)==2 for x in win.values())
            out.append(dict(arm=a,t=t,both=sum(all(x) for x in win.values()),ok=n,ever=len(seen),
                            held=len(seen-broken),broken=len(broken)))
    return out


if __name__=="__main__":
    rec, seal, train = verify()
    paths,pairs,steps,signals,cost = collect(rec,seal)
    score,delta,table_scores = groups(paths,pairs)
    usage,individual = power(paths)
    gate = {}
    for a in (*OLD,*NEW):
        p,ev,m = (score[v+"/"+a+"/all"] for v in ("main/pair","occ/D","main/M"))
        print(a,p["own1"],p["own15"],p["stable_own15"],ev["ever"],ev["ok"],ev["held"],
              "area", round(ev["area"],3), "M",m["ok"],m["win"],round(m["ok_power"],3))
        if a in ("hl","sql"):
            pw=usage["rq:"+a+"/ok"]
            verdict = dict(first=p["own1"]>=75, final=p["own15"]>=75, recover=ev["ok"]>=108,
                           held=ev["held"]>=68, stable=p["stable_own15"]>=35 and
                           min(score[f"main/pair/{a}/{s}"]["own15"] for s in (0,1))>=36,
                           power=pw["delta"]<=-2 and pw["ci"][1]<0)
            gate[a]=dict(**verdict,passed=all(verdict.values()))
            print(gate[a],pw["delta"],pw["ci"])
    for name, rows in (("scores",table_scores),("paths",paths),("pairs",pairs),("steps",steps),
            ("signals",signals),("doses",summarize(signals)),("power",individual),
            ("times",cost),("curves",curves(steps))):
        table(name+".csv",rows)
    costs = {k:{c:sum(z[c] for z in cost if z["arm"]==k) for c in
               ("seconds","equilibria","all_systems","adjoints","n")} for k in NEW}
    assert all(z["equilibria"]==542*16 for z in costs.values())
    save("summary.json",dict(gates=gate,training=train,scores=score,delta=delta,energy=usage,costs=costs,
            source=sha(ROOT/"finished.json"),file=sha(Path(__file__)),
            files={v.name:sha(v) for v in DEST.glob("*.csv")}))
