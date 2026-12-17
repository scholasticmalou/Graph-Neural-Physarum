"""Verify the sealed loop and gradients from arrays only; isolate identical first alarms."""
from pathlib import Path

from summarize import DEST, P, ARMS, TOL, ROOT, read, sha, table, np, csv, math, Counter, defaultdict


DIR=DEST/"runs"

def read_table(file):
    with file.open(encoding="utf8") as fp:
        return list(csv.DictReader(fp))


def check():
    run,grad,report=[read(DEST/name) for name in ("runs.json","gradients.json","summary.json")]
    for k,h in report["files"].items():
        assert sha(DEST/k)==h
    assert sha(ROOT/"experiments/sec_y_loop/summarize.py")==report["code"]
    for manifest,script in ((run,"loop.py"),(grad,"gradients.py")):
        for name in (script,"locked.py"):
            assert manifest["stamp"][name]==sha(ROOT/"experiments/sec_y_loop"/name)
        assert manifest["stamp"]["GENFP_SEC_Y_LOOP_2026-12-14.md"]==sha(
            ROOT/"experiments/protocols/GENFP_SEC_Y_LOOP_2026-12-14.md")
    episodes = read_table(DEST/"paths.csv")
    rows = {(r["panel"],r["task"],r["seed"],r["arm"],int(r["offset"])):r for r in episodes}
    assert len(rows)==len(episodes)==16800
    groups=defaultdict(dict)
    for f,h in run["files"].items():
        i,t,s,arm=f[:-4].split("_")
        assert sha(DIR/f)==h
        groups[i,t,s][arm]=DIR/f
    firsts=[]
    nchecked=0
    for (i,t,s),paths in groups.items():
        assert set(paths)==set(ARMS)
        by_arm={}
        for arm,f in paths.items():
            with np.load(f) as pack:
                x,offer,sec,room,power,choice,y2,target=(pack[k] for k in
                        ("x","offer","pred","room","power","choice","second","target"))
            ok=np.where(target,room,np.inf).min(-1)>=-TOL
            assert np.isfinite(room).all() and np.isfinite(power).all()
            assert np.abs(x.sum(-1)-1).max()<1.e-9 and x.min()>=-1.e-12
            checked=ok[:-1] & (arm[-1]!="0")
            assert np.array_equal(checked,np.isfinite(sec[...,0]))
            warn=checked & (sec[...,0]<-TOL)
            alt=np.stack([x[:-1],offer,(x[:-1]+offer)/2,(3*x[:-1]+offer)/4,y2],axis=2)
            for j in range(8):
                r=rows[i,t,s,arm,j]
                assert r["states"]=="".join(map(str,ok[:,j].astype(int)))
                assert int(r["ok"])==ok[-1,j] and float(r["power"])==power[-1,j]
                assert int(r["warnings"])==warn[:,j].sum()
                assert int(r["held"])==("1" in r["states"] and "10" not in r["states"])
                assert int(r["first"])==r["states"].find("1")
                for step in range(15):
                    picked=1
                    if warn[step,j]:
                        order={"A":(),"B":(2,3),"C":(4,)}[arm[-1]]
                        picked=next((k for k in order if sec[step,j,k-1]>=-TOL),0)
                    assert choice[step,j]==picked
            expected=alt[np.arange(15)[:,None],np.arange(8)[None,:],choice]
            assert abs(x[1:]-expected).max()<1.e-12
            nchecked+=int(checked.sum())
            by_arm[arm]=dict(x=x,choice=choice,warning=warn,power=power,ok=ok,offer=offer,pred=sec)
        for model in ("plain","sec"):
            ref=by_arm[model+"0"]
            variants="ABC" if model=="sec" else "AB"
            base=by_arm[model+"A"]
            for k in variants:
                one=by_arm[model+k]
                for j in range(8):
                    assert np.array_equal(np.flatnonzero(one["ok"][:,j])[:1],np.flatnonzero(ref["ok"][:,j])[:1])
                    start=np.flatnonzero(one["warning"][:,j])[:1]
                    assert np.array_equal(start,np.flatnonzero(base["warning"][:,j])[:1])
                    n=int(start[0])+1 if start.size else 15
                    assert abs(one["offer"][:n,j]-ref["offer"][:n,j]).max()<1.e-9
                    assert abs(one["x"][:n,j]-ref["x"][:n,j]).max()<1.e-9
                    if t=="nominal":
                        assert np.array_equal(one["x"][:,j],ref["x"][:,j])
                    if not start.size:
                        assert abs(one["x"][-1,j]-ref["x"][-1,j]).max()<1.e-9
                        continue
                    r=rows[i,t,s,model+k,j]
                    firsts.append(dict(task=t,panel=i,seed=s,offset=j,key=r["key"],head=r["head"],
                            arm=model+k,step=n,choice=int(one["choice"][n-1,j]),
                            first_ok=int(one["ok"][n,j]),ok=int(one["ok"][-1,j]),
                            held=int(one["ok"][n:,j].all()),initial=one["power"][n-1,j],
                            next_kw=one["power"][n,j],kw=one["power"][-1,j],
                            held_to_end=int((one["choice"][n-1:,j]==0).all())))
    assert nchecked==168381 and len(groups)==300
    table("first.csv",firsts)
    audit={}
    for task in ("wide","tight"):
        audit[task]={}
        for arm in ("plainA","plainB","secA","secB","secC"):
            filt=[r for r in firsts if r["task"]==task and r["arm"]==arm]
            kept=[r for r in filt if r["first_ok"]]
            finished=[r for r in filt if r["ok"]]
            def delta(v,name):
                return 100*math.expm1(np.mean([math.log(r[name]/r["initial"]) for r in v])) if v else None
            audit[task][arm]=dict(fired=len(filt),choices=Counter(r["choice"] for r in filt),
                passed=len(kept),at15=len(finished),held=sum(r["held"] for r in filt),
                never_restart=sum(r["held_to_end"] for r in filt),
                next_pct=delta(kept,"next_kw"),end_pct=delta(finished,"kw"))
            assert len(filt)==report["loop"][task]["all"][arm]["fired"]
    return audit,grad,report

def verify():
    audit,grad,report=check()
    cells=defaultdict(list)
    n=0
    for file,h in grad["files"].items():
        path=DEST/"grads"/file
        assert sha(path)==h
        v=read(path)
        assert v["stamp"]==grad["stamp"]
        arm,seed,idx=v["arm"],v["seed"],v["index"]
        base=read(P/(arm+str(seed))/"history.json")[idx]
        assert all(v[k]==base[k] for k in ("ids","nom","task","head"))
        cells[arm,seed,idx].append(v["checkpoint"])
        norms=v["norms"]
        for k in ("relative","absolute"):
            entry=v["comparisons"][k]
            for other in ("normal","loose","eff"):
                num=entry[other]
                if num is None:
                    assert norms[k]*norms[other]==0
                else:
                    assert -1.00000001<=num<=1.00000001
            expected=math.sqrt(max(0,norms[k]**2+norms["eff"]**2+
                2*(entry["eff"] or 0)*norms[k]*norms["eff"]))/3
            assert abs(expected-entry["body"])<1.e-8
            n+=1
    assert n==768 and all(sorted(x)==["init","old","p0"] for x in cells.values())
    assert len(cells)==128
    for name in ARMS:
        assert report["cost"][name]["raw"]["run_nominal_calls"]==4500
    result=dict(first=audit,code=sha(Path(__file__)),files={f:sha(DEST/f) for f in ("first.csv","summary.json")})
    with (DEST/"verified.json").open("x",encoding="utf-8") as fp:
        import json
        json.dump(result,fp,indent=1,allow_nan=False)
    print("PASS: 16800 trajectories, 252000 actions, 768 combined gradient norms.")


if __name__=="__main__":
    verify()
