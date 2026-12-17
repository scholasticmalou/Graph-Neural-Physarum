"""Independent packet-based checks, grouped uncertainty and intersection of X11A/B evidence."""
from pathlib import Path
import csv
import sys
import hashlib
import json
import numpy as np

STEM="GENFP_MICRO_PATH_SCALE_2026-12-15"
ROOT=Path(__file__).resolve().parents[3]/"archive/micro_path_scale_20261215"
report,dest=map(Path,sys.argv[1:])
read=lambda f:json.loads(f.read_bytes())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
files={}


def table(name):
    p=report/(STEM+"_"+name+".csv")
    assert sha(p)==read(report/(STEM+"_CHECK.json"))["tables"][p.name]
    with p.open(encoding="utf8",newline="") as fp:
        return list(csv.DictReader(fp))


def write(key,items):
    p=dest/(STEM+"_"+key+".csv")
    with p.open("x",encoding="utf8",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=items[0].keys())
        w.writeheader()
        w.writerows(items)
    files[p.name]=sha(p)


def verified():
    inputs={(r["n"],r["arm"],r["seed"],r["side"],int(r["idx"])):r for r in table("PATHS")}
    appearances={}
    errors=[]
    for r in table("LEDGER"):
        n,arm,seed,side=[r[k] for k in ("size","arm","seed","side")]
        file=ROOT/"scale"/(n+"_"+arm+"_"+seed+"_"+side+".npz")
        assert sha(file)==r["file"]
        with np.load(file) as z, np.load(ROOT/"review"/(n+".npz")) as g:
            net=read(ROOT/"inputs"/("panel_"+n+".json"))
            ids=[v["graph_idx"] for v in net["events"]] if side=="event" else list(range(24))
            u,v=g["edge"][ids].transpose(1,0,2)
            p,q=z["P"],z["Q"]
            dp=np.take_along_axis(p,u[None],axis=2)-np.take_along_axis(p,v[None],axis=2)
            mismatch=np.max(abs(z["G"]*dp-q))
            errors.append(float(mismatch))
            assert mismatch<1.e-8
            rate=(q*dp).sum(2)
            np.testing.assert_allclose(z["power"]/z["power"][:1],rate/rate[:1],rtol=1.e-9,atol=1.e-10)
            goals=g["target"][ids]
            miss=((g["minimum"][ids]-abs(q)>1.e-6)&goals).sum(2)
            valid=miss==0
            ok=valid&(rate<rate[:1]*(1-1.e-8))
            for j,idx in enumerate(ids):
                key=(n,arm,seed,side,j)
                row=inputs[key]
                assert row["graph"]==net["keys"][idx]
                held=int(valid[:,j].any() and not (np.diff(valid[:,j].astype(int))<0).any())
                assert (int(row["ok"]),int(row["held"]),int(row["win1"]),int(row["win"]),int(row["miss"]))==(
                       valid[-1,j],held,ok[1,j],ok[-1,j],miss[-1,j])
                appearances[key]=row
    assert inputs==appearances
    return inputs,max(errors)


def outcomes(data):
    rows=[]; arms=[]; boot=[]
    for size in ("42","150","300"):
        for arm in ("err","gru","half","joint","damage","unit"):
            for idx in range(24):
                seeds=["-1"] if arm=="unit" else ["0","1"]
                def get(side,index,stat):
                    return np.array([int(data[size,arm,s,side,index][stat]) for s in seeds])
                joint=get("D",idx,"win")*get("N",idx,"win")
                count=get("D",idx,"win1")*get("N",idx,"win1")
                events=[int(r["idx"]) for r in data.values() if
                        (r["n"],r["arm"],r["side"],r["seed"],r["parent"])==(size,arm,"event",seeds[0],str(idx))]
                assert len(events)==2
                pool=lambda k:int(sum(get("event",j,k).sum() for j in events))
                row=dict(n=size,arm=arm,graph=idx,runs=len(seeds),T1=int(count.sum()),T15=int(joint.sum()),
                         both=int(joint.all()),either=int(joint.any()),D=get("D",idx,"ok").sum(),
                         N=get("N",idx,"ok").sum(),recovered=pool("ok"),held=pool("held"),
                         both_event=sum(int(get("event",j,"ok").all()) for j in events),
                         both_held=sum(int(get("event",j,"held").all()) for j in events),event_win=pool("win"),
                         event_any=sum(int(get("event",j,"witness").any()) for j in events))
                rows.append(row)
            subset=rows[-24:]
            totals={key:int(sum(t[key] for t in subset)) for key in list(row)[3:]}
            assert next(int(q["T15"]) for q in table("SCORES") if (q["arm"],q["seed"],q["n"])==(arm,"all",size))==totals["T15"]
            arms.append(dict(n=size,arm=arm,**totals))
    def sample(size,arm):
        return [z for z in rows if z["n"]==size and z["arm"]==arm]
    rng=np.random.default_rng(1214)
    x=rng.multinomial(24,[1/24]*24,size=5000)
    y=rng.multinomial(24,[1/24]*24,size=5000)
    for size in ("42","150","300"):
        for refsize,other in [("42","err"),*((size,tag) for tag in ("half","joint","gru","damage","unit"))]:
            if size==refsize and other=="err":
                continue
            for field in ("T1","T15","both","D","N","recovered","held","event_win"):
                def ratio(k,model):
                    def divisor(r):
                        if field=="both":return 1
                        return r["runs"]*(2 if field in ("recovered","held","event_win") else 1)
                    return np.array([r[field]/divisor(r) for r in sample(k,model)])
                a,b=ratio(size,"err"),ratio(refsize,other)
                diff=100*(x@a-(x if size==refsize else y)@b)/24
                l,h=np.quantile(diff,[.025,.975])
                boot.append(dict(n=size,reference=other,ref_n=refsize,metric=field,
                           pp=100*(a-b).mean(),low=l,high=h))
    write("GRAPH",rows)
    write("SUMMARY",arms)
    write("INTERVALS",boot)


def linkage():
    cross={(r["tag"],r["seed"],r["idx"]):r for r in table("EXITS") if r["tag"] in ("id_24","ood_42")}
    cases=[]
    for r in table("WITNESSES"):
        if r["domain"]!="same":continue
        item=cross[r["split"],r["seed"],r["j"]]
        assert all(item[k]==r[k] for k in ("graph","t","i"))
        cases.append(dict(id=r["id"],graph=r["graph"],seed=r["seed"],event=r["j"],
                     side=r["split"],same=r["service"],restore=r["restore"],grid=item["phase"],
                     efficient=item["efficient"],extra_power=r["service_power"]))
    assert len(cases)==len(cross)==59
    write("LOCATION_GRID",cases)


if __name__=="__main__":
    dest.mkdir(exist_ok=False)
    data,error=verified()
    outcomes(data)
    linkage()
    with (dest/(STEM+"_VERIFY.json")).open("x",encoding="utf8") as fp:
        json.dump(dict(code=sha(Path(__file__)),n=len(data),flow_error=error,
                  reference=sha(report/(STEM+"_CHECK.json")),hashes=files),fp,indent=2)
    print("Confirmed",len(data),"paths; peak flow residual",error)
