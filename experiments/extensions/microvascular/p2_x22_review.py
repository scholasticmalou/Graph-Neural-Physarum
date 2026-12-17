"""Independent, matched checks on sealed arrays, no physical or neural inference."""
import csv
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
RUN=ROOT/"archive/micro_joint_20261216"
OLD=ROOT/"archive/micro_direct_20261215"
STEM="GENFP_MICRO_JOINT_READOUT_2026-12-16_"
REPORT=RUN/"report"


def table(k):
    with (REPORT/(STEM+k+".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def save(name,data):
    with (REPORT/(STEM+name+".csv")).open("w",encoding="utf8",newline="") as f:
        out=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator="\n")
        out.writeheader()
        out.writerows(data)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify_fields(index):
    for source,arm in ((RUN,"joint"),(OLD,"direct")):
        sealed=source/"release/complete.json"
        for job,expected in json.loads(sealed.read_bytes())["jobs"].items():
            rec=source/"release"/(job+".json")
            assert sha(rec)==expected
            meta=json.loads(rec.read_bytes())
            seed=int(job[len(arm)])
            assert sha(rec.with_suffix(".npz"))==meta["hash"]
            with np.load(rec.with_suffix(".npz")) as values:
                for tag,info in meta["fields"].items():
                    batch,side=tag.rsplit("_",1)
                    good=values[tag+"/gap_t"]<=1e-6
                    cost=values[tag+"/power_t"]
                    for i in range(info["n"]):
                        row=index[arm,seed,batch,side,i]
                        bits=good[:,i]
                        assert row["states"]=="".join("1" if x else "0" for x in bits)
                        assert row["held"]==int(bits.any() and not np.any(np.diff(bits.astype(int))<0))
                        assert row["T1"]==int(bits[1] and cost[1,i] < (1-1e-8)*cost[0,i])
                        assert row["T15"]==int(bits[-1] and cost[-1,i] < (1-1e-8)*cost[0,i])
                        assert abs(float(row["power"])/cost[-1,i]-1)<1e-11


def data():
    index={}
    for r in table("PATHS"):
        arm=r["arm"]
        if arm not in {"joint","direct","anchor","ratio10"}:
            continue
        for k in ("seed","j","first","exit","ok","held","ever","T1","T15","failed"):
            r[k]=int(r[k])
        key=(arm,r["seed"],r["batch"],r["side"],r["j"])
        assert key not in index
        index[key]=r
        assert r["first"]==(r["states"]+"1").index("1")
        assert r["exit"]==r["states"].find("10")+1
        assert r["ok"]==int(r["states"][-1])
        assert r["ever"]==int("1" in r["states"])
        assert r["held"]==int(r["ever"] and not r["exit"])
    assert len(index)==4*894
    verify_fields(index)
    return index


def metrics(index, arm, seed, batch, side, j):
    if side=="pair":
        d,n=(index[arm,seed,batch,k,j] for k in ("D","N"))
        assert d["graph"]==n["graph"]
        return {k:d[k]*n[k] for k in ("T1","T15")}
    r=index[arm,seed,batch,side,j]
    out=dict(served=r["ok"],held=r["held"],relapse=int(r["exit"]>0))
    if side=="N":
        out["served_lost"]=int(r["T1"] and not r["ok"])
    if side=="event":
        delay=r["exit"]-r["first"]
        out.update(ever=r["ever"], rescue_after_relapse=int(r["ok"] and r["exit"]>0),
                   early_exit=int(r["exit"]>0 and delay<=5),
                   late_exit=int(r["exit"]>0 and delay>5),
                   last_first=int(r["first"]==15))
    return out


def paired(index):
    panels=("legacy","42","150","300")
    graphsets=defaultdict(set)
    for a,s,b,t,j in index:
        if a=="joint":
            graphsets[b if b.isdigit() else "legacy"].add(index[a,s,b,t,j]["graph"])
    graphs=[g for p in panels for g in sorted(graphsets[p])]
    assert len(graphs)==len(set(graphs))==112
    rng=np.random.default_rng(1214)
    # Descriptive four-panel contrast, keeping panel sizes and all within-graph repeats.
    w=np.column_stack([rng.multinomial(n,[1/n]*n,5000) for n in (40,24,24,24)])
    contrast=[]
    times=[]
    for arm in ("direct","anchor","ratio10"):
        for side in ("pair","D","N","event"):
            pairs=[]
            for a,seed,batch,k,j in index:
                if a!="joint" or k!=("D" if side=="pair" else side):
                    continue
                u,v=index[a,seed,batch,k,j],index[arm,seed,batch,k,j]
                assert u["graph"]==v["graph"] and u["occluded"]==v["occluded"]
                pair=[metrics(index,b,seed,batch,side,j) for b in (a,arm)]
                if side=="event":
                    for r,item in zip((u,v),pair):
                        if max(u["first"],v["first"])<=10:
                            item["next5"]=int("0" not in r["states"][r["first"]+1:r["first"]+6])
                            item["full_after_early"]=r["held"]
                        if max(u["first"],v["first"])<=14:
                            item["next1"]=int(r["states"][r["first"]+1])
                pairs.append((graphs.index(u["graph"]),*pair))
            for metric in sorted(set().union(*(x.keys() for _,x,y in pairs))):
                mat=np.zeros((112,5))
                for i,x,y in pairs:
                    if metric in x:
                        left,right=x[metric],y[metric]
                        mat[i]+=(1,left,right,int(left>right),int(left<right))
                n,joint,baseline,more,less=mat.sum(0).astype(int)
                draws=w@mat
                lo,hi=np.quantile(100*(draws[:,1]-draws[:,2])/draws[:,0],[.025,.975])
                contrast.append(dict(ref=arm,side=side,metric=metric,n=n,joint=joint,baseline=baseline,
                    plus=more,minus=less,delta_pp=100*(joint-baseline)/n,lo=lo,hi=hi))
    for a in ("anchor","direct","joint"):
        rows=[r for r in index.values() if r["arm"]==a and r["side"]=="event"]
        for i in range(16):
            events=[r for r in rows if r["first"]==i]
            times.append(dict(arm=a,first=i,n=len(events),held=sum(r["held"] for r in events),
                end=sum(r["ok"] for r in events),lost=sum(bool(r["exit"]) for r in events)))
    save("PAIRED",contrast)
    save("TIMING",times)


def matched_motion():
    # Compare changes relative to each cut's own original step, not absolute amplitude.
    actions=table("REPLAY")
    out=[]
    for side in ("event","N"):
        for seed in ("0","1","all"):
            group={(r["pair"],r["group"],r["arm"]):r for r in actions
                   if r["side"]==side and seed in ("all",r["seed"])}
            ids=sorted({k[0] for k in group})
            assert len(group)==8*len(ids)
            for arm in ("10","01","11"):
                def ratios(kind):
                    return np.asarray([float(group[i,kind,arm]["move"])/float(group[i,kind,"00"]["move"])
                                       for i in ids])
                f,s=ratios("first"),ratios("stable")
                out.append(dict(side=side,seed=seed,arm=arm,n=len(ids),
                     risk_smaller=int((f<s).sum()),tie=int((f==s).sum()),risk_median=np.median(f),
                     control_median=np.median(s),median_pair_delta=np.median(f-s)))
    save("MATCHED_MOVE",out)


if __name__=="__main__":
    for file,h in (("gate.json","b2d1aff03913522426fb1e8ca23e6c6b64d60081b7c497f57732385e53d2c7e7"),
                   ("fit/sealed.json","f46f93c0f85dfc420b1382877ee7f38c0665e83c390e9c8cf03a60f64f6ac955"),
                   ("release/complete.json","abd2ba6ff81f184a75bbc1d14f8285af8734bf9f2853e6a68fb8a8c65ffa1324"),
                   ("cross/complete.json","d9a320e518c33c447f4c6fee5de0ea5f9ef7f12d9d9f3f9e21bb3f5d3525995d")):
        assert sha(RUN/file)==h
    paired(data())
    matched_motion()
    print("PASS: original arrays, trajectory identities, matched windows and cluster strata")
