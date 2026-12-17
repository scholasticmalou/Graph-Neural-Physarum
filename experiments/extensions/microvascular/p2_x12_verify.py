"""X12 independent re-read: count service from unrounded deficits, without simulation."""
from pathlib import Path
import sys
import hashlib
import csv
import json

import numpy as np

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/"archive/micro_dual_path_20261215"
report,out=map(Path,sys.argv[1:])
STEM="GENFP_MICRO_DUAL_PATH_2026-12-15"
models=("base","f_near","f_path","live","l_near","l_path")
sizes=("legacy","42","150","300")
comparisons=(("f_path","base"),("f_near","base"),("f_path","f_near"),
             ("l_near","live"),("l_path","live"),("l_path","l_near"),
             ("l_path","f_path"),("live","base"),("l_path","base"),("l_near","base"))
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
read=lambda f:json.loads(f.read_bytes())
manifest={}


def load(key):
    p=report/(STEM+"_"+key+".csv")
    assert sha(p)==read(report/(STEM+"_AUDIT.json"))["manifest"][p.name]
    with p.open(encoding="utf8",newline="") as fp:
        return list(csv.DictReader(fp))


def table(key,rows):
    p=out/(STEM+"_"+key+".csv")
    with p.open("x",encoding="utf8",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    manifest[p.name]=sha(p)


def check():
    counts={(r["arm"],r["split"],r["seed"]):r for r in load("VERDICT")}
    ledger=read(BASE/"release/complete.json")
    seen=0
    results={}
    timing=[]
    progress=[]
    for arm in models:
        for s in ("0","1"):
            tag=arm+s
            path=BASE/"release"/(tag+".json")
            assert ledger["jobs"][tag]==sha(path)
            meta=read(path)
            assert sha(path.with_suffix(".npz"))==meta["compact"]
            if arm!="base":
                history=read(BASE/"fit"/tag/"history.json")
                timing.append(dict(arm=arm,seed=s,clipped=sum(r["clips"] for r in history),
                                 total=len(history)*8,sec=sum(r["seconds"] for r in history),
                                 fixes=sum(r["corrections"] for r in history),
                                 mean_last16=np.mean([r["loss"] for r in history[-16:]]),
                                 norm_head=np.mean([r["coord"] for r in history]),
                                 norm_trunk=np.mean([r["base"] for r in history])))
            with np.load(path.with_suffix(".npz")) as z:
                for split in sizes:
                    group=("id_24","ood_42") if split=="legacy" else (split,)
                    wins=[]
                    full=[]
                    events=[]
                    for name in group:
                        for panel in ("D","N","event"):
                            key=name+"_"+panel+"/"
                            power=z[key+"power_t"]
                            good=z[key+"gap_t"]<=1.e-6
                            np.testing.assert_array_equal(good,z[key+"ok"])
                            assert np.array_equal(good,z[key+"unmet_t"]==0)
                            cost=power/power[:1]
                            win=good & (cost<1-1.e-8)
                            seen+=len(good.T)
                            if panel=="D":
                                d=win
                                dg=good
                            elif panel=="N":
                                wins.append(d&win)
                                full.append(dg&good)
                            else:
                                events.append(good)
                            if arm!="base":
                                shift=z[key+"dist"]
                                room=2*np.minimum(z[key+"theta"],1-z[key+"theta"])*z[key+"B"]
                                assert (shift<=room+1.e-10).all()
                                assert (np.abs(z[key+"motion"]-z[key+"ordinary"])<=shift+1.e-10).all()
                                for state,mask in (("all",np.ones_like(good[:-1])),
                                      ("unserved",~good[:-1]),("stable",good[:-1]&good[1:]),
                                      ("drop",good[:-1]&~good[1:])):
                                    if mask.any():
                                        progress.append(dict(arm=arm,seed=s,batch=name,side=panel,state=state,
                                             n=int(mask.sum()),change=shift[mask].sum(),room=room[mask].sum(),
                                             near=z[key+"near"][mask].sum(),message=z[key+"signal"][mask].sum(),
                                             plus=z[key+"up"][mask].sum(),minus=z[key+"down"][mask].sum(),
                                             move=z[key+"motion"][mask].sum(),
                                             changed=int((shift[mask]>1.e-9).sum())))
                    w,g,ev=(np.concatenate(v,axis=1) for v in (wins,full,events))
                    held=(ev[-1]&~(ev[:-1]&~ev[1:]).any(0))
                    ref=counts[arm,split,s]
                    assert tuple(int(ref[k]) for k in ("T1","T15","paired","end","held"))==(
                            w[1].sum(),w[-1].sum(),g[-1].sum(),ev[-1].sum(),held.sum())
                    results[arm,s,split]=dict(wins=w,ok=g,event=ev,held=held)
    table("FIT",timing)
    table("PLACEMENT",progress)
    assert seen==5364
    curves=[]; overlap=[]
    for split in sizes:
        for arm in models:
            sample=lambda key:np.stack([results[arm,s,split][key] for s in ("0","1")],axis=-1)
            win,ok,ev,held=map(sample,("wins","ok","event","held"))
            assert int(counts[arm,split,"all"]["both"])==win[-1].all(1).sum()
            for t in range(1,16):
                curves.append(dict(split=split,arm=arm,t=t,both_win=win[t].sum(),
                             shared=win[t].all(1).sum(),both_safe=ok[t].sum(),
                             recovered=ev[t].sum(),held_now=(ev[t]&~(ev[:t]&~ev[1:t+1]).any(0)).sum(),
                             stable=ev[t:].all(0).sum(),end_both=ev[-1].all(1).sum(),
                             held_both=held.all(1).sum()))
        for arm,ref in comparisons:
            for seed in ("0","1"):
                a=results[arm,seed,split]
                b=results[ref,seed,split]
                for kind,x,y in (("both",a["wins"][-1],b["wins"][-1]),
                                 ("end",a["event"][-1],b["event"][-1]),
                                 ("held",a["held"],b["held"])):
                    overlap.append(dict(split=split,arm=arm,ref=ref,seed=seed,metric=kind,
                                      added=(x&~y).sum(),lost=(y&~x).sum(),common=(x&y).sum(),neither=(~x&~y).sum()))
    table("CURVES",curves)
    table("OVERLAP",overlap)
    return seen


if __name__=="__main__":
    out.mkdir(exist_ok=False)
    count=check()
    with (out/(STEM+"_CHECK.json")).open("x",encoding="utf8") as fp:
        json.dump(dict(verified=count,code=sha(Path(__file__)),ref=sha(report/(STEM+"_AUDIT.json")),
                       hashes=manifest),fp,indent=2)
    print("Verified",count)
