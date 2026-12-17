"""X6 reporting. Check per-seed contrasts, without adjusting any test-set threshold."""
import csv
from pathlib import Path
import sys

import numpy as np

from p2_center_lock import OUT, STEM, HERE, TAGS, read, save, sha
from p2_center_stats import groups,table


def audit(dest):
    src=OUT/"tables"
    def load(s):
        with (src/(STEM+"_"+s+".csv")).open(encoding="utf8",newline="") as fp:
            return list(csv.DictReader(fp))
    index=read(src/(STEM+".json"))
    assert index["source"]==sha(HERE/"p2_center_stats.py")
    for k,h in index["raw"].items():
        assert sha(src/k)==h
    assert sha(OUT/"verified.json")==index["verified"]
    ranks=[]
    lamp=load("MATCHED")
    for keys,rr in sorted(groups(lamp,("arm","seed","group")).items()):
        good=np.array([v["held"]=="1" for v in rr])
        y=np.array([float(v["D"]) for v in rr])
        z=np.log((.5+y)/(.5-y))
        # A common shift cannot reverse the order, regardless of its size.
        p=np.sort(z[good]); q=np.sort(z[~good])
        width=p[(len(p)-1)//2]-q[len(q)//2]
        auc=.5*(1+np.sign(p[:,None]-q[None,:]).mean())
        for label,base in (("D_eq",0.),("S",np.asarray([float(v["C"]) for v in rr]))):
            residual=np.asarray([float(v[label]) for v in rr])-base
            assert np.array_equal(np.sign(y),np.sign(residual))
        ranks.append(dict(arm=keys[0],seed=keys[1],group=keys[2],stable=len(p),fragile=len(q),
              strict_up=int((p>0).sum()),strict_down=int((q<0).sum()),
              rank_agreement=float(auc),majority_possible=int(width>0),
              majority_margin_logit=width,positive_margin=int(p.mean()>q.mean()),
              median_displacement=np.median([float(r["D_move"]) for r in rr])))
    arm_rows=[]
    held=load("LANDMARK")
    counts=load("SCORES")
    delta=load("DELTA")
    for arm in ("h","sq"):
        base={v["tag"]:v for v in counts if v["seed"]=="both" and v["arm"]==arm and v["split"]=="main"}
        e=base["E0"]
        for tag in TAGS[1:]:
            f,rule,mode=tag.split("/")
            current=base[tag]
            a,b,c=[next(r for r in held if r["arm"]==arm and r["seed"]==s and r["group"]==f+"/"+rule
                       and r["contrast"]==mode+"-E0") for s in ("both","0","1")]
            changes=next(r for r in delta if r["arm"]==arm and r["control"]=="E0" and r["target"]==tag)
            ok=lambda v:v["opposed"]=="True"
            diff=lambda k:int(current[k])-int(e[k])
            gate=diff("win1")>=0 and diff("win15")>=0 and diff("ok")>=0 and diff("held")>0
            arm_rows.append(dict(arm=arm,tag=tag,fold=f,rule=rule,mode=mode,stable=a["stable"],
                fragile=a["fragile"],up=a["up"],down=a["down"],stable_shift=a["plus"],fragile_shift=a["minus"],
                group=ok(a),seed0=ok(b),seed1=ok(c),split_pass=ok(a) and ok(b) and ok(c),
                full_delivery=gate,pass_both=gate and ok(a) and ok(b) and ok(c),
                win1=current["win1"],win15=current["win15"],ok=current["ok"],held=current["held"],
                matched_held=current["matched_held"],net=diff("held"),matched_net=diff("matched_held"),
                added=changes["full_held_gain"],lost=changes["full_held_loss"],delayed=changes["full_delayed"],
                power=changes["power"],lo=changes["full_held_pp_lo"],hi=changes["full_held_pp_hi"]))
    events=[]
    cases=load("PATHS")
    for ids,seq in groups([r for r in cases if r["split"].startswith("event_")],
                          ("arm","seed","split","index")).items():
        tt={(r["part"],r["tag"]):r for r in seq}
        assert len(tt)==34 and tt["full","E0"]["state"]==tt["landmark","E0"]["state"]
        for name in TAGS[1:]:
            left=tt["full","E0"]
            full,matched=tt["full",name],tt["landmark",name]
            if left["held"]==full["held"]==matched["held"] and left["ok"]==full["ok"]==matched["ok"]:
                continue
            events.append(dict(arm=ids[0],seed=ids[1],split=ids[2],index=ids[3],graph=left["graph"],tag=name,
                baseline=left["state"],whole=full["state"],matched=matched["state"],
                hold_delta=int(full["held"])-int(left["held"]),late_delta=int(matched["held"])-int(left["held"]),
                service_delta=int(full["ok"])-int(left["ok"]),late_service=int(matched["ok"])-int(left["ok"])))
    prior=[]
    for (arm,rule,seed),rr in sorted(groups(load("PRIOR"),("arm","rule","seed")).items()):
        assert len(rr)==192
        prior.append(dict(arm=arm,rule=rule,seed=seed,n=len(rr),pass_count=sum(v["opposed"]=="True" for v in rr),
            separation=sum(float(v["separation"])>0 for v in rr)))
    dest.mkdir(exist_ok=False)
    for label,items in (("RANK",ranks),("VERDICT",arm_rows),("EVENTS",events),("BATCH",prior)):
        table(dest,label,items)
    srcfiles=list(src.glob("*.csv"))+list(dest.glob("*.csv"))
    save(dest/(STEM+"_CHECK.json"),dict(rank_infeasible=sum(not u["majority_possible"] for u in ranks),
         scripts={k.name:sha(k) for k in sorted(HERE.glob("*p2_center*.py"))},
         previous=sha(src/(STEM+".json")),files={p.name:sha(p) for p in srcfiles}))
    print("D all-seed opposed, all-seed + delivery:",[(r["arm"],r["tag"],r["split_pass"],r["full_delivery"])
           for r in arm_rows if r["mode"]=="D"])
    print("rank-infeasible",sum(not u["majority_possible"] for u in ranks),len(ranks))


if __name__=="__main__":
    audit(Path(sys.argv[1]))
