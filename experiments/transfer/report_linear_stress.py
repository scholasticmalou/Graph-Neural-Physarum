"""Evaluate C1R by source family and topology, keeping both neural seeds inside each cluster."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from experiments.baselines.report_linear import read, n_true, group, pool, resamples
from experiments.baselines.score_linear import write_csv
from experiments.transfer.linear_stress import INPUT_SHA, sha256_file


def estimate(rows, value, percent):
    groups = group(rows, "cluster")
    means = []
    for k, sub in sorted(groups.items()):
        values = [value(r) for r in sub]
        valid = [v for v in values if v is not None]
        means.append(np.mean(valid) if valid else np.nan)
    if not np.isfinite(means).any():
        return None, None, None
    avg = np.nanmean(means)
    transform = (lambda z:100*np.expm1(z)) if percent else (lambda z:z)
    if rows[0]["family"] != "SNDlib":
        return transform(avg), None, None
    assert len(means) == 25
    # Same draw for all source conditions. Recompute the eligible cluster denominator.
    draw = resamples((1,)*len(means))
    num = draw @ np.nan_to_num(means)
    n = draw @ np.isfinite(means).astype(float)
    lo, hi = np.quantile(num[n>0]/n[n>0], [.025,.975])
    return tuple(transform(np.array([avg,lo,hi])))


def paired(rows):
    keys = ("family","panel","gamma","task","weight","selection","budget")
    for key, subset in group(rows,*keys).items():
        methods = group(pool(subset),"method")
        for method in ("shared","shared0","shared1","MD","BT"):
            block = methods[method,]
            for target in (("initial","MD","BT") if method.startswith("shared") else ("initial",)):
                base = {} if target=="initial" else {r["graph"]:r for r in methods[target,]}
                percent = key[3]=="power" or key[4]=="1.0"
                def diff(r):
                    other = base.get(r["graph"])
                    if r["ok"]!="True" or (other and other["ok"]!="True"):
                        return None
                    if percent:
                        return math.log(float(r["p"])/float(other["p"] if other else r["p0"]))
                    if r["weight"]=="0.0":
                        return float(r["u"])-float(other["u"] if other else r["u0"])
                    return float(r["cost"])-(float(other["cost"]) if other else 0.)
                use = [a for a in map(diff,block) if a is not None]
                point,lo,hi = estimate(block,diff,percent)
                yield dict(zip(keys,key), method=method, vs=target, n=len(block), common=len(use),
                           success=n_true(block,"success"), accepted_ok=n_true(block,"ok"),
                           wins=sum(x < -1.e-8 for x in use), losses=sum(x > 1.e-8 for x in use),
                           delta=point, lo=lo, hi=hi, unit="%" if percent else "U" if key[4]=="0.0" else "J")


def summarize(root):
    seal = json.loads((root/"complete.json").read_bytes())
    assert seal["inputs"]==INPUT_SHA and seal["trajectories"]==1576
    assert sha256_file(root/"inputs.json")==INPUT_SHA and sha256_file(root/"gate.json")==seal["gate"]
    for key,h in seal["files"].items():
        if sha256_file(root/key)!=h:
            raise ValueError(f"Corrupt output: {key}")
    rows = read(root/"delivery.csv")
    bills = read(root/"bills.csv")
    a = [r for r in rows if r["budget"]=="16" and r["selection"]=="best"]
    assert len(rows)==1576*12 and len(a)==1576
    assert len({tuple(v[k] for k in ("graph","method","panel","task","gamma","weight")) for v in a})==1576
    assert len(bills)==151*4 and all(int(r["loaded"])==16*int(r["trajectories"]) for r in bills)
    assert all(r["ok"]=="True" for r in a)
    write_csv(root/"paired.csv",list(paired(rows)))
    out = []
    by_case = group(rows,"graph","panel","gamma","task","weight","selection","budget","method")
    mass = [r for r in read(root/"matched.csv") if r["panel"]]
    for key, sub in group(mass,"family","panel","gamma").items():
        index = {(r["graph"],r["method"]):r for r in sub}
        for ref in ("MD","BT"):
            sample = [r for r in sub if r["method"].startswith("shared")]
            diff = lambda r: math.log(float(r["power"])/float(index[r["graph"],ref]["power"]))
            point,lo,hi = estimate(sample,diff,True)
            out.append(dict(family=key[0],panel=key[1],gamma=key[2],ref=ref,n=len(sample),
                            wins=sum(diff(r)<-1.e-8 for r in sample),delta=point,lo=lo,hi=hi))
    write_csv(root/"first.csv",out)
    details = []
    for r in a:
        if r["task"]!="power" or not r["method"].startswith("shared"):
            continue
        idx = (r["graph"],r["panel"],r["gamma"],r["task"],r["weight"])
        def pct(selection,method):
            baseline, = by_case[(*idx,selection,"16",method)]
            own, = by_case[(*idx,selection,"16",r["method"])]
            return 100*(float(own["p"])/float(baseline["p"])-1)
        details.append(dict(graph=r["graph"],nodes=r["nodes"],edges=r["edges"],panel=r["panel"],
                            gamma=r["gamma"],method=r["method"],paid_at=r["paid_at"],
                            change=100*(float(r["p"])/float(r["p0"])-1),best_md=pct("best","MD"),
                            best_bt=pct("best","BT"),last_md=pct("last","MD"),
                            floor_gap=100*(float(r["p"])/float(r["lower"])-1)))
    write_csv(root/"cases.csv",details)
    shifts = []
    sources = json.loads((root/"inputs.json").read_bytes())["records"]
    for (gamma,), sub in group(details,"gamma").items():
        clustered = {}
        for (graph,method), pair in group(sub,"graph","method").items():
            if not graph.startswith("SNDlib:"):
                continue
            by_panel = {r["panel"]:math.log1p(r["best_md"]/100) for r in pair}
            diff = by_panel["peak"]-by_panel["mixed"]
            clustered.setdefault(sources[graph]["cluster"],[]).append(diff)
        sample = [dict(cluster=key,family="SNDlib",value=np.mean(vals)) for key,vals in clustered.items()]
        change,lo,hi = estimate(sample,lambda r:r["value"],True)
        shifts.append(dict(gamma=gamma,clusters=len(sample),smaller_advantage=sum(r["value"]>0 for r in sample),
                           ratio_change_pct=change,lo=lo,hi=hi))
    write_csv(root/"shift.csv",shifts)
    process = []
    endpoint = read(root/"preferences.csv")
    for r in endpoint:
        r["family"] = r["graph"].split(":")[0]
    group_keys = ("family","task","selection","budget","method")
    by_method = group(pool(rows), *group_keys)
    for key, sub in group(pool(endpoint), *group_keys).items():
        family,task,sel,budget,method = key
        block = by_method[key]
        covered = [r for r in block if r["plain_violation"]=="True"]
        assert len(block)==5*len(sub)
        process.append(dict(family=family,task=task,selection=sel,budget=budget,method=method,
                            n=len(sub),joint=n_true(sub,"joint"),own=n_true(sub,"own"),
                            success=n_true(block,"success"),held=sum(int(r["losses"])==0 for r in block),
                            plain_violations=len(covered), rescued=n_true(covered,"success"),
                            induced=sum(r["plain_violation"]=="False" and r["ok"]=="False" for r in block)))
    write_csv(root/"protection.csv",process)
    print("Verified",len(a),"trajectories,",len(rows),"deliveries")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    summarize(parser.parse_args().root)
