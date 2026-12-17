"""Task-stratified scorecards for U15-C1. Never treat seeds as independent graphs."""
import argparse
import csv
from functools import lru_cache
import gzip
from pathlib import Path

import numpy as np

from experiments.baselines.score_linear import group, write_csv
from experiments.baselines.linear_metrics import EPS


def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf8") as f:
        return list(csv.DictReader(f))


def n_true(rows, field):
    return sum(r[field] == "True" for r in rows)


def avg(rows, field):
    nums = [float(r[field]) for r in rows if r.get(field)]
    return float(np.mean(nums)) if nums else None


def pool(rows):
    for r in rows:
        yield r
        if r["method"].startswith("shared"):
            yield dict(r, method="shared")


def aggregate(rows, split_size=False):
    keys = ("method", "task", "stratum", "selection", "budget")
    if split_size:
        keys += ("nodes",)
    for key, g in group(pool(rows), *keys).items():
        task = key[1]
        ok = [r for r in g if r["ok"] == "True"]
        covered = [r for r in g if r["plain_violation"] == "True"]
        safe = [r for r in ok if r["plain_violation"] == "False"]
        mix = [float(r["vs_ends"]) for r in g if r["vs_ends"]]
        base = dict(zip(keys, key))
        guarded = task.endswith("guard")
        yield dict(**base, n=len(g), graphs=len({r["graph"] for r in g}), valid=len(ok),
                   success=n_true(g, "success"), starts=sum(r["paid_at"] == "1" for r in g),
                   held=sum(int(r["losses"]) == 0 for r in g) if guarded else None,
                   power_pct=100*np.expm1(avg(ok,"log_ratio")) if ok else None,
                   source_K=avg(ok,"delta_u"), score=avg(ok,"cost"), material=avg(ok,"net"),
                   travel=avg(g,"travel"), share_eff=avg(ok,"share_eff"), flow=avg(ok,"flow_tv"),
                   bound_pct=100*avg(ok,"gap_upper") if ok and task=="L-power" else None,
                   better_other=sum(float(r["reuse_gap"])>EPS for r in ok) if task!="L-power" else None,
                   avg_gap=avg(ok,"reuse_gap"), mix_n=len(mix), beats=sum(v < -EPS for v in mix) if mix else None,
                   loses=sum(v > EPS for v in mix) if mix else None, would_fail=len(covered) if guarded else None,
                   rescued=n_true(covered,"success") if guarded else None, safe_common=len(safe) if guarded else None,
                   safe_delta=avg(safe,"guard_delta"))


def endpoint_summary(rows):
    for key, g in group(pool(rows), "method", "task", "selection", "budget").items():
        base = dict(zip(("method","task","selection","budget"),key))
        yield dict(**base, n=len(g), graphs=len({r["graph"] for r in g}),
                   **{k:n_true(g,k) for k in ("joint","endpoint_ok","own","all_ok","monotone")},
                   **{k:sum(r["category"] == k for r in g) for k in
                      ("power_dominates","source_dominates","specialized","reversed","near_tie","infeasible")})


def transitions(rows, pairs):
    """Distinguish disappearing specialization from regression of either objective."""
    keys = ("method", "graph", "task")
    stops = {(r["method"], r["graph"], r["task"], r["budget"], r["weight"]):r
             for r in rows if r["selection"]=="best" and r["budget"] in ("2","16")
             and r["weight"] in ("0.0","1.0")}
    for key, g in group((r for r in pairs if r["selection"]=="best"), *keys).items():
        by_k = {r["budget"]: r for r in g}
        p, u = (float(stops[(*key,"16",w)]["cost"]) - float(stops[(*key,"2",w)]["cost"])
                for w in ("1.0","0.0"))
        yield dict(zip(keys,key), first=by_k["2"]["own"], final=by_k["16"]["own"],
                   category=by_k["16"]["category"], both_better=p < -EPS and u < -EPS,
                   power_pct=100*np.expm1(p), source_K=10*u)


@lru_cache(maxsize=12)
def resamples(sizes):
    rng = np.random.default_rng(161216)
    sampled = np.zeros((5000,len(sizes)),dtype=np.int16)
    for size in sorted(set(sizes)):
        ids = np.flatnonzero(np.asarray(sizes) == size)
        sampled[:,ids] = rng.multinomial(len(ids),np.full(len(ids),1./len(ids)),5000)
    return sampled


def paired_interval(g, values, use, percent):
    """Resample whole graphs within scale; recompute each sampled intersection."""
    groups = sorted({(r["nodes"],r["graph"]) for r in g})
    index = {k:i for i,k in enumerate(groups)}
    labels = [index[r["nodes"],r["graph"]] for r in g]
    valid = np.asarray(use, bool)
    if not valid.any():
        return [None]*3
    draw = resamples(tuple(size for size,_ in groups))
    numer = np.bincount(labels,weights=np.where(valid,values,0.))
    denom = np.bincount(labels,weights=valid.astype(float))
    n = draw @ denom
    sample = (draw @ numer)[n>0] / n[n>0]
    estimate = np.r_[numer.sum()/denom.sum(), np.quantile(sample,[.025,.975])]
    return 100*np.expm1(estimate) if percent else estimate


def paired_effects(rows):
    keys = ("task","stratum","selection","budget")
    for key, panel in group(rows,*keys).items():
        panel_groups = group(panel,"method")
        g = panel_groups["shared0",] + panel_groups["shared1",]
        percent = key[0] == "L-power" or key[1]=="1.0"
        field = "log_ratio" if percent else "delta_u" if key[1]=="0.0" else "cost"
        for method in ("MD","BT"):
            control = {r["case"]:r for r in panel_groups[method,]}
            if len(control)*2 != len(g):
                raise ValueError("Missing or duplicated baseline scores")
            c = [control[r["case"]] for r in g]
            good = [a["ok"] == b["ok"] == "True" for a,b in zip(g,c)]
            diff = [float(a[field])-float(b[field]) for a,b in zip(g,c)]
            effect,lo,hi = paired_interval(g,diff,good,percent)
            yield dict(**dict(zip(keys,key)),control=method,n=len(g),
                       graphs=len({r["graph"] for r in g}),shared=n_true(g,"success"),
                       reference=n_true(c,"success"),common=sum(good),cost=effect,lo=lo,hi=hi,
                       unit="%" if percent else "K" if field=="delta_u" else "score")


def report(folder):
    rows = read(folder/"designs.csv.gz")
    pairs = read(folder/"endpoints.csv.gz")
    for r in rows:
        r["stratum"] = r["weight"] or r["label"]
    write_csv(folder/"scores.csv",list(aggregate(rows)))
    write_csv(folder/"scale.csv",list(aggregate(rows,split_size=True)))
    write_csv(folder/"paired.csv",list(paired_effects(rows)))
    write_csv(folder/"functions.csv",list(endpoint_summary(pairs)))
    write_csv(folder/"transitions.csv",list(transitions(rows,pairs)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    report(parser.parse_args().folder)
