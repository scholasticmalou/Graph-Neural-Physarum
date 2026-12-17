"""Pair the frozen material forks and report gradient-share diagnostics."""

import argparse
import json
import math
from pathlib import Path
from statistics import fmean, median

import numpy as np


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def match(r,p):
    return all(v["nom_max_deficit"]<=1e-4 for v in r[p].values())


def rel(r,key):
    return math.log(r[key]["broad"]["total"]/r[key]["old"]["total"])


def dir_summary(rows):
    use = [r for r in rows if r["moves"]["equal"]>1e-8 and r["start"]["nom_max_deficit"]<=1e-4
           and match(r,"full") and match(r,"equal")]
    moves = [r["moves"] for r in use]
    f = [rel(r,"full") for r in use]
    d = [rel(r,"equal") for r in use]
    needed = [i for i,x in enumerate(f) if x>1e-8]
    graph = {}
    for r,x in zip(use,d,strict=True):
        graph.setdefault(r["topology"],[]).append(x)
    vals = np.array([fmean(x) for x in graph.values()])
    rng = np.random.default_rng(11423)
    boot = vals[rng.integers(len(vals),size=(10000,len(vals)))].mean(-1)
    return {"all":len(rows),"common":len(use),"full_service":{k:sum(r["full"][k]["nom_max_deficit"]<=1e-4
            for r in rows) for k in ("old","broad")},
            "full_delta_pct":100*math.expm1(fmean(f)),"equal_delta_pct":100*math.expm1(fmean(d)),
            "equal_topology_ci95_pct":(100*np.expm1(np.quantile(boot,[.025,.975]))).tolist(),
            "full_broad_wins":sum(x<-1e-8 for x in f),"equal_broad_wins":sum(x<-1e-8 for x in d),
            "full_broad_losses":len(needed),"equal_broad_losses":sum(x>1e-8 for x in d),
            "full_losses_still_equal_losses":sum(d[i]>1e-8 for i in needed),
            "full_losses_broad_smaller":sum(moves[i]["broad"] < moves[i]["old"]-1e-10 for i in needed),
            "full_losses_broad_smaller_equal_no_loss":sum(d[i]<=1e-8 and
                                                     moves[i]["broad"]<moves[i]["old"]-1e-10 for i in needed),
            "median_move_pct":{k:100*median(r[k] for r in moves) for k in ("old","broad","equal")},
            "median_material_cosine":median(r["direction_cosine"] for r in use)}


def grad_summary(d):
    g = d["clipped_norm_sums"]
    level = g["bad_total"]+g["other_total"]
    pressure = g["bad_pressure"]+g["other_pressure"]
    return {"bad_group_norm_pct":100*g["bad_total"]/level,
            "bad_pressure_vs_group_norm_pct":100*g["bad_pressure"]/level,
            "any_pressure_vs_group_norm_pct":100*pressure/level,
            "bad_pressure_share_of_pressure_pct":100*g["bad_pressure"]/pressure,
            "bad_pressure_vs_joint_pct":100*g["bad_pressure"]/g["joint"],
            "pooled_pressure_vs_late_cosine":d["pooled_clipped_pressure_vs_late"],
            "pooled_pressure_vs_wide_triple_cosine":d["pooled_clipped_pressure_vs_triple_late"],
            "pressure_projection":d["bad_pressure_signed_projection_on_late"],
            "bad_still_unserved":d["bad_still_unserved"],"clipped_updates":sum(b["clip_factor"]<1. for b in d["batches"])}


def run(root):
    r = [x for s in (0,1) for x in read(root/f"direction{s}.json")["rows"]]
    if len(r)!=336 or len({(x["topology"],x["seed"],x["owner"],x["step"]) for x in r})!=336:
        raise ValueError("Missing or repeated replay states")
    pieces = {"all":r}
    for step in (2,3,4):
        pieces[f"T{step}"] = [x for x in r if x["step"]==step]
    for owner in ("old","broad"):
        pieces[owner] = [x for x in r if x["owner"]==owner]
    for panel in ("B","X"):
        pieces[panel] = [x for x in r if x["cell"].startswith(panel)]
    for cell in ("B22_3_60","B42_3_60","X22_3_60","X42_3_60"):
        pieces[cell] = [x for x in r if x["cell"]==cell]
    return {"direction":{k:dir_summary(v) for k,v in pieces.items()},
            "gradient":{f"{s}_{e}":grad_summary(read(root/f"g{s}_{e}.json"))
                        for s in (0,1) for e in (0,12,24)}}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    a = p.parse_args()
    a.out.write_text(json.dumps(run(a.root),indent=2,allow_nan=False)+"\n",encoding="utf-8")
