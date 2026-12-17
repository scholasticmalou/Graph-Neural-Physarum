"""Pair D1 by immutable topology, checkpoint, head condition, and task."""

import argparse
import json
import math
from pathlib import Path
from statistics import fmean, median

import numpy as np


PANELS = ("independent", "original")
SPLITS = ("id", "ood")
WEIGHTS = (0., .5)
ARMS = ("probe", "zero")
VIEWS = ("e24", "late_best")
TOL = 1e-4


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def verify_training(root):
    result = {}
    for seed in (0, 1):
        by_arm = [read(root / f"{arm}{seed}" / "train.json") for arm in ARMS]
        for key in ("initial", "schedule", "panels", "anchors", "reference_hashes", "exposure_per_topology_head"):
            if by_arm[0][key] != by_arm[1][key]:
                raise ValueError(f"Unequal paired {key} in seed {seed}")
        for arm, q in zip(ARMS, by_arm, strict=True):
            if (q["arm"], q["seed"], q["updates"], q["anchors"]) != (arm, seed, 384, [5,10,15]):
                raise ValueError("Training identity or budget mismatch")
            if q["exposure_per_topology_head"] != {"nominal": 12, "n1": 12, "original_W1_nominal": 24}:
                raise ValueError("Training exposure mismatch")
            seen = np.zeros((2, 2, 64), dtype=int)
            for epoch, order in enumerate(q["schedule"], 1):
                if q["history"][epoch]["updates"] != epoch * 16 or len(order) != 16:
                    raise ValueError("Wrong number of updates")
                seen_epoch = np.zeros_like(seen)
                for h, t, ids in order:
                    if len(ids) != 8 or len(set(ids)) != 8:
                        raise ValueError("Not a pure eight-topology batch")
                    seen_epoch[h, t, ids] += 1
                if (not (seen_epoch.sum(1) == 1).all() or not (seen_epoch.sum(2) == 32).all()
                        or not np.array_equal(seen_epoch[0], seen_epoch[1])):
                    raise ValueError("Wrong per-epoch head/task exposure")
                seen += seen_epoch
            if not (seen == 12).all():
                raise ValueError("Wrong per-topology cumulative exposure")
            best = min(q["history"][20:], key=lambda r: r["selection"])["epoch"]
            if q["best_epoch"] != best:
                raise ValueError("Invalid validation-only checkpoint")
            result[f"{arm}{seed}"] = {"best_epoch": best, "updates": q["updates"],
                                     "seconds": q["elapsed_s"], "hashes": q["hash"],
                                     "validation_e24": q["history"][24]["cells"]}
    return result


def served(row):
    return row["scores"][-1]["nom_max_deficit"] <= TOL


def graph_reference_eval(raw, head, weight):
    cells = [c for c in raw["cells"] if c["head"] == head and c["weight"] == weight]
    if len(cells) != 1:
        raise ValueError("Multiple, or absent, rows for the same head and weight")
    cell = cells[0]
    index = {r["graph"]: r for r in cell["rows"]}
    if len(index) != len(cell["rows"]) or len(index) != (24 if raw["split"] == "id" else 16):
        raise ValueError("Duplicate or missing test topology")
    return index, cell.get("usage")


def aggregate(rows):
    last = [r["scores"][-1] for r in rows]
    covered = [s for r,s in zip(rows,last,strict=True) if r["available_failures"] > 0]
    common = [s for r,s in zip(rows,last,strict=True) if served(r)]
    rebound = []
    for r in rows:
        sequence = r["scores"]
        if served(r) and len(sequence) > 1:
            rebound.append(sequence[-1]["total"] / min(s["total"] for s in sequence
                                                      if s["nom_max_deficit"] <= TOL) - 1.)
    return {"n": len(rows), "served": len(common), "nom_obj_mean_served": fmean(s["nom_obj"] for s in common)
            if common else None, "nom_diss_mean_served": fmean(s["nom_diss_kw"] for s in common)
            if common else None, "nom_deficit_max": max(s["nom_max_deficit"] for s in last),
            "n1_obj_mean": fmean(s["mean_n1_obj"] for s in last),
            "n1_diss_mean": fmean(s["mean_n1_diss_kw"] for s in last),
            "n1_service_mean": fmean(s["n1_service_rate"] for s in covered) if covered else None,
            "n1_deficit_max": max((s["n1_max_deficit"] for s in covered), default=None),
            "n1_deficit_mean_worst": fmean(s["n1_max_deficit"] for s in covered) if covered else None,
            "total_objective_mean": fmean(s["total"] for s in last),
            "median_cumulative_move": median(r["cumulative_move"] for r in rows),
            "median_net_move": median(r["net_move"] for r in rows),
            "n1_covered_graphs": len(covered), "available_failures": sum(r["available_failures"] for r in rows),
            "excluded_pipes": sum(r["excluded_pipes"] for r in rows),
            "rebound_above_2pct": sum(v > .02 for v in rebound), "rebound_n": len(rebound),
            "median_rebound_pct": (100*median(rebound)) if rebound else None}


def pct_ratio(log_ratios):
    return math.expm1(fmean(log_ratios)) * 100 if log_ratios else None


def compare(a, b):
    if a.keys() != b.keys():
        raise ValueError("Cannot pair mismatched test graphs")
    full, common = [], []
    for g in a:
        p,q = a[g],b[g]
        if any(p[k] != q[k] for k in ("available_failures", "excluded_pipes", "graph")):
            raise ValueError("Mismatched fault sets or topology")
        if len(p["scores"]) > 1 and len(q["scores"]) > 1:
            for f in ("nom_obj", "nom_diss_kw", "nom_max_deficit", "mean_n1_obj", "total"):
                if not math.isclose(p["scores"][0][f], q["scores"][0][f], rel_tol=1e-8, abs_tol=1e-8):
                    raise ValueError(f"Unmatched exact initial score: {f}")
        pscore,qscore = p["scores"][-1],q["scores"][-1]
        full.append((g, pscore, qscore))
        if served(p) and served(q):
            common.append((g, pscore, qscore))
    return full, common


def differences(a, b):
    full, common = compare(a, b)
    out = {"a": aggregate(list(a.values())), "b": aggregate(list(b.values())), "common_service": len(common)}
    curves = {}
    for name, scores in (("all", full), ("common", common)):
        out[name] = {}
        for metric in ("total", "nom_obj", "nom_diss_kw", "mean_n1_obj"):
            ratios = {g: math.log(p[metric]/q[metric]) for g,p,q in scores if min(p[metric], q[metric]) > 0}
            curves[f"{name}/{metric}"] = ratios
            out[name][metric] = {"geo_pct": pct_ratio(list(ratios.values())), "n": len(ratios),
                                 "delta": fmean(p[metric]-q[metric] for _,p,q in scores) if scores else None}
    return out, curves


def paired_intervals(curves):
    result = {}
    rng = np.random.default_rng(71025)
    for key in curves[0]:
        ids = sorted(set().union(*(c[key].keys() for c in curves)))
        if not ids:
            continue
        points = np.array([fmean(c[key][g] for c in curves if g in c[key]) for g in ids])
        boot = points[rng.integers(0, points.size, (6000, points.size))].mean(1)
        result[key] = {"topologies": len(ids), "geo_pct": float(np.expm1(points.mean())*100),
                       "ci95_pct": (np.expm1(np.quantile(boot, [.025, .975]))*100).tolist()}
    return result


def checked(path, *, panel, split, arm, seed, sha=None):
    d = read(path)
    if (d["panel"], d["split"], d["arm"], d["seed"]) != (panel, split, arm, seed):
        raise ValueError(f"Wrong evaluation identity for {path}")
    if sha is not None and d["weight_sha256"] != sha:
        raise ValueError(f"Wrong evaluated checkpoint {path}")
    return d


def cells(root, manifest):
    for view in VIEWS:
        for panel in PANELS:
            for split in SPLITS:
                unit = checked(root / f"ref_{panel}_{split}_unit.json", panel=panel,
                               split=split, arm="unit", seed=0)
                trained, archive = {}, {}
                for seed in (0, 1):
                    archive[seed] = checked(root / f"ref_{panel}_{split}_probe{seed}.json", panel=panel,
                                            split=split, arm="archived_probe", seed=seed)
                    for arm in ARMS:
                        tag = f"{arm}{seed}"
                        trained[arm,seed] = checked(root / tag / f"{view}_{panel}_{split}.json", panel=panel,
                                                     split=split, arm=arm, seed=seed,
                                                     sha=manifest[tag]["hashes"][view+".pt"])
                if {r["panel_sha256"] for r in (*trained.values(), *archive.values(), unit)} != {unit["panel_sha256"]}:
                    raise ValueError("Diverged evaluation panel")
                for head in (0,1):
                    for w in WEIGHTS:
                        by_seed, intervals, accounting = [], {}, {}
                        unit_rows,_ = graph_reference_eval(unit,head,w)
                        for seed in (0,1):
                            probe, p_usage = graph_reference_eval(trained["probe",seed],head,w)
                            zero, z_usage = graph_reference_eval(trained["zero",seed],head,w)
                            comparisons = {"probe_vs_zero": (probe,zero), "probe_vs_unit": (probe,unit_rows)}
                            if not w:
                                orig,_ = graph_reference_eval(archive[seed],head,w)
                                comparisons["probe_vs_archived"] = (probe,orig)
                            trial = {"seed": seed}
                            for name,(lhs,rhs) in comparisons.items():
                                trial[name], data = differences(lhs,rhs)
                                intervals.setdefault(name,[]).append(data)
                            by_seed.append(trial)
                            accounting[str(seed)] = {"probe": p_usage, "zero": z_usage}
                        if not w:
                            for s in by_seed:
                                r = s["probe_vs_archived"]
                                cost = r["common"]["nom_obj"]["geo_pct"]
                                s["passes_gate"] = r["a"]["served"] >= r["b"]["served"] and cost is not None and cost <= 2.
                        else:
                            for s in by_seed:
                                r = s["probe_vs_zero"]
                                cost = r["all"]["mean_n1_obj"]["geo_pct"]
                                p, q = r["a"], r["b"]
                                s["passes_gate"] = (cost is not None and cost < 0. and p["served"] >= q["served"]
                                                    and p["n1_service_mean"] + 1e-12 >= q["n1_service_mean"]
                                                    and p["n1_deficit_max"] <= q["n1_deficit_max"] + 1e-8)
                        unit_calc = [r for row in unit_rows.values() for r in row["scored_attempts"]]
                        if any(s["failures"] for r in unit_rows.values() for s in r["trace"]):
                            raise ValueError("Unit trial failures require separate solver accounting")
                        gga = sum(r["gga"]["total_batch_scenarios"] for r in unit_calc)
                        accounting["unit"] = {"forward_batch_scenarios": gga, "objective_adjoint_rhs": 2*gga,
                                              "all_trials": sum(r["attempts"] for r in unit_rows.values()),
                                              "wall_seconds": sum(r["seconds"] for r in unit_rows.values())}
                        yield {"panel": panel, "split": split, "head": head, "weight": w, "view": view,
                               "seedwise": by_seed, "intervals": {n: paired_intervals(c) for n,c in intervals.items()},
                               "pass_both_seeds": all(r["passes_gate"] for r in by_seed), "accounting": accounting}


def summarize(root, out):
    runs = verify_training(root)
    result = list(cells(root, runs))
    main = [r for r in result if r["view"] == "e24" and r["panel"] == "independent"]
    nominal = [r for r in main if not r["weight"]]
    fault = [r for r in main if r["weight"] and r["head"]]
    if len(result) != 32 or len(nominal) != 4 or len(fault) != 2:
        raise ValueError("Incomplete evidence matrix")
    result_pack = {"runs": runs, "gate_nominal": all(r["pass_both_seeds"] for r in nominal),
                   "gate_fault_alt": all(r["pass_both_seeds"] for r in fault), "cells": result,
                   "bench": read(root / "bench.json")}
    write(out, result_pack)
    for r in main:
        ref = "probe_vs_zero" if r["weight"] else "probe_vs_archived"
        metric = "all/mean_n1_obj" if r["weight"] else "common/nom_obj"
        comp = r["intervals"][ref].get(metric)
        print(r["split"], r["head"], r["weight"], "pass:", r["pass_both_seeds"], "contrast:", comp,
              flush=True)
    print("Gate:", result_pack["gate_nominal"], result_pack["gate_fault_alt"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    summarize(a.root, a.out)
