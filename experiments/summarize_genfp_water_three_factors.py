"""Verify and summarize the three locked single-variable comparisons."""

import argparse
import math
from pathlib import Path
from statistics import fmean, median

import torch

from run_neural_physarum_v2 import _write_json
from src.determinism import sha256_file
from summarize_np_water_causal import read
from train_genfp_water_three_factors import ARMS, COLD_EPOCHS, EPOCHS, SEEDS, TASKS
from train_np_water_anchors import SERVICE_TOL_M


SPLITS = {"id": 24, "ood42": 16, "stress": 12}
CONTRASTS = {"task_input": ("W", "A"), "feedback": ("A", "F"), "coverage": ("A", "C")}


def terminal_ok(r):
    return r["nom_max_deficit"] <= SERVICE_TOL_M


def path_stats(r):
    service = [t for t, p in enumerate(r["path"]) if terminal_ok(p)]
    best = min(service, key=lambda t: r["path"][t]["total"]) if service else None
    if (r["first_service"], r["best_service"]) != ((service[0] if service else None), best):
        raise ValueError("Stored service trajectory mismatch")
    if any(r["path"][-1][k] != r[k] for k in r["path"][-1]):
        raise ValueError("Terminal and path scores differ")
    if terminal_ok(r):
        return r["total"] / r["path"][best]["total"] - 1., r["nom_diss_kw"] / min(
            r["path"][t]["nom_diss_kw"] for t in service) - 1.
    return None


def per_arm(rs):
    served = [r for r in rs if terminal_ok(r)]
    first = [r["first_service"] for r in rs if r["first_service"] is not None]
    regain = [path_stats(r) for r in served]
    return {"n": len(rs), "service": len(served), "ever_service": len(first),
            "abandoned_service": len(first) - len(served), "median_first": median(first) if first else None,
            "service_rebound_gt2pct": sum(v[0] > .02 for v in regain),
            "median_service_rebound_pct": 100 * median(v[0] for v in regain) if regain else None,
            "power_rebound_gt2pct": sum(v[1] > .02 for v in regain),
            "median_power_rebound_pct": 100 * median(v[1] for v in regain) if regain else None}


def contrast(pairs):
    common = [(a, b) for a, b in pairs if terminal_ok(a) and terminal_ok(b)]
    logs = [math.log(b["total"] / a["total"]) for a, b in common]
    regain = [(path_stats(a), path_stats(b)) for a, b in common]
    return {"n": len(pairs), "common": len(common), "cost_geo_delta_pct": 100 * math.expm1(fmean(logs)) if logs else None,
            "treat_wins": sum(v < 0 for v in logs),
            "control": per_arm([a for a, _ in pairs]), "treatment": per_arm([b for _, b in pairs]),
            "common_rebound_gt2pct": [sum(v[i][0] > .02 for v in regain) for i in (0, 1)],
            "common_power_rebound_gt2pct": [sum(v[i][1] > .02 for v in regain) for i in (0, 1)]}


def read_runs(root, panels, arms, *, cold):
    panel_hash = sha256_file(panels)
    records = {}
    for s in SEEDS:
        records[s] = {mode: read(root / f"{mode}{s}" / "run.json") for mode in arms}
        a = records[s]["A"]
        for mode, r in records[s].items():
            selected = min(r["history"], key=lambda v: (-sum(v["service"]), fmean(v["log_ratio"])))
            for same in ("initial_sha256", "warm_sha256", "parameter_count", "batch_slots", "original_sha256", "tasks"):
                if r[same] != a[same]:
                    raise ValueError(f"Unmatched factor contrast: {same}")
            work = [b for epoch in r["batch_slots"] for b in epoch]
            epochs = COLD_EPOCHS if cold else EPOCHS
            if (r["arm"] != mode or r["seed"] != s or r.get("cold", False) != cold
                    or selected["epoch"] != r["best_epoch"]
                    or r["panel_sha256"] != panel_hash or r["checkpoint_sha256"] != sha256_file(root / f"{mode}{s}" / "best.pt")
                    or len(work) != epochs * 8 or [v["epoch"] for v in r["history"]] != list(range(epochs+1))
                    or (r["donor_slots_sha256"] != a["donor_slots_sha256"]) != (mode == "C")
                    or (mode != "F" and r["feedback_norm"] != 0.)):
                raise ValueError(f"Invalid run provenance: {mode}{s}")
            for split, n in SPLITS.items():
                rows = r["evaluations"][split]["rows"]
                if len(rows) != n * len(TASKS) or len({(p["weight"], p["graph_sha256"]) for p in rows}) != len(rows):
                    raise ValueError(f"Incomplete evaluation: {split}")
                for row in rows:
                    path_stats(row)
    return records


def paired_rows(records, contrast_arms, split, task):
    results = {}
    for seed, configs in records.items():
        a, b = [[r for r in configs[k]["evaluations"][split]["rows"] if r["weight"] == task] for k in contrast_arms]
        if [r["graph_sha256"] for r in a] != [r["graph_sha256"] for r in b]:
            raise ValueError("The factor contrast is not paired by graph and task")
        results[seed] = list(zip(a, b, strict=True))
    return results


def economics(metric, seeds):
    diffs = [r["treatment"]["service"] - r["control"]["service"] for r in seeds]
    costs = [r["cost_geo_delta_pct"] for r in seeds]
    if any(c is None for c in costs):
        return False
    return ((all(d >= 0 for d in diffs) and all(c < 0 for c in costs) and metric["cost_geo_delta_pct"] <= -2.)
            or (all(d >= 2 for d in diffs) and all(c <= 1. for c in costs)))


def run(args):
    records = read_runs(args.root, args.panels, args.arms, cold=args.cold)
    summaries = {}
    for name, arms in CONTRASTS.items():
        if not set(arms).issubset(args.arms):
            continue
        summaries[name] = {}
        for split in SPLITS:
            summaries[name][split] = {}
            for task in TASKS:
                data = paired_rows(records, arms, split, task)
                pooled = contrast([p for pairs in data.values() for p in pairs])
                seeds = {str(k): contrast(v) for k, v in data.items()}
                summaries[name][split][str(task)] = {"overall": pooled, "seeds": seeds,
                                                    "substantial": economics(pooled, seeds.values())}
    panel = torch.load(args.panels, map_location="cpu", weights_only=True)
    _write_json(args.out, {"contrasts": CONTRASTS, "summary": summaries, "records": records, "cold": args.cold,
                          "coverage": panel["diagnostics"], "panel_sha256": sha256_file(args.panels),
                          "summary_implementation_sha256": sha256_file(Path(__file__))})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--panels", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    p.add_argument("--cold", action="store_true")
    run(p.parse_args())
