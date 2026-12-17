"""Summarize paired exact-vs-tangent water observation training."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

import numpy as np


ARMS = ("tangent", "exact")
SEEDS = range(5)
SPLITS = {"id": 24, "ood42": 16}
VIEWS = ("5", "10", "15", "best_service")
SERVICE_TOL_M = 1e-4
PATH_FIELDS = ("total", "nom_max_deficit", "nom_diss_kw", "nom_min_pressure", "mean_n1_obj")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paired(rows_a, rows_b):
    a = {r["inputs_sha256"]: r for r in rows_a}
    b = {r["inputs_sha256"]: r for r in rows_b}
    if len(a) != len(rows_a) or len(b) != len(rows_b) or a.keys() != b.keys():
        raise ValueError("Paired water evaluations have different graph fingerprints")
    return a, b


def validate_evaluations(rows, expected_count, *, full_path):
    if len(rows) != expected_count:
        raise ValueError(f"Expected {expected_count} evaluation graphs, found {len(rows)}")
    paired(rows, rows)
    for row in rows:
        if full_path:
            path = row.get("path")
            if not isinstance(path, list) or len(path) != 16:
                raise ValueError("Full 16-state exact objective path missing")
            for score in path:
                if any(key not in score or not math.isfinite(score[key]) for key in PATH_FIELDS):
                    raise ValueError("Incomplete or nonfinite path score")
                if score["total"] <= 0 or score["nom_max_deficit"] < 0:
                    raise ValueError("Invalid path objective or pressure deficit")
            for step in (5, 10, 15):
                anchor = row.get("anchors", {}).get(str(step))
                if anchor is None or any(
                    not math.isfinite(anchor.get(key, float("nan")))
                    or not math.isclose(anchor[key], path[step][key], rel_tol=0, abs_tol=1e-10)
                    for key in PATH_FIELDS
                ):
                    raise ValueError(f"Anchor T{step} differs from exact path")
            eligible = [(score["total"], step) for step, score in enumerate(path)
                        if score["nom_max_deficit"] <= SERVICE_TOL_M]
            expected_step = min(eligible)[1] if eligible else None
            if row.get("best_service_step") != expected_step:
                raise ValueError("BEST_SERVICE step disagrees with exact path")
            best = row.get("best_service")
            if expected_step is None:
                if best is not None:
                    raise ValueError("BEST_SERVICE exists without a feasible path state")
            elif best is None or any(
                not math.isfinite(best.get(key, float("nan")))
                or not math.isclose(best[key], path[expected_step][key], rel_tol=0, abs_tol=1e-10)
                for key in PATH_FIELDS
            ):
                raise ValueError("BEST_SERVICE score differs from exact path")
        else:
            for score in [row.get("anchors", {}).get("15"), row.get("best_service")]:
                if score is not None and (
                    not math.isfinite(score.get("total", float("nan"))) or score["total"] <= 0
                    or not math.isfinite(score.get("nom_max_deficit", float("nan")))
                ):
                    raise ValueError("Invalid baseline hydraulic score")


def two_way_ci(values):
    values = np.asarray(values, dtype=float)
    seeds, graphs = values.shape
    if np.isinf(values).any():
        raise ValueError("Infinite paired effect")
    finite = np.isfinite(values)
    if not finite.any():
        return {"mean": None, "ci95": None}
    rng = np.random.default_rng(712101)
    si = rng.integers(seeds, size=(10000, seeds, 1))
    gi = rng.integers(graphs, size=(10000, 1, graphs))
    sampled = values[si, gi]
    counts = np.isfinite(sampled).sum(axis=(1, 2))
    means = np.nansum(sampled, axis=(1, 2))[counts > 0] / counts[counts > 0]
    return {"mean": float(np.nanmean(values)), "ci95": np.quantile(means, (0.025, 0.975)).tolist()}


def contrast(a, b, view, tol):
    def delivered(row):
        score = row["best_service"] if view == "best_service" else row["anchors"][view]
        if score and (not np.isfinite(score["total"]) or score["total"] <= 0
                      or not np.isfinite(score["nom_max_deficit"])):
            raise ValueError("Invalid hydraulic score")
        return score["total"] if score and score["nom_max_deficit"] <= tol else np.nan

    changes, cells, raw_delta, feasible_delta = [], [], [], []
    for rows_a, rows_b in zip(a, b, strict=True):
        indexed_a, indexed_b = paired(rows_a, rows_b)
        av = np.array([delivered(indexed_a[k]) for k in sorted(indexed_a)])
        bv = np.array([delivered(indexed_b[k]) for k in sorted(indexed_a)])
        af, bf = np.isfinite(av), np.isfinite(bv)
        cells.append(np.bincount(2 * ~af + ~bf, minlength=4))
        changes.append(100 * (av / bv - 1))
        feasible_delta.append(100 * (af.astype(int) - bf.astype(int)))
        if view != "best_service":
            raw_delta.append([100 * (indexed_a[k]["anchors"][view]["total"]
                                     / indexed_b[k]["anchors"][view]["total"] - 1)
                              for k in sorted(indexed_a)])
    return {
        "both_lhs_only_rhs_only_neither": np.sum(cells, axis=0).tolist(),
        "per_seed_cells": np.array(cells).tolist(),
        "per_seed_joint_service_cost_change_pct": [
            float(np.nanmean(row)) if np.isfinite(row).any() else None for row in changes
        ],
        "joint_service_cost_change_pct": two_way_ci(changes),
        "service_change_pp": two_way_ci(feasible_delta),
        "all_graph_cost_change_pct": two_way_ci(raw_delta) if raw_delta else None,
    }


def late_counts(runs, split, tol, start):
    counts = dict(eligible=0, total_rises=0, n1_rises=0, both_rise=0, loses_service=0)
    for run in runs:
        for graph in run["evaluations"][split]:
            path = graph["path"]
            if len(path) != 16:
                raise ValueError("Full exact objective path missing")
            for before, after in zip(path[start:start + 5], path[start + 1:start + 6], strict=True):
                if before["nom_max_deficit"] > tol:
                    continue
                counts["eligible"] += 1
                total_rise = after["total"] - before["total"] > max(1e-7, 1e-8 * abs(before["total"]))
                n1_rise = after["mean_n1_obj"] - before["mean_n1_obj"] > max(
                    1e-7, 1e-8 * abs(before["mean_n1_obj"]),
                )
                counts["total_rises"] += total_rise
                counts["n1_rises"] += n1_rise
                counts["both_rise"] += total_rise and n1_rise
                counts["loses_service"] += after["nom_max_deficit"] > tol
    return counts


def read_arm(root, arm, seed, epochs):
    folder = root / f"{arm}{seed}"
    run = read(folder / f"protocol_e{epochs}.json")
    expected = run["adapter"]["d_fail_ratio"] if arm == "exact" else None
    weights = folder / f"best_e{epochs}.pt"
    history = run["run"]
    if (run["seed"] != seed or run["pressure"] != "tangent" or run["hydraulic_fault_ratio"] != expected
            or run["updates"] != epochs * 8 or [r["epoch"] for r in history] != list(range(epochs + 1))
            or run["checkpoint_sha256"] != digest(weights)
            or not run["selection_refs_sha256"]):
        raise ValueError(f"Incomplete or mismatched run: {folder}")
    best = min(history, key=lambda row: (-row["service_t15"], row["mean_log_ratio_t15"]))
    if run["best_epoch"] != best["epoch"]:
        raise ValueError(f"Selection key and saved epoch differ: {folder}")
    if epochs == 105 and history[:36] != read_arm(root, arm, seed, 35)["run"]:
        raise ValueError(f"The 35- and 105-epoch checkpoints have different histories: {folder}")
    return run


def delivery(rows, views, tol):
    out = {}
    for view in views:
        scores = [row["best_service"] if view == "best_service" else row["anchors"][view]
                  for row in rows]
        feasible = [score for score in scores if score is not None and score["nom_max_deficit"] <= tol]
        out[view] = {
            "service": len(feasible), "n": len(rows),
            "mean_delivered_cost": fmean(score["total"] for score in feasible) if feasible else None,
            "mean_all_cost": fmean(score["total"] for score in scores) if view != "best_service" else None,
        }
    return out


def timing(runs, split, cases, arm):
    batches = [b for run in runs for b in run["telemetry"][split]]
    graphs = sum(b["graphs"] for b in batches)
    if graphs != cases * len(runs):
        raise ValueError("Missing or duplicate rollout telemetry")
    for b in batches:
        adapt, audit = b["adapt_gga"], b["audit_gga"]
        if (adapt["nominal_calls"] != 15 or adapt["n1_calls"] != (15 if arm == "exact" else 0)
                or adapt["other_calls"] != 0 or adapt["total_calls"] != 15 * (1 + (arm == "exact"))
                or audit["nominal_calls"] != 16 or audit["n1_calls"] != 16
                or audit["other_calls"] != 0 or audit["total_calls"] != 32
                or adapt["nominal_batch_scenarios"] * 16 != audit["nominal_batch_scenarios"] * 15
                or (arm == "exact" and adapt["n1_batch_scenarios"] * 16
                    != audit["n1_batch_scenarios"] * 15)):
            raise ValueError(f"Unexpected GGA schedule: {arm}, {split}")
    return {
        "batches": len(batches), "graphs": graphs,
        "adapt_seconds_per_graph": sum(b["adapt_seconds"] for b in batches) / graphs,
        "audit_seconds_per_graph": sum(b["audit_seconds"] for b in batches) / graphs,
        **{
            f"{stage}_{field}_per_batch": fmean(b[f"{stage}_gga"][field] for b in batches)
            for stage in ("adapt", "audit") for field in ("total_calls", "nominal_calls", "n1_calls")
        },
        **{
            f"{stage}_{field}_per_graph": sum(b[f"{stage}_gga"][field] for b in batches) / graphs
            for stage in ("adapt", "audit")
            for field in ("total_batch_scenarios", "nominal_batch_scenarios", "n1_batch_scenarios")
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, choices=(35, 105), default=105)
    parser.add_argument("--baselines", type=Path, required=True)
    args = parser.parse_args()
    lanes = {arm: [read_arm(args.root, arm, seed, args.epochs) for seed in SEEDS] for arm in ARMS}
    baseline = read(args.baselines)
    if baseline["fixed_scale"] != 0.75:
        raise ValueError("Expected the frozen Fixed(0.75) baseline")
    tol = SERVICE_TOL_M
    common = ("train_sha256", "selection_sha256", "refs_sha256", "selection_refs_sha256",
              "adapter", "anchors", "service_tolerance_m", "updates")
    reference = lanes["tangent"][0]
    result = {"epochs": args.epochs, "fixed_scale": baseline["fixed_scale"],
              "provenance": {"baseline_sha256": digest(args.baselines),
                             **{field: reference[field] for field in common}},
              "best_epochs": {arm: [r["best_epoch"] for r in runs] for arm, runs in lanes.items()},
              "checkpoint_sha256": {arm: [r["checkpoint_sha256"] for r in runs] for arm, runs in lanes.items()},
              "delivery": {}, "contrasts": {}, "late_steps": {}, "cost": {}}
    if reference["selection_sha256"] != baseline["validation_sha256"]:
        raise ValueError("Baseline validation set differs from training protocol")
    for filename, field in (("selection_refs.json", "selection_refs_sha256"), ("train_refs.json", "refs_sha256")):
        if digest(args.root / filename) != reference[field]:
            raise ValueError(f"Reference hash mismatch: {filename}")
    for t, e in zip(lanes["tangent"], lanes["exact"], strict=True):
        for field in ("seed", "initial_sha256"):
            if t[field] != e[field]:
                raise ValueError(f"Pairing mismatch {field}, seed={t['seed']}")
        for field in common:
            if t[field] != reference[field] or e[field] != reference[field]:
                raise ValueError(f"Protocol mismatch {field}, seed={t['seed']}")
    if reference["service_tolerance_m"] != tol:
        raise ValueError("Unexpected service tolerance")
    for split, cases in SPLITS.items():
        for arm in ARMS:
            for run in lanes[arm]:
                validate_evaluations(run["evaluations"][split], cases, full_path=True)
        for arm in ("unit", "fixed"):
            validate_evaluations(baseline["evaluations"][arm][split], cases, full_path=False)
        data = {arm: [run["evaluations"][split] for run in runs] for arm, runs in lanes.items()}
        data.update({arm: [baseline["evaluations"][arm][split]] * len(SEEDS) for arm in ("unit", "fixed")})
        for rows in [group for groups in data.values() for group in groups]:
            same, _ = paired(data["exact"][0], rows)
            if len(same) != cases:
                raise ValueError(f"Unexpected unique graph count: {split}")
        result["provenance"][f"{split}_graph_sha256"] = sorted(row["inputs_sha256"] for row in data["exact"][0])
        result["delivery"][split] = {
            arm: delivery([row for rows in (groups if arm in ARMS else groups[:1]) for row in rows],
                          VIEWS if arm in ARMS else ("15", "best_service"), tol)
            for arm, groups in data.items()
        }
        contrasts = {"exact_vs_tangent": {
            view: contrast(data["exact"], data["tangent"], view, tol)
            for view in VIEWS}}
        for arm in lanes:
            for ref in ("unit", "fixed"):
                contrasts[f"{arm}_vs_{ref}"] = {
                    view: contrast(data[arm], data[ref], view, tol) for view in ("15", "best_service")}
        result["contrasts"][split] = contrasts
        result["late_steps"][split] = {
            arm: {f"{start + 1}-{start + 5}": late_counts(runs, split, tol, start) for start in (5, 10)}
            for arm, runs in lanes.items()
        }
        result["cost"][split] = {arm: timing(runs, split, cases, arm) for arm, runs in lanes.items()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(args.out)
    print(args.out)


if __name__ == "__main__":
    main()
