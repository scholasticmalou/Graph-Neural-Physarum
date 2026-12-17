"""Verify paired experiment artifacts and summarize their per-graph scores."""

import argparse
import json
from pathlib import Path
from statistics import fmean, median

from run_neural_physarum_v2 import _write_json
from src.determinism import sha256_file


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def paired_index(rows, key):
    indexed = {key(row): row for row in rows}
    require(len(indexed) == len(rows), "Duplicate graph identity")
    return indexed


def water_service(rows, other, view):
    key = lambda row: row["inputs_sha256"]
    a, b = paired_index(rows, key), paired_index(other, key)
    require(a.keys() == b.keys(), "Water fingerprints disagree")

    def value(row):
        state = row["anchors"]["15"] if view == "last" else row["best_service"]
        return state["total"] if state is not None and state["nom_max_deficit"] <= 1e-4 else None

    cells = [0, 0, 0, 0]
    deltas = []
    for k in a:
        lhs, rhs = value(a[k]), value(b[k])
        cells[2 * (lhs is None) + (rhs is None)] += 1
        if lhs is not None and rhs is not None:
            deltas.append(100 * (lhs / rhs - 1))
    return cells, deltas


def summarize_water(root):
    baseline = read(root / "baselines.json")
    arms = {}
    for label, lane, epoch in (("zero280", "zero", 35), ("tangent280", "tangent", 35),
                               ("tangent840", "tangent", 105)):
        runs = []
        for seed in range(5):
            folder = root / f"{lane}{seed}"
            row = read(folder / f"protocol_e{epoch}.json")
            require(row["seed"] == seed and row["pressure"] == lane and row["updates"] == epoch * 8,
                    "Wrong water protocol or training budget")
            require(len(row["run"]) == epoch + 1 and row["run"][-1]["epoch"] == epoch,
                    "Incomplete water history")
            require(row["selection_sha256"] == baseline["validation_sha256"], "Water selection sets differ")
            require(row["checkpoint_sha256"] == sha256_file(folder / f"best_e{epoch}.pt"),
                    "Water weight fingerprint mismatch")
            runs.append(row)
        arms[label] = runs
    for zero, short, long in zip(*arms.values(), strict=True):
        for field in ("initial_sha256", "refs_sha256", "train_sha256", "selection_sha256",
                      "adapter", "anchors", "service_tolerance_m"):
            require(zero[field] == short[field] == long[field], f"Water pairing differs at {field}")
        require(short["run"] == long["run"][:36], "Pressure runs do not share their first 280 updates")

    contrasts = {}
    passes = True
    for lhs, rhs in (("tangent280", "zero280"), ("tangent840", "tangent280"),
                     ("tangent840", "unit"), ("tangent840", "fixed")):
        parts = {}
        for split in ("id", "ood42"):
            parts[split] = {}
            for view in ("last", "best"):
                samples = [water_service(run["evaluations"][split],
                                         arms[rhs][i]["evaluations"][split] if rhs in arms else
                                         baseline["evaluations"][rhs][split], view)
                           for i, run in enumerate(arms[lhs])]
                counts = [sum(v) for v in zip(*(counts for counts, _ in samples), strict=True)]
                changes = [v for _, values in samples for v in values]
                effect = fmean(changes) if changes else None
                parts[split][view] = {
                    "cells_both_lhs_rhs_neither": counts, "mean_joint_cost_delta_pct": effect,
                    "per_seed_mean_joint_cost_delta_pct": [fmean(v) if v else None for _, v in samples],
                }
                if rhs in ("unit", "fixed"):
                    passes &= counts[1] >= counts[2] and effect is not None and effect <= 0.0
        contrasts[f"{lhs}_vs_{rhs}"] = parts
    return {"real_water_gate": bool(passes), "fixed_scale": baseline["fixed_scale"],
            "fixed_validation_scores": baseline["validation_scores"],
            "best_epochs": {k: [r["best_epoch"] for r in v] for k, v in arms.items()},
            "parts": contrasts, "arm_evaluations": arms, "baselines": baseline}


def summarize_linear(root):
    probe = read(root / "probe.json")
    mode = probe["intervention"]
    dev, formal, selected_epochs = {}, {}, {}
    for seed in range(5):
        parent = root if seed < 2 else root / "accelerated"
        dirs = [parent / label / f"seed{seed}" for label in ("base", mode)]
        runs = [read(folder / "protocol.json") for folder in dirs]
        forms = [read(folder / "formal.json") for folder in dirs]
        for lane, run, form, folder in zip(("base", mode), runs, forms, dirs, strict=True):
            require(run["seed"] == seed and form["seed"] == seed, "Wrong linear seed")
            require(run["variant"]["stability_intervention"] == lane, "Wrong linear arm")
            model = run["models"]["3"]
            require(model["history"][-1]["epoch"] == 35, "Incomplete linear training")
            require(model["checkpoint_sha256"] == form["checkpoint_sha256"] ==
                    sha256_file(folder / "rung3" / "best.pt"), "Linear checkpoint differs")
        base, candidate = runs
        for field in ("initial_sha256", "selection_sha256", "task", "source_sha256"):
            require(base[field] == candidate[field], f"Linear pairing differs at {field}")
        require((base["training_sha256"] != candidate["training_sha256"]) == (mode == "sparse"),
                "Unexpected change to linear training data")
        if mode == "sparse":
            require(len(set(candidate["sparse_indices"])) == 48, "Wrong sparse replacement count")
        selected_epochs[str(seed)] = [r["models"]["3"]["best_epoch"] for r in runs]
        for split in ("regression_48", "fresh_iid_48"):
            bas, cand = [paired_index(r["evaluations"]["3"][split], lambda row: row["inputs_sha256"]) for r in runs]
            require(bas.keys() == cand.keys(), "Linear development graph fingerprints differ")
            for key, row in bas.items():
                other = cand[key]
                require(row["density"] == other["density"], "Development strata differ")
                dev.setdefault(f'{split}_{row["density"]}', []).append((seed, row, other))

        require(forms[0]["archive_sha256"] == forms[1]["archive_sha256"] and
                forms[0]["historical_sha256"] == forms[1]["historical_sha256"], "Formal archive mismatch")
        index = lambda row: (row["group"], row["key"], row["idx"])
        bas, cand = (paired_index(f["records"], index) for f in forms)
        require(bas.keys() == cand.keys(), "Linear formal graphs disagree")
        for key, row in bas.items():
            other = cand[key]
            require(all(row[k] == other[k] for k in ("reference", "inputs_sha256", "archive_inputs_sha256")),
                    "Formal input or reference differs")
            label = row["key"] if row["group"] == "synthetic" else row["group"]
            formal.setdefault(label, []).append((seed, row, other))

    def summarize(groups, use_reference):
        report = {}
        for label, rows in groups.items():
            report[label] = {}
            for t in ("5", "10", "15"):
                paired = [(seed, a["checkpoints"][t], b["checkpoints"][t], a.get("reference"))
                          for seed, a, b in rows]
                deltas = [100 * (b["objective"] / a["objective"] - 1) for _, a, b, _ in paired]
                rt = {
                    "seed_graphs": len(paired), "mean_paired_cost_delta_pct": fmean(deltas),
                    "candidate_wins": sum(v < 0 for v in deltas),
                    "per_seed_mean_paired_cost_delta_pct": [
                        fmean(val for val, row in zip(deltas, paired, strict=True) if row[0] == seed)
                        for seed in range(5)],
                    "median_tv_pct": [100 * median(row[i]["final_share_tv"] for row in paired) for i in (1, 2)],
                }
                if use_reference:
                    rt["mean_gap_vs_reference_pct"] = [
                        fmean(100 * (row[i]["objective"] / row[3] - 1) for row in paired) for i in (1, 2)]
                report[label][t] = rt
        return report

    return {"probe": probe, "intervention": mode, "best_epochs": selected_epochs,
            "development": summarize(dev, False), "formal": summarize(formal, True)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--water-only", action="store_true")
    args = parser.parse_args()
    result = {"water": summarize_water(args.run_directory / "water")}
    if not args.water_only:
        result["linear"] = summarize_linear(args.run_directory / "linear")
    _write_json(args.output, result)


if __name__ == "__main__":
    main()
