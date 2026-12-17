"""Locked Step-1 paired gate comparison: Fixed1.5 vs Dyn7 (pointwise) vs Capacity vs 1-hop Neighborhood."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import analyze_genfp_factorized as ana


def _load_method_rows(path: Path, seeds: list[int]) -> tuple[list[list[dict]], list[float]]:
    reports = ana._load_seed_reports(path, seeds)
    return [r["transfer_val"] for r in reports], [float(r["best_train_val_objective"]) for r in reports]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep-json", type=Path, required=True)
    parser.add_argument("--dyn7-dir", type=Path, required=True)
    parser.add_argument("--capacity-dir", type=Path, required=True)
    parser.add_argument("--neighborhood-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=str, default="0,1,2,3,4")
    parser.add_argument("--fixed-key", type=str, default="fixed_1.5")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    sweep = json.loads(args.sweep_json.read_text(encoding="utf-8"))
    unit_rows = [sweep["scales"]["unit"]["transfer_val"]]
    fixed_rows = [sweep["scales"][args.fixed_key]["transfer_val"]]

    dyn7_rows, dyn7_tv = _load_method_rows(args.dyn7_dir, seeds)
    cap_rows, cap_tv = _load_method_rows(args.capacity_dir, seeds)
    nb_rows, nb_tv = _load_method_rows(args.neighborhood_dir, seeds)

    comparisons = {
        "fixed_vs_unit": ana._compare(fixed_rows, unit_rows),
        "dyn7_vs_unit": ana._compare(dyn7_rows, unit_rows),
        "dyn7_vs_fixed": ana._compare(dyn7_rows, fixed_rows),
        "capacity_vs_unit": ana._compare(cap_rows, unit_rows),
        "capacity_vs_fixed": ana._compare(cap_rows, fixed_rows),
        "capacity_vs_dyn7": ana._compare(cap_rows, dyn7_rows),
        "neighborhood_vs_unit": ana._compare(nb_rows, unit_rows),
        "neighborhood_vs_fixed": ana._compare(nb_rows, fixed_rows),
        "neighborhood_vs_dyn7": ana._compare(nb_rows, dyn7_rows),
        "neighborhood_vs_capacity": ana._compare(nb_rows, cap_rows),
    }

    for title, comp in comparisons.items():
        ana._print_table(title, comp)

    # Locked pre-registered Step-1 dual gate:
    # Neighborhood must beat BOTH Dyn7 (pointwise) AND Capacity (matched param count),
    # with statistically significant sparse improvement, dense non-regression, seed reproducibility,
    # and zero >5% regressions vs unit.
    nb_u = comparisons["neighborhood_vs_unit"]
    nb_f = comparisons["neighborhood_vs_fixed"]
    nb_d = comparisons["neighborhood_vs_dyn7"]
    nb_c = comparisons["neighborhood_vs_capacity"]
    d_u = comparisons["dyn7_vs_unit"]

    gate_vs_dyn7 = {
        "sparse_mean_neg": bool(nb_d["sparse"]["mean_rel_pct"] < 0.0),
        "sparse_ci95_upper_neg": bool(nb_d["sparse"]["ci95_pct"][1] < 0.0),
        "dense_non_regressing": bool(nb_d["dense"]["mean_rel_pct"] <= 0.05),
        "all_mean_neg_and_ci95_upper_neg": bool(nb_d["all"]["mean_rel_pct"] < 0.0 and nb_d["all"]["ci95_pct"][1] < 0.0),
        "seed_wins_all_ge_4": bool(nb_d["all"]["seed_wins"] >= max(len(seeds) - 1, 1)),
        "seed_wins_sparse_ge_4": bool(nb_d["sparse"]["seed_wins"] >= max(len(seeds) - 1, 1)),
    }
    gate_vs_dyn7["pass"] = all(gate_vs_dyn7.values())

    gate_vs_capacity = {
        "sparse_mean_neg": bool(nb_c["sparse"]["mean_rel_pct"] < 0.0),
        "sparse_ci95_upper_neg": bool(nb_c["sparse"]["ci95_pct"][1] < 0.0),
        "dense_non_regressing": bool(nb_c["dense"]["mean_rel_pct"] <= 0.05),
        "all_mean_neg_and_ci95_upper_neg": bool(nb_c["all"]["mean_rel_pct"] < 0.0 and nb_c["all"]["ci95_pct"][1] < 0.0),
        "seed_wins_all_ge_4": bool(nb_c["all"]["seed_wins"] >= max(len(seeds) - 1, 1)),
        "seed_wins_sparse_ge_4": bool(nb_c["sparse"]["seed_wins"] >= max(len(seeds) - 1, 1)),
    }
    gate_vs_capacity["pass"] = all(gate_vs_capacity.values())

    gate_safety = {
        "beats_unit_dense_sparse": bool(nb_u["dense"]["mean_rel_pct"] < 0.0 and nb_u["sparse"]["mean_rel_pct"] < 0.0),
        "beats_unit_all_5_of_5_seeds": bool(nb_u["all"]["seed_wins"] == len(seeds)),
        "zero_gt5pct_vs_unit": bool(nb_u["all"]["any_seed_graph_gt_5pct"] == 0),
        "beats_fixed_all_ci95_neg": bool(nb_f["all"]["mean_rel_pct"] < 0.0 and nb_f["all"]["ci95_pct"][1] < 0.0),
        "tail_max_not_worse_than_dyn7_by_0_5pct": bool(
            nb_u["all"]["max_rel_pct"] <= d_u["all"]["max_rel_pct"] + 0.5
        ),
    }
    gate_safety["pass"] = all(gate_safety.values())

    promote = bool(gate_vs_dyn7["pass"] and gate_vs_capacity["pass"] and gate_safety["pass"])

    payload = {
        "seeds": seeds,
        "fixed_key": args.fixed_key,
        "train_val_objectives": {
            "unit": float(sweep["scales"]["unit"]["train_val_objective"]),
            args.fixed_key: float(sweep["scales"][args.fixed_key]["train_val_objective"]),
            "dyn7_per_seed": dyn7_tv,
            "capacity_per_seed": cap_tv,
            "neighborhood_per_seed": nb_tv,
        },
        "comparisons": comparisons,
        "gates": {
            "vs_dyn7": gate_vs_dyn7,
            "vs_capacity": gate_vs_capacity,
            "safety": gate_safety,
            "promote_neighborhood_to_real_eval": promote,
        },
    }

    print("\n=== STEP-1 LOCKED DUAL GATE VERDICT ===")
    print(f"  Neighborhood vs Dyn7 (pointwise): {gate_vs_dyn7['pass']} -> {gate_vs_dyn7}")
    print(f"  Neighborhood vs Capacity (same #params): {gate_vs_capacity['pass']} -> {gate_vs_capacity}")
    print(f"  Safety & Transfer vs Unit/Fixed: {gate_safety['pass']} -> {gate_safety}")
    print(f"  PROMOTE TO REAL-NET EVAL: {promote}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved Step-1 gate report -> {args.out}")


if __name__ == "__main__":
    main()
