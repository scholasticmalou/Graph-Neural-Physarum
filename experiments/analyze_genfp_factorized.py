"""Aggregate and gate factorized GenFP validation & main-table experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_genfp_factorized as fac


def _extract_matrix(seed_rows_list: List[List[dict]], stratum: str):
    """Return totals, trial counts, and graph identities in canonical order."""
    identities, totals, trials = None, [], []
    for rows in seed_rows_list:
        selected = [r for r in rows if stratum == "all" or r["density"] == stratum]
        by_key = {(r["density"], r["size"], r["index"]): r for r in selected}
        if not by_key or len(selected) != len(by_key):
            raise ValueError(f"Missing or duplicate graph rows in {stratum}")
        keys = sorted(by_key)
        current = tuple((k, by_key[k]["inputs_sha256"]) for k in keys)
        if identities is not None and current != identities:
            raise ValueError(f"Graph identity mismatch across seeds in {stratum}")
        identities = current
        totals.append([float(by_key[k]["total"]) for k in keys])
        trials.append([float(sum(by_key[k]["tries"])) for k in keys])
    return np.asarray(totals), np.asarray(trials), identities


def _compare(a_rows_list: List[List[dict]], b_rows_list: List[List[dict]]) -> Dict[str, dict]:
    """Compare candidate A against baseline B across dense, sparse, and all strata."""
    # If B has 1 deterministic run and A has S seeds, broadcast B to S seeds.
    if len(b_rows_list) == 1 and len(a_rows_list) > 1:
        b_rows_list = b_rows_list * len(a_rows_list)
    if len(a_rows_list) == 1 and len(b_rows_list) > 1:
        a_rows_list = a_rows_list * len(b_rows_list)
    if not a_rows_list or len(a_rows_list) != len(b_rows_list):
        raise ValueError("Expected aligned seed counts or a single deterministic control")
    out = {}
    for stratum in ("dense", "sparse", "all"):
        a_tot, a_tri, a_ids = _extract_matrix(a_rows_list, stratum)
        b_tot, b_tri, b_ids = _extract_matrix(b_rows_list, stratum)
        if a_ids != b_ids:
            raise ValueError(f"Graph identity mismatch between compared runs in {stratum}")
        keys = [key for key, _ in a_ids]
        sizes = np.array([key[1] for key in keys])
        st = fac._paired_stats(a_tot, b_tot, sizes)
        st["mean_trials_a"] = float(a_tri.mean())
        st["mean_trials_b"] = float(b_tri.mean())
        # Per-seed tail regressions (worst graph per seed)
        rel_sg = 100.0 * (a_tot / b_tot - 1.0)
        st["per_seed_max_pct"] = [float(x) for x in rel_sg.max(axis=1).tolist()]
        st["per_seed_gt_2pct"] = [int(x) for x in (rel_sg > 2.0).sum(axis=1).tolist()]
        st["per_seed_gt_5pct"] = [int(x) for x in (rel_sg > 5.0).sum(axis=1).tolist()]
        st["any_seed_graph_gt_2pct"] = int((rel_sg > 2.0).sum())
        st["any_seed_graph_gt_5pct"] = int((rel_sg > 5.0).sum())
        st["per_graph_mean_pct"] = [
            {
                "density": k[0],
                "size": k[1],
                "index": k[2],
                "rel_pct": float(100.0 * (a_tot[:, i].mean() / b_tot[:, i].mean() - 1.0)),
                "per_seed_rel_pct": [float(x) for x in rel_sg[:, i].tolist()],
            }
            for i, k in enumerate(keys)
        ]
        out[stratum] = st
    return out


def _print_table(title: str, comp: Dict[str, dict]) -> None:
    print(f"\n=== {title} ===")
    for stratum in ("dense", "sparse", "all"):
        c = comp[stratum]
        seeds_str = ", ".join(f"{x:+.3f}%" for x in c["per_seed_mean_pct"])
        print(
            f"  [{stratum:6s}] mean={c['mean_rel_pct']:+.3f}% med={c['median_rel_pct']:+.3f}% "
            f"CI95=[{c['ci95_pct'][0]:+.3f}%, {c['ci95_pct'][1]:+.3f}%] "
            f"wins={c['graph_wins']}/{c['graphs']} | "
            f"P90={c['p90_rel_pct']:+.2f}% P95={c['p95_rel_pct']:+.2f}% max={c['max_rel_pct']:+.2f}% "
            f"(>2%:{c['gt_2pct_regressions']}, >5%:{c['gt_5pct_regressions']}, sg>5%:{c['any_seed_graph_gt_5pct']}) | "
            f"trials={c['mean_trials_a']:.1f} vs {c['mean_trials_b']:.1f}"
        )
        print(f"           per-seed: [{seeds_str}] (seed_wins={c['seed_wins']}/{len(c['per_seed_mean_pct'])})")


def _load_seed_reports(base_dir: Path, seeds: List[int]) -> List[dict]:
    reports = []
    for s in seeds:
        p = base_dir / f"seed{s}" / "transfer_val_metrics.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}")
        report = json.loads(p.read_text(encoding="utf-8"))
        if report["seed"] != s:
            raise ValueError(f"Seed identity mismatch in {p}")
        reports.append(report)
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--stage", required=True, choices=("global", "relative"))
    parser.add_argument("--seeds", type=str, default="0,1,2,3,4")
    parser.add_argument("--rel-dir", type=str, default="factorized_relative")
    parser.add_argument("--global-winner", type=str, default=None, help="fixed_3 or learned_global")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    sweep = json.loads((args.run_root / "sweep_fixed" / "fixed_scale_sweep.json").read_text(encoding="utf-8"))
    best_fixed_scale = sweep["selected_on_train_val"]["scale"]
    best_fixed_key = f"fixed_{best_fixed_scale:g}"

    unit_rows = [sweep["scales"]["unit"]["transfer_val"]]
    fixed_rows = [sweep["scales"][best_fixed_key]["transfer_val"]]
    lg_reports = _load_seed_reports(args.run_root / "learned_global", seeds)
    lg_rows = [r["transfer_val"] for r in lg_reports]

    fixed_vs_unit = _compare(fixed_rows, unit_rows)
    lg_vs_unit = _compare(lg_rows, unit_rows)
    lg_vs_fixed = _compare(lg_rows, fixed_rows)

    _print_table(f"{best_fixed_key} vs unit", fixed_vs_unit)
    _print_table("learned_global (5 seeds) vs unit", lg_vs_unit)
    _print_table(f"learned_global (5 seeds) vs {best_fixed_key}", lg_vs_fixed)

    payload = {
        "best_fixed_scale": best_fixed_scale,
        "train_val_objectives": {
            "unit": sweep["scales"]["unit"]["train_val_objective"],
            best_fixed_key: sweep["scales"][best_fixed_key]["train_val_objective"],
            "learned_global_per_seed": [r["best_train_val_objective"] for r in lg_reports],
        },
        "fixed_vs_unit": fixed_vs_unit,
        "learned_global_vs_unit": lg_vs_unit,
        "learned_global_vs_fixed": lg_vs_fixed,
    }

    if args.stage == "relative":
        rel_reports = _load_seed_reports(args.run_root / args.rel_dir, seeds)
        rel_rows = [r["transfer_val"] for r in rel_reports]
        winner = args.global_winner
        if winner is None:
            gm = rel_reports[0]["global_meta"]
            winner = f"fixed_{gm['scale']:g}" if gm["kind"] == "fixed" else "learned_global"
        parent_rows = [sweep["scales"][winner]["transfer_val"]] if winner.startswith("fixed_") else lg_rows

        rel_vs_unit = _compare(rel_rows, unit_rows)
        rel_vs_parent = _compare(rel_rows, parent_rows)
        _print_table(f"factorized_relative (5 seeds, parent={winner}) vs unit", rel_vs_unit)
        _print_table(f"factorized_relative (5 seeds) vs frozen {winner}", rel_vs_parent)

        # Evaluate strict replacement gates
        g1_dense = rel_vs_unit["dense"]["mean_rel_pct"] < 0.0
        g1_sparse = rel_vs_unit["sparse"]["mean_rel_pct"] < 0.0
        g1_ci = rel_vs_unit["all"]["ci95_pct"][1] < 0.0
        g1_seeds = rel_vs_unit["all"]["seed_wins"] == len(seeds)
        g1_tail = rel_vs_unit["all"]["any_seed_graph_gt_5pct"] == 0
        gate1_pass = bool(g1_dense and g1_sparse and g1_ci and g1_seeds and g1_tail)

        g2_all = rel_vs_parent["all"]["mean_rel_pct"] < 0.0 and rel_vs_parent["all"]["ci95_pct"][1] < 0.0
        g2_sparse_not_worse = rel_vs_parent["sparse"]["mean_rel_pct"] <= 0.05
        g2_seeds = rel_vs_parent["all"]["seed_wins"] >= max(len(seeds) - 1, 1)
        gate2_pass = bool(g2_all and g2_sparse_not_worse and g2_seeds)

        payload["relative"] = {
            "global_winner": winner,
            "train_val_per_seed": [r["best_train_val_objective"] for r in rel_reports],
            "vs_unit": rel_vs_unit,
            "vs_frozen_global": rel_vs_parent,
            "gates": {
                "gate1_transfer_vs_unit": {
                    "pass": gate1_pass,
                    "dense_neg": g1_dense,
                    "sparse_neg": g1_sparse,
                    "all_ci95_upper_neg": g1_ci,
                    "all_seeds_win": g1_seeds,
                    "zero_gt5pct_tail": g1_tail,
                },
                "gate2_relative_over_global": {
                    "pass": gate2_pass,
                    "all_neg_and_ci95_upper_neg": g2_all,
                    "sparse_non_regressing": g2_sparse_not_worse,
                    "reproducible_seeds": g2_seeds,
                },
                "promote_to_main_table": bool(gate1_pass and gate2_pass),
            },
        }
        print(
            f"\n=== GATE VERDICT ===\n"
            f"  Gate 1 (transfer vs unit): {gate1_pass}\n"
            f"  Gate 2 (relative > frozen {winner}): {gate2_pass}\n"
            f"  Promote to 6-suite main table: {gate1_pass and gate2_pass}"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved analysis -> {args.out}")


if __name__ == "__main__":
    main()
