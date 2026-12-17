"""Paired analysis for Water feas_norm selection across Unit, Fixed1.5, Pointwise, Capacity, Neighborhood.

Strictly reports terminal state (`last`) and best verified feasible iterate (`best_service`) separately.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _load_seed_reports(base_dir: Path, seeds: list[int]) -> list[dict]:
    reps = []
    for s in seeds:
        p = base_dir / f"seed{s}" / "transfer_val_metrics.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}")
        r = json.loads(p.read_text(encoding="utf-8"))
        if int(r["seed"]) != s:
            raise ValueError(f"Seed mismatch in {p}")
        reps.append(r)
    return reps


def _canonical_rows(rows: list[dict]):
    by_k = {(r["size"], int(r["index"])): r for r in rows}
    if len(by_k) != len(rows):
        raise ValueError("Duplicate water graph keys")
    keys = sorted(by_k)
    ids = tuple((k, by_k[k]["inputs_sha256"]) for k in keys)
    return [by_k[k] for k in keys], ids


def _compare_water(a_list: list[list[dict]], b_list: list[list[dict]], *, mode: str) -> dict:
    if len(b_list) == 1 and len(a_list) > 1:
        b_list = b_list * len(a_list)
    if len(a_list) == 1 and len(b_list) > 1:
        a_list = a_list * len(b_list)
    assert len(a_list) == len(b_list) and len(a_list) > 0

    S = len(a_list)
    a_can = [_canonical_rows(r) for r in a_list]
    b_can = [_canonical_rows(r) for r in b_list]
    ids = a_can[0][1]
    for _, cur in a_can + b_can:
        if cur != ids:
            raise ValueError("Water graph identity mismatch")
    G = len(ids)

    feas_a = np.zeros((S, G), dtype=bool)
    feas_b = np.zeros((S, G), dtype=bool)
    tot_a = np.full((S, G), np.nan, dtype=np.float64)
    tot_b = np.full((S, G), np.nan, dtype=np.float64)
    tri_a = np.zeros((S, G), dtype=np.float64)
    tri_b = np.zeros((S, G), dtype=np.float64)

    for s in range(S):
        for g in range(G):
            ra, rb = a_can[s][0][g], b_can[s][0][g]
            tri_a[s, g] = float(sum(ra["tries"]))
            tri_b[s, g] = float(sum(rb["tries"]))
            if mode == "last":
                feas_a[s, g] = bool(ra["feasible"])
                feas_b[s, g] = bool(rb["feasible"])
                tot_a[s, g] = float(ra["total"])
                tot_b[s, g] = float(rb["total"])
            elif mode == "best_service":
                feas_a[s, g] = bool(ra["best_service_feasible"])
                feas_b[s, g] = bool(rb["best_service_feasible"])
                if ra["best_service_total"] is not None:
                    tot_a[s, g] = float(ra["best_service_total"])
                if rb["best_service_total"] is not None:
                    tot_b[s, g] = float(rb["best_service_total"])
            else:
                raise ValueError(mode)

    # For `last`, all entries are finite; for `best_service`, compute objective gap on jointly feasible pairs.
    valid_pair = np.isfinite(tot_a) & np.isfinite(tot_b)
    rel_sg = np.where(valid_pair, 100.0 * (tot_a / tot_b - 1.0), np.nan)
    per_seed_mean = [float(np.nanmean(rel_sg[s])) if np.any(valid_pair[s]) else float("nan") for s in range(S)]
    per_graph_mean = np.array([
        float(np.nanmean(rel_sg[:, g])) if np.any(valid_pair[:, g]) else np.nan for g in range(G)
    ])
    finite_g = per_graph_mean[np.isfinite(per_graph_mean)]
    rng = np.random.default_rng(20261207)
    if len(finite_g) > 0:
        boots = rng.choice(finite_g, size=(4000, len(finite_g)), replace=True).mean(axis=1)
        ci95 = [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]
    else:
        ci95 = [float("nan"), float("nan")]

    return {
        "mode": mode,
        "graphs": G,
        "seeds": S,
        "feas_rate_a_pct": float(100.0 * feas_a.mean()),
        "feas_rate_b_pct": float(100.0 * feas_b.mean()),
        "feas_per_seed_a_pct": [float(100.0 * feas_a[s].mean()) for s in range(S)],
        "jointly_feasible_pairs": int(valid_pair.sum()),
        "total_pairs": int(S * G),
        "mean_rel_pct": float(np.nanmean(finite_g)) if len(finite_g) else float("nan"),
        "median_rel_pct": float(np.nanmedian(finite_g)) if len(finite_g) else float("nan"),
        "ci95_pct": ci95,
        "graph_wins": int((finite_g < 0.0).sum()),
        "compared_graphs": int(len(finite_g)),
        "p90_rel_pct": float(np.quantile(finite_g, 0.90)) if len(finite_g) else float("nan"),
        "max_rel_pct": float(finite_g.max()) if len(finite_g) else float("nan"),
        "per_seed_mean_pct": per_seed_mean,
        "seed_wins": int(sum(1 for x in per_seed_mean if np.isfinite(x) and x < 0.0)),
        "mean_trials_a": float(tri_a.mean()),
        "mean_trials_b": float(tri_b.mean()),
    }


def _print_row(title: str, st: dict) -> None:
    seeds_str = ", ".join(f"{x:+.2f}%" for x in st["per_seed_mean_pct"])
    feas_str = ", ".join(f"{x:.1f}%" for x in st["feas_per_seed_a_pct"])
    print(
        f"  [{st['mode']:12s}] {title:28s}: feas={st['feas_rate_a_pct']:5.1f}% vs {st['feas_rate_b_pct']:5.1f}% | "
        f"mean={st['mean_rel_pct']:+.3f}% med={st['median_rel_pct']:+.3f}% "
        f"CI95=[{st['ci95_pct'][0]:+.3f}%, {st['ci95_pct'][1]:+.3f}%] "
        f"wins={st['graph_wins']}/{st['compared_graphs']} max={st['max_rel_pct']:+.2f}% | "
        f"tri={st['mean_trials_a']:.1f} vs {st['mean_trials_b']:.1f}"
    )
    print(f"                 per-seed gap=[{seeds_str}] (wins={st['seed_wins']}/{st['seeds']}) | per-seed feas=[{feas_str}]")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep-json", type=Path, required=True)
    parser.add_argument("--pw-dir", type=Path, required=True)
    parser.add_argument("--cap-dir", type=Path, required=True)
    parser.add_argument("--nb-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=str, default="0,1,2,3,4")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    sw = json.loads(args.sweep_json.read_text(encoding="utf-8"))
    u_rows = [sw["scales"]["unit"]["transfer_val"]]
    f_rows = [sw["scales"]["fixed_1.5"]["transfer_val"]]
    pw_reps = _load_seed_reports(args.pw_dir, seeds)
    cap_reps = _load_seed_reports(args.cap_dir, seeds)
    nb_reps = _load_seed_reports(args.nb_dir, seeds)

    pw_rows = [r["transfer_val"] for r in pw_reps]
    cap_rows = [r["transfer_val"] for r in cap_reps]
    nb_rows = [r["transfer_val"] for r in nb_reps]

    pairs = [
        ("fixed_1.5 vs unit", f_rows, u_rows),
        ("pointwise vs unit", pw_rows, u_rows),
        ("pointwise vs fixed_1.5", pw_rows, f_rows),
        ("capacity vs unit", cap_rows, u_rows),
        ("capacity vs fixed_1.5", cap_rows, f_rows),
        ("capacity vs pointwise", cap_rows, pw_rows),
        ("neighborhood vs unit", nb_rows, u_rows),
        ("neighborhood vs fixed_1.5", nb_rows, f_rows),
        ("neighborhood vs pointwise", nb_rows, pw_rows),
        ("neighborhood vs capacity", nb_rows, cap_rows),
    ]

    out = {"seeds": seeds, "selection_summary": {}, "last": {}, "best_service": {}}
    for name, reps in (("pointwise", pw_reps), ("capacity", cap_reps), ("neighborhood", nb_reps)):
        out["selection_summary"][name] = [
            {
                "seed": r["seed"],
                "best_val_feas_rate": r.get("best_train_val_feas_rate"),
                "best_val_norm_obj": r.get("best_train_val_norm_objective"),
                "best_val_raw_obj": r.get("best_train_val_objective"),
                "selected_epoch": r.get("selected_epoch"),
            }
            for r in reps
        ]

    for mode in ("last", "best_service"):
        print(f"\n=== WATER 24-GRAPH TRANSFER VALIDATION ({mode.upper()}) ===")
        for label, a, b in pairs:
            st = _compare_water(a, b, mode=mode)
            out[mode][label] = st
            _print_row(label, st)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Water feas_norm analysis -> {args.out}")


if __name__ == "__main__":
    main()
