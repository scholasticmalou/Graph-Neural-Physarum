"""Paired graph-by-seed analysis for Exchange-Law GenFP vs Mirror Unit/Fixed/Dyn7/1-hop."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import analyze_genfp_factorized as ana


def _load_rows(path: Path, seeds: list[int]):
    reps = ana._load_seed_reports(path, seeds)
    return [r["transfer_val"] for r in reps], [float(r["best_train_val_objective"]) for r in reps]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mirror-sweep", type=Path, required=True)
    parser.add_argument("--exchange-sweep", type=Path, required=True)
    parser.add_argument("--exchange-gnn-dir", type=Path, required=True)
    parser.add_argument("--dyn7-dir", type=Path, required=True)
    parser.add_argument("--neighborhood-dir", type=Path, default=None)
    parser.add_argument("--seeds", type=str, default="0,1,2,3,4")
    parser.add_argument("--alpha-key", type=str, default="exchange_ref_1.5")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    m_sw = json.loads(args.mirror_sweep.read_text(encoding="utf-8"))
    e_sw = json.loads(args.exchange_sweep.read_text(encoding="utf-8"))

    unit_rows = [m_sw["scales"]["unit"]["transfer_val"]]
    fix15_rows = [m_sw["scales"]["fixed_1.5"]["transfer_val"]]
    eref_rows = [e_sw["scales"][args.alpha_key]["transfer_val"]]
    egnn_rows, egnn_tv = _load_rows(args.exchange_gnn_dir, seeds)
    dyn7_rows, dyn7_tv = _load_rows(args.dyn7_dir, seeds)

    comps = {
        "exch_ref_vs_mirror_unit": ana._compare(eref_rows, unit_rows),
        "exch_ref_vs_mirror_fixed15": ana._compare(eref_rows, fix15_rows),
        "exch_gnn_vs_exch_ref": ana._compare(egnn_rows, eref_rows),
        "exch_gnn_vs_mirror_unit": ana._compare(egnn_rows, unit_rows),
        "exch_gnn_vs_mirror_fixed15": ana._compare(egnn_rows, fix15_rows),
        "exch_gnn_vs_dyn7": ana._compare(egnn_rows, dyn7_rows),
    }
    nb_tv = None
    if args.neighborhood_dir is not None:
        nb_rows, nb_tv = _load_rows(args.neighborhood_dir, seeds)
        comps["exch_gnn_vs_neighborhood"] = ana._compare(egnn_rows, nb_rows)

    for title, comp in comps.items():
        ana._print_table(title, comp)

    payload = {
        "seeds": seeds,
        "alpha_key": args.alpha_key,
        "train_val_objectives": {
            "mirror_unit": float(m_sw["scales"]["unit"]["train_val_objective"]),
            "mirror_fixed_1.5": float(m_sw["scales"]["fixed_1.5"]["train_val_objective"]),
            args.alpha_key: float(e_sw["scales"][args.alpha_key]["train_val_objective"]),
            "dyn7_per_seed": dyn7_tv,
            "exchange_gnn_per_seed": egnn_tv,
            "neighborhood_per_seed": nb_tv,
        },
        "comparisons": comps,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved Exchange-Law analysis -> {args.out}")


if __name__ == "__main__":
    main()
