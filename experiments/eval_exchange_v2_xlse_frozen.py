"""Reproducible frozen-weight verification of material-share-weighted participation normalization (B).

Evaluates frozen ExchangeStrengthGNN v2 checkpoints (seeds 0-4) under the FIXED exchange operator
comparing ONLY:
  - `unweighted`:      centered score s_c with mean(s_c) == 0
  - `x_lse_conserved`: s = s_c - logsumexp(log(x) + s_c), yielding exact W' = W / Z^2 and sum_i x_i exp(s_i) == 1

Archives source SHA-256, checkpoint/weight SHA-256, per-graph/per-seed metrics, and paired stats vs
Mirror-Unit, Mirror-Fixed 1.5, Exchange-Ref (1.5), and Dyn7.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import analyze_genfp_factorized as ana
import run_genfp as runner
import run_genfp_factorized as fac
from src.determinism import enable_strict_determinism, model_weights_sha256, sha256_file
from src.genfp_exchange import ExchangeStrengthGNN, run_exchange_genfp
from src.transport_feedback import LinearTransportFeedback


DTYPE = torch.float64


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2-dir", type=Path, required=True)
    parser.add_argument("--mirror-sweep", type=Path, required=True)
    parser.add_argument("--exchange-sweep", type=Path, required=True)
    parser.add_argument("--dyn7-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=str, default="0,1,2,3,4")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    det = enable_strict_determinism(0)
    device = torch.device("cpu")
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    items = fac._load_transfer_val_items(device)
    adapter = LinearTransportFeedback(gamma=0.5, lambda_fail=0.5)

    m_sw = json.loads(args.mirror_sweep.read_text(encoding="utf-8"))
    e_sw = json.loads(args.exchange_sweep.read_text(encoding="utf-8"))
    unit_rows = [m_sw["scales"]["unit"]["transfer_val"]]
    fix15_rows = [m_sw["scales"]["fixed_1.5"]["transfer_val"]]
    eref_rows = [e_sw["scales"]["exchange_ref_1.5"]["transfer_val"]]
    dyn7_rows = [r["transfer_val"] for r in ana._load_seed_reports(args.dyn7_dir, seeds)]

    ckpt_hashes = {}
    for s in seeds:
        p = args.v2_dir / f"seed{s}" / "policy.pt"
        saved = torch.load(p, map_location="cpu", weights_only=True)
        ckpt_hashes[str(s)] = {"checkpoint_sha256": sha256_file(p), "weight_sha256": saved["weight_sha256"]}

    source_hashes = {
        name: sha256_file(ROOT / "src" / f"{name}.py")
        for name in ("genfp_exchange", "genfp_rollout", "genfp_factorized", "material_coordinates", "transport_feedback")
    }
    source_hashes["eval_script"] = sha256_file(Path(__file__))

    results = {}
    raw_rows = {}
    with torch.no_grad():
        for norm_mode in ("unweighted", "x_lse_conserved"):
            seed_rows = []
            for s in seeds:
                saved = torch.load(args.v2_dir / f"seed{s}" / "policy.pt", map_location="cpu", weights_only=True)
                model = ExchangeStrengthGNN(
                    width=int(saved["width"]),
                    alpha_0=float(saved["alpha_0"]),
                    kappa=float(saved["kappa"]),
                    use_node_participation=bool(saved.get("use_node_participation", True)),
                    node_log_bound=float(saved.get("node_log_bound", 0.5)),
                    max_local_log=saved.get("max_local_log", 1.0),
                    participation_norm=norm_mode,
                ).to(device=device, dtype=DTYPE)
                model.load_state_dict(saved["state_dict"], strict=True)
                assert model_weights_sha256(model) == saved["weight_sha256"]
                model.eval()
                rows_s = []
                for it in items:
                    g_obj = it["graph"]
                    shares0 = runner._initial(adapter, g_obj)
                    res = run_exchange_genfp(
                        adapter, g_obj, shares0, steps=15,
                        exchange_policy=model.bind_rollout(g_obj),
                        alpha_0=model.alpha_0, warm_start=False, step_scale_mode="span",
                    )
                    rows_s.append({
                        "density": it["density"],
                        "size": it["size"],
                        "index": it["index"],
                        "inputs_sha256": it["inputs_sha256"],
                        "total": float(res.last.feedback.objective.item()),
                        "tries": [int(t.trials) for t in res.trace],
                        "statuses": [t.status for t in res.trace],
                    })
                seed_rows.append(rows_s)
            raw_rows[norm_mode] = seed_rows
            results[norm_mode] = {
                "vs_unit": ana._compare(seed_rows, unit_rows),
                "vs_fixed15": ana._compare(seed_rows, fix15_rows),
                "vs_exch_ref": ana._compare(seed_rows, eref_rows),
                "vs_dyn7": ana._compare(seed_rows, dyn7_rows),
            }
            print(f"\n=== FIXED-OPERATOR FROZEN V2 ({norm_mode}) ===", flush=True)
            for den in ("dense", "sparse", "all"):
                cu = results[norm_mode]["vs_unit"][den]
                cd = results[norm_mode]["vs_dyn7"][den]
                print(
                    f"  [{den:6s}] vs_unit={cu['mean_rel_pct']:+.3f}% CI95=[{cu['ci95_pct'][0]:+.3f}%, {cu['ci95_pct'][1]:+.3f}%] | "
                    f"vs_dyn7={cd['mean_rel_pct']:+.3f}% (seeds={[round(x, 3) for x in cd['per_seed_mean_pct']]}) | "
                    f"tri={cu['mean_trials_a']:.1f}",
                    flush=True,
                )

    results["x_lse_vs_unweighted"] = ana._compare(raw_rows["x_lse_conserved"], raw_rows["unweighted"])
    print("\n=== PAIRED: x_lse_conserved vs unweighted (same frozen weights, fixed operator) ===")
    for den in ("dense", "sparse", "all"):
        c = results["x_lse_vs_unweighted"][den]
        print(
            f"  [{den:6s}] mean={c['mean_rel_pct']:+.3f}% CI95=[{c['ci95_pct'][0]:+.3f}%, {c['ci95_pct'][1]:+.3f}%] "
            f"wins={c['graph_wins']}/{c['graphs']} sw={c['seed_wins']}/5 "
            f"seeds={[round(x, 3) for x in c['per_seed_mean_pct']]} tri={c['mean_trials_a']:.1f} vs {c['mean_trials_b']:.1f}"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({
            "schema": "genfp_exchange_xlse_frozen_v1",
            "warm_start": False,
            "step_scale_mode": "span",
            "seeds": seeds,
            "determinism": det,
            "source_sha256": source_hashes,
            "checkpoint_hashes": ckpt_hashes,
            "comparisons": results,
            "per_seed_rows": raw_rows,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved reproducible B frozen archive -> {args.out}")


if __name__ == "__main__":
    main()
