"""Frozen-weight channel localization for ExchangeStrengthGNN v2 (Suite A 0.5/0.5, 48 graphs, 5 seeds).

Evaluates 4 exact frozen ablations on the same trained v2 checkpoints:
  - full_v2:    global participation s_i ON  + local line-graph pair z_ij ON
  - part_only:  global participation s_i ON  + local pair z_ij OFF (zeroed)
  - local_only: global participation s_i OFF + local pair z_ij ON
  - ref_only:   both OFF (exact Exchange-Ref 1.5)

Reports:
  1. Dense / sparse / all paired comparisons vs Mirror-Unit, Exchange-Ref, and Dyn7 (per-seed + seed 0 detail),
  2. Exact boundary hits, active counts, and boundary releases per rollout,
  3. Exact solver trial counts and backtracking rejection cause breakdown.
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
from src.determinism import enable_strict_determinism, model_weights_sha256
from src.genfp_exchange import ExchangeStrengthGNN, LineGraphAdjacency, material_exchange_step
from src.genfp_factorized import _universal_dynamics_features
from src.genfp_rollout import Backtracking
from src.transport_feedback import LinearTransportFeedback


DTYPE = torch.float64
BOX_TOL = 1e-10


@torch.no_grad()
def _compute_ablation_W(
    model: ExchangeStrengthGNN,
    chart,
    shares: torch.Tensor,
    feats: torch.Tensor,
    lg: LineGraphAdjacency,
    mode: str,
) -> tuple[torch.Tensor, dict]:
    mask = chart.edge_mask[0]
    valid_idx = torch.nonzero(mask, as_tuple=False).flatten()
    x_v = shares[0].detach().double()[valid_idx]
    W_ref = model.alpha_0 * (x_v[:, None] * x_v[None, :])
    W_ref.fill_diagonal_(0.0)
    stats = {"s_std": 0.0, "s_max": 0.0, "loc_std": 0.0, "loc_max": 0.0}
    if mode == "ref_only":
        return W_ref, stats

    param = model.edge_encoder[0].weight
    obs = feats[0, valid_idx].to(param)
    h = model.edge_encoder(obs)

    if mode in ("full_v2", "part_only") and model.part_head is not None:
        raw_s = model.part_head(h).flatten().double()
        s = model.node_log_bound * (raw_s - raw_s.mean()).tanh()
        s = s - s.mean()
        W_base = W_ref * (s[:, None] + s[None, :]).exp()
        W_base.fill_diagonal_(0.0)
        stats["s_std"] = float(s.std().item()) if len(s) > 1 else 0.0
        stats["s_max"] = float(s.abs().max().item())
    else:
        W_base = W_ref

    if mode in ("full_v2", "local_only") and len(lg.pair_i) > 0:
        hi, hj = h[lg.pair_i], h[lg.pair_j]
        pair_in = torch.cat((0.5 * (hi + hj), (hi - hj).abs()), dim=-1)
        z_ij = model.pair_head(pair_in).flatten().double()
        beta_ij = (1.0 + model.kappa * lg.scale_factor).log()
        if model.max_local_log is not None:
            beta_ij = beta_ij.clamp_max(model.max_local_log)
        log_mult = beta_ij * z_ij.tanh()
        stats["loc_std"] = float(log_mult.std().item()) if len(log_mult) > 1 else 0.0
        stats["loc_max"] = float(log_mult.abs().max().item())
        W = W_base.clone()
        pi, pj = lg.pair_i, lg.pair_j
        w_loc = W_base[pi, pj] * log_mult.exp()
        W[pi, pj] = w_loc
        W[pj, pi] = w_loc
        return W, stats
    return W_base, stats


@torch.no_grad()
def _eval_graph_ablation(adapter, graph, model: ExchangeStrengthGNN, mode: str, *, steps: int = 15) -> tuple[dict, dict]:
    chart = adapter.coordinates(graph)
    atol = 1e-10
    shares = runner._initial(adapter, graph)
    fb = adapter.evaluate_for_update(shares, graph, material_atol=atol)
    lg = LineGraphAdjacency(graph)
    bt = Backtracking()
    state = None
    mask = chart.edge_mask[0]
    lo_v = chart.lower[0].double()[mask]
    hi_v = chart.upper.clamp_max(1.0)[0].double()[mask]

    prev_at_lo = shares[0].double()[mask] <= lo_v + BOX_TOL
    prev_at_hi = shares[0].double()[mask] >= hi_v - BOX_TOL

    tries, statuses = [], []
    rej_solver, rej_gain, rej_nondec, rej_armijo = 0, 0, 0, 0
    hits_lo, hits_hi, rel_lo, rel_hi = 0, 0, 0, 0
    s_max_list, loc_max_list = [], []

    for _ in range(steps):
        g, left = fb.share_benefit, fb.left_share_benefit
        g_max = (g if left is None else left)[chart.edge_mask].max().item()
        span = g_max - g[chart.edge_mask].min().item()
        eta0 = bt.initial_scale / span if span > 1e-15 else bt.initial_scale
        feats, state = _universal_dynamics_features(chart, shares, fb, state)
        W, st_w = _compute_ablation_W(model, chart, shares, feats, lg, mode)
        s_max_list.append(st_w["s_max"])
        loc_max_list.append(st_w["loc_max"])

        status = "exhausted"
        step_trials = 0
        for i in range(bt.max_trials):
            step_trials = i + 1
            eta = eta0 * (bt.shrink ** i)
            try:
                cand = material_exchange_step(chart, shares, g, W, left_share_benefit=left, eta=eta, input_atol=atol)
                y = cand.shares
                if (y - shares).abs().max().item() <= 2e-12:
                    status = "stationary"
                    break
                ev = adapter.evaluate_for_update(y, graph, material_atol=atol)
            except Exception:
                rej_solver += 1
                continue
            delta = chart.to_shares(ev.native_design) - chart.to_shares(fb.native_design)
            gain = fb.directional_gain(delta).item()
            old, new = fb.objective.item(), ev.objective.item()
            if gain <= 0.0:
                rej_gain += 1
            elif new >= old:
                rej_nondec += 1
            elif new > old - bt.armijo * gain:
                rej_armijo += 1
            else:
                yv = y[0].double()[mask]
                at_lo = yv <= lo_v + BOX_TOL
                at_hi = yv >= hi_v - BOX_TOL
                hits_lo += int((at_lo & ~prev_at_lo).sum().item())
                hits_hi += int((at_hi & ~prev_at_hi).sum().item())
                rel_lo += int((~at_lo & prev_at_lo).sum().item())
                rel_hi += int((~at_hi & prev_at_hi).sum().item())
                prev_at_lo, prev_at_hi = at_lo, at_hi
                shares, fb = y, ev
                status = "accepted"
                break
        tries.append(step_trials)
        statuses.append(status)
        if status != "accepted":
            break

    final_at_lo = int(prev_at_lo.sum().item())
    final_at_hi = int(prev_at_hi.sum().item())
    row = {
        "total": float(fb.objective.item()),
        "tries": tries,
        "statuses": statuses,
    }
    diag = {
        "trials": int(sum(tries)),
        "rej_solver": rej_solver,
        "rej_gain": rej_gain,
        "rej_nondec": rej_nondec,
        "rej_armijo": rej_armijo,
        "hits_lo": hits_lo,
        "hits_hi": hits_hi,
        "rel_lo": rel_lo,
        "rel_hi": rel_hi,
        "final_at_lo": final_at_lo,
        "final_at_hi": final_at_hi,
        "mean_s_max": float(np.mean(s_max_list)),
        "mean_loc_max": float(np.mean(loc_max_list)),
    }
    return row, diag


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2-dir", type=Path, required=True)
    parser.add_argument("--mirror-sweep", type=Path, required=True)
    parser.add_argument("--dyn7-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=str, default="0,1,2,3,4")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    enable_strict_determinism(0)
    device = torch.device("cpu")
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    items = fac._load_transfer_val_items(device)
    adapter = LinearTransportFeedback(gamma=0.5, lambda_fail=0.5)

    m_sw = json.loads(args.mirror_sweep.read_text(encoding="utf-8"))
    unit_rows = [m_sw["scales"]["unit"]["transfer_val"]]
    fix15_rows = [m_sw["scales"]["fixed_1.5"]["transfer_val"]]
    dyn7_rows = [r["transfer_val"] for r in ana._load_seed_reports(args.dyn7_dir, seeds)]

    models = []
    for s in seeds:
        saved = torch.load(args.v2_dir / f"seed{s}" / "policy.pt", map_location="cpu", weights_only=True)
        m = ExchangeStrengthGNN(
            width=int(saved["width"]),
            alpha_0=float(saved["alpha_0"]),
            kappa=float(saved["kappa"]),
            use_node_participation=bool(saved.get("use_node_participation", False)),
            node_log_bound=float(saved.get("node_log_bound", 0.5)),
            max_local_log=saved.get("max_local_log", None),
        ).to(device=device, dtype=DTYPE)
        m.load_state_dict(saved["state_dict"], strict=True)
        assert model_weights_sha256(m) == saved["weight_sha256"]
        m.eval()
        models.append(m)

    modes = ("ref_only", "part_only", "local_only", "full_v2")
    mode_rows = {m: [] for m in modes}
    mode_diags = {m: {"dense": [], "sparse": []} for m in modes}

    for mode in modes:
        for si, model in enumerate(models):
            rows_s = []
            for it in items:
                r, dg = _eval_graph_ablation(adapter, it["graph"], model, mode, steps=15)
                rows_s.append({
                    "density": it["density"],
                    "size": it["size"],
                    "index": it["index"],
                    "inputs_sha256": it["inputs_sha256"],
                    **r,
                })
                mode_diags[mode][it["density"]].append({"seed": seeds[si], "size": it["size"], "index": it["index"], **dg})
            mode_rows[mode].append(rows_s)
        print(f"  ablation mode '{mode}' done", flush=True)

    ref_rows = mode_rows["ref_only"]
    summary = {}
    for mode in modes:
        vs_u = ana._compare(mode_rows[mode], unit_rows)
        vs_f = ana._compare(mode_rows[mode], fix15_rows)
        vs_r = ana._compare(mode_rows[mode], ref_rows)
        vs_d = ana._compare(mode_rows[mode], dyn7_rows)

        diag_agg = {}
        for den in ("dense", "sparse"):
            dl = mode_diags[mode][den]
            diag_agg[den] = {
                "mean_trials": float(np.mean([x["trials"] for x in dl])),
                "rej_nondec": float(np.mean([x["rej_nondec"] for x in dl])),
                "rej_armijo": float(np.mean([x["rej_armijo"] for x in dl])),
                "rej_gain": float(np.mean([x["rej_gain"] for x in dl])),
                "rej_solver": float(np.mean([x["rej_solver"] for x in dl])),
                "mean_hits_lo": float(np.mean([x["hits_lo"] for x in dl])),
                "mean_hits_hi": float(np.mean([x["hits_hi"] for x in dl])),
                "mean_rel_lo": float(np.mean([x["rel_lo"] for x in dl])),
                "mean_rel_hi": float(np.mean([x["rel_hi"] for x in dl])),
                "mean_final_lo": float(np.mean([x["final_at_lo"] for x in dl])),
                "mean_s_max": float(np.mean([x["mean_s_max"] for x in dl])),
                "mean_loc_max": float(np.mean([x["mean_loc_max"] for x in dl])),
            }
        summary[mode] = {
            "vs_unit": vs_u,
            "vs_fixed15": vs_f,
            "vs_exch_ref": vs_r,
            "vs_dyn7": vs_d,
            "diagnostics": diag_agg,
        }
        print(f"\n=== FROZEN V2 ABLATION: {mode} ===")
        for den in ("dense", "sparse", "all"):
            cu = vs_u[den]
            cd = vs_d[den]
            cr = vs_r[den]
            print(
                f"  [{den:6s}] vs_unit={cu['mean_rel_pct']:+.3f}% | vs_ref={cr['mean_rel_pct']:+.3f}% "
                f"(seeds={[round(x, 3) for x in cr['per_seed_mean_pct']]}) | "
                f"vs_dyn7={cd['mean_rel_pct']:+.3f}% (seeds={[round(x, 3) for x in cd['per_seed_mean_pct']]}) | "
                f"tri={cu['mean_trials_a']:.1f}"
            )
        for den in ("dense", "sparse"):
            da = diag_agg[den]
            print(
                f"  [{den:6s} diag] tri={da['mean_trials']:.1f} (nondec={da['rej_nondec']:.2f}, armijo={da['rej_armijo']:.2f}, gain={da['rej_gain']:.2f}, solv={da['rej_solver']:.2f}) | "
                f"hits_lo={da['mean_hits_lo']:.2f} rel_lo={da['mean_rel_lo']:.2f} final_lo={da['mean_final_lo']:.2f} | "
                f"s_max={da['mean_s_max']:.3f} loc_max={da['mean_loc_max']:.3f}"
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"seeds": seeds, "summary": summary}, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Exchange V2 channel localization -> {args.out}")


if __name__ == "__main__":
    main()
