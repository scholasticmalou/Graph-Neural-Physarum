"""Single-trajectory 50-step rollout equilibrium & material exchange-residual diagnostic.

Extends ONE uninterrupted 50-step trajectory (no history reset, no warm-start reset) on
independent synthetic holdout graphs (Linear 48 dense/sparse; Water 24 small/large) for
frozen Unit, Fixed, Dyn7 (pointwise), and optional capacity / neighborhood heads.

Snapshots at steps k in {5, 15, 30, 50} (clamped to final step if terminated early):
  - objective J(x_k)
  - step L1 & Linf material displacement ||x_k - x_{k-1}||_1, ||x_k - x_{k-1}||_inf
  - cumulative solver trials
  - service feasibility (and nom_max_deficit for water)
  - exact material exchange residual under box tolerance tau_box = 1e-10:
      raw_exch  = max(0, max_{i in E_inc, j in E_dec, i != j} (g_right[i] - g_left[j]))
      norm_exch = raw_exch / max(mean_{e in E_valid} |g_mid[e]|, 1e-12)
      relJ_exch = raw_exch / max(J(x_k), 1e-12)
  - trajectory regime classification:
      * near_equilibrium:          norm_exch <= 0.05
      * backtracking_stopped:      terminated early (status in {'exhausted', 'stationary'})
      * budget_full_imbalanced:    completed all steps with norm_exch > 0.05
    plus explicit detection of:
      * stalled_high_imbalance:    step_l1 < 1e-3 AND norm_exch > 0.10
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_genfp as runner
import run_genfp_factorized as lin_fac
import run_genfp_factorized_water as wat_fac
from src.determinism import enable_strict_determinism, model_weights_sha256
from src.genfp_factorized import (
    ConstantGlobalScalePolicy,
    FactorizedResponsePolicy,
    bind_response,
)
from src.genfp_rollout import run_genfp
from src.material_cuda import cuda_material_mirror_step
from src.transport_cuda import PreparedCudaLinearFeedback
from src.transport_feedback import HydraulicTransportFeedback, LinearTransportFeedback


SCHEMA = "genfp_equilibrium_50step_v1"
DTYPE = torch.float64
BOX_TOL = 1e-10
CHECKPOINTS = (5, 15, 30, 50)
NEAR_EQ_NORM_TOL = 0.05
STALL_L1_TOL = 1e-3
STALL_HIGH_EXCH_TOL = 0.10


def compute_exchange_residual(chart, shares: torch.Tensor, feedback, *, box_tol: float = BOX_TOL) -> dict:
    """Exact pairwise feasible material-exchange residual under box tolerance `box_tol`."""
    mask = chart.edge_mask[0]
    x = shares[0].double()[mask]
    lo = chart.lower[0].double()[mask]
    hi = chart.upper.clamp_max(1.0)[0].double()[mask]
    g_right = feedback.share_benefit[0].double()[mask]
    g_left = g_right if feedback.left_share_benefit is None else feedback.left_share_benefit[0].double()[mask]
    g_mid = 0.5 * (g_right + g_left)

    inc = x < (hi - box_tol)
    dec = x > (lo + box_tol)
    n_inc = int(inc.sum().item())
    n_dec = int(dec.sum().item())

    raw = 0.0
    if n_inc > 0 and n_dec > 0:
        # Pairwise max over i in inc, j in dec, i != j
        idx_inc = torch.nonzero(inc, as_tuple=False).flatten()
        idx_dec = torch.nonzero(dec, as_tuple=False).flatten()
        if not (len(idx_inc) == 1 and len(idx_dec) == 1 and int(idx_inc[0]) == int(idx_dec[0])):
            # Top-2 in inc and bottom-2 in dec suffice to enforce i != j in O(M)
            gr_inc = g_right[idx_inc]
            gl_dec = g_left[idx_dec]
            k_inc = min(2, len(idx_inc))
            k_dec = min(2, len(idx_dec))
            top_v, top_pos = torch.topk(gr_inc, k=k_inc, largest=True)
            bot_v, bot_pos = torch.topk(gl_dec, k=k_dec, largest=False)
            best = 0.0
            for a in range(k_inc):
                ia = int(idx_inc[int(top_pos[a])])
                for b in range(k_dec):
                    jb = int(idx_dec[int(bot_pos[b])])
                    if ia != jb:
                        val = float((top_v[a] - bot_v[b]).item())
                        if val > best:
                            best = val
            raw = best

    g_scale = max(float(g_mid.abs().mean().item()), 1e-12)
    obj = float(feedback.objective.item())
    return {
        "raw": float(raw),
        "norm_g": float(raw / g_scale),
        "rel_J": float(raw / max(abs(obj), 1e-12)),
        "g_scale": g_scale,
        "n_inc": n_inc,
        "n_dec": n_dec,
        "n_valid": int(mask.sum().item()),
    }


@torch.no_grad()
def trace_single_trajectory(
    adapter, graph, policy, *, steps: int = 50, warm_start: bool = True,
    candidate_solver=None, service_tol_m: float = 0.0,
) -> dict:
    """Run ONE uninterrupted `steps`-step trajectory, recording snapshots at CHECKPOINTS."""
    chart = adapter.coordinates(graph)
    init_shares = runner._initial(adapter, graph)
    inner = bind_response(policy, graph)

    # Read-only step observer hooked right before each mirror step; preserves exact trajectory.
    states: List[dict] = []

    def observed_policy(ch, sh, fb):
        states.append({
            "step": len(states),
            "shares": sh.detach().clone(),
            "objective": float(fb.objective.item()),
            "service_feasible": bool(
                fb.scores["nom_max_deficit"].item() <= service_tol_m
                if (service_tol_m > 0.0 and "nom_max_deficit" in fb.scores)
                else fb.service_feasible.item()
            ),
            "nom_max_deficit": float(fb.scores["nom_max_deficit"].item()) if "nom_max_deficit" in fb.scores else 0.0,
            "exch": compute_exchange_residual(ch, sh, fb),
        })
        if inner is None:
            return torch.ones_like(sh.double())
        return inner(ch, sh, fb)

    res = run_genfp(
        adapter, graph, init_shares, steps=steps,
        response_policy=observed_policy,
        candidate_solver=candidate_solver,
        service_tol_m=service_tol_m,
        warm_start=warm_start,
    )
    # Append final terminal state (step = number of accepted steps)
    last_fb = res.last.feedback
    accepted_total = int(sum(1 for t in res.trace if t.status == "accepted"))
    # If all steps accepted, states has 0..steps-1 and res.last is step=steps.
    # If stopped early at step k (not accepted), states has 0..k and res.last equals states[-1].
    if len(states) == accepted_total:
        states.append({
            "step": accepted_total,
            "shares": res.last.shares.detach().clone(),
            "objective": float(last_fb.objective.item()),
            "service_feasible": bool(
                last_fb.scores["nom_max_deficit"].item() <= service_tol_m
                if (service_tol_m > 0.0 and "nom_max_deficit" in last_fb.scores)
                else last_fb.service_feasible.item()
            ),
            "nom_max_deficit": float(last_fb.scores["nom_max_deficit"].item()) if "nom_max_deficit" in last_fb.scores else 0.0,
            "exch": compute_exchange_residual(chart, res.last.shares, last_fb),
        })

    cum_trials = [0]
    for t in res.trace:
        cum_trials.append(cum_trials[-1] + int(t.trials))
    statuses = [t.status for t in res.trace]
    terminal_status = statuses[-1] if statuses else "none"

    mask = chart.edge_mask
    snaps = {}
    for k in CHECKPOINTS:
        idx = min(k, len(states) - 1)
        st = states[idx]
        if idx > 0:
            diff = (states[idx]["shares"] - states[idx - 1]["shares"])[mask]
            step_l1 = float(diff.abs().sum().item())
            step_linf = float(diff.abs().max().item())
        else:
            step_l1 = 0.0
            step_linf = 0.0
        tot_diff = (st["shares"] - states[0]["shares"])[mask]
        cum_l1 = float(tot_diff.abs().sum().item())
        tri_k = cum_trials[min(k, len(cum_trials) - 1)]
        stopped_by_k = (accepted_total < k)
        exch = st["exch"]
        if exch["norm_g"] <= NEAR_EQ_NORM_TOL:
            regime = "near_equilibrium"
        elif stopped_by_k:
            regime = "backtracking_stopped"
        else:
            regime = "budget_full_imbalanced"
        stalled_high = bool((step_l1 < STALL_L1_TOL) and (exch["norm_g"] > STALL_HIGH_EXCH_TOL))
        snaps[str(k)] = {
            "actual_step": int(idx),
            "objective": st["objective"],
            "step_l1": step_l1,
            "step_linf": step_linf,
            "cum_l1": cum_l1,
            "cum_trials": int(tri_k),
            "service_feasible": st["service_feasible"],
            "nom_max_deficit": st["nom_max_deficit"],
            "exch_raw": exch["raw"],
            "exch_norm_g": exch["norm_g"],
            "exch_rel_J": exch["rel_J"],
            "regime": regime,
            "stalled_high_imbalance": stalled_high,
        }

    return {
        "initial_objective": states[0]["objective"],
        "initial_exch_norm_g": states[0]["exch"]["norm_g"],
        "accepted_steps": accepted_total,
        "terminal_status": terminal_status,
        "total_trials": cum_trials[-1],
        "failures": int(sum(t.failures for t in res.trace)),
        "checkpoints": snaps,
    }


def _load_ckpt_policy(ckpt_path: Path, device: torch.device):
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if "global_meta" in saved:
        scale = float(saved["global_meta"]["scale"])
    else:
        scale = float(saved["fixed_scale"])
    gp = ConstantGlobalScalePolicy(scale).to(device=device, dtype=DTYPE).eval()
    m = FactorizedResponsePolicy(
        gp, rel_width=int(saved["width"]), freeze_global=True,
        feature_mode=saved.get("feature_mode", "universal_dyn7"),
        relative_head_mode=saved.get("relative_head_mode", "pointwise"),
    ).to(device=device, dtype=DTYPE)
    m.load_state_dict(saved["state_dict"], strict=True)
    if model_weights_sha256(m) != saved["weight_sha256"]:
        raise ValueError(f"Weight hash mismatch: {ckpt_path}")
    return m.eval()


def _summarize_method(rows: List[dict], unit_rows: List[dict]) -> dict:
    # Pair by (stratum, size, index) using unit_rows' step-15 / step-50 objectives
    u_by_k = {(r["stratum"], r["size"], r["index"]): r for r in unit_rows}
    out = {}
    strata = sorted({r["stratum"] for r in rows})
    for st_name in (*strata, "all"):
        sub = rows if st_name == "all" else [r for r in rows if r["stratum"] == st_name]
        blk = {}
        for k in CHECKPOINTS:
            ks = str(k)
            snaps = [r["checkpoints"][ks] for r in sub]
            rel_vs_u15 = [
                100.0 * (r["checkpoints"][ks]["objective"] / u_by_k[(r["stratum"], r["size"], r["index"])]["checkpoints"]["15"]["objective"] - 1.0)
                for r in sub
            ]
            rel_vs_uk = [
                100.0 * (r["checkpoints"][ks]["objective"] / u_by_k[(r["stratum"], r["size"], r["index"])]["checkpoints"][ks]["objective"] - 1.0)
                for r in sub
            ]
            n = len(snaps)
            blk[ks] = {
                "mean_rel_vs_unit_k_pct": float(np.mean(rel_vs_uk)),
                "mean_rel_vs_unit_15_pct": float(np.mean(rel_vs_u15)),
                "median_step_l1": float(np.median([s["step_l1"] for s in snaps])),
                "mean_step_l1": float(np.mean([s["step_l1"] for s in snaps])),
                "mean_cum_trials": float(np.mean([s["cum_trials"] for s in snaps])),
                "service_feasible_rate": float(np.mean([1.0 if s["service_feasible"] else 0.0 for s in snaps])),
                "median_exch_norm_g": float(np.median([s["exch_norm_g"] for s in snaps])),
                "p90_exch_norm_g": float(np.percentile([s["exch_norm_g"] for s in snaps], 90)),
                "median_exch_rel_J": float(np.median([s["exch_rel_J"] for s in snaps])),
                "regime_counts": {
                    reg: int(sum(1 for s in snaps if s["regime"] == reg))
                    for reg in ("near_equilibrium", "budget_full_imbalanced", "backtracking_stopped")
                },
                "stalled_high_imbalance_count": int(sum(1 for s in snaps if s["stalled_high_imbalance"])),
                "total_trajectories": n,
            }
        out[st_name] = blk
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", required=True, choices=("linear", "water"))
    parser.add_argument("--fixed-scale", type=float, default=1.5)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--warm-start", action="store_true")
    parser.add_argument("--fast-cuda", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--method", action="append", default=[], help="name=dir_with_seed0..4")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    det = enable_strict_determinism(0)
    device = torch.device(args.device)

    if args.domain == "linear":
        items = lin_fac._load_transfer_val_items(device)
        for it in items:
            it["stratum"] = it["density"]
        service_tol = 0.0
    else:
        items = wat_fac._load_water_tval_items(device)
        for it in items:
            it["stratum"] = it["size"]
        service_tol = 1e-4

    def _run_all(policy, seed: int) -> List[dict]:
        rows = []
        for it in items:
            g = it["graph"]
            if args.domain == "linear":
                if args.fast_cuda and device.type == "cuda":
                    adp = PreparedCudaLinearFeedback(gamma=0.5, lambda_fail=0.5, batch=g)
                    solver = cuda_material_mirror_step
                else:
                    adp = LinearTransportFeedback(gamma=0.5, lambda_fail=0.5)
                    solver = None
            else:
                adp = HydraulicTransportFeedback(lambda_fail=0.5)
                solver = None
            tr = trace_single_trajectory(
                adp, g, policy, steps=args.steps, warm_start=args.warm_start,
                candidate_solver=solver, service_tol_m=service_tol,
            )
            rows.append({
                "seed": seed,
                "stratum": it["stratum"],
                "size": it["size"],
                "index": it["index"],
                "inputs_sha256": it["inputs_sha256"],
                **tr,
            })
        return rows

    all_rows: Dict[str, List[dict]] = {}
    print(f"=== 50-step single-trajectory diagnostic ({args.domain}, {len(items)} graphs, warm={args.warm_start}) ===", flush=True)
    all_rows["unit"] = _run_all(None, -1)
    print("  unit done", flush=True)
    fixed_pol = ConstantGlobalScalePolicy(args.fixed_scale).to(device=device, dtype=DTYPE).eval()
    all_rows[f"fixed_{args.fixed_scale:g}"] = _run_all(fixed_pol, -1)
    print(f"  fixed_{args.fixed_scale:g} done", flush=True)

    for spec in args.method:
        name, dir_str = spec.split("=", 1)
        run_dir = Path(dir_str)
        mrows = []
        for s in range(5):
            pol = _load_ckpt_policy(run_dir / f"seed{s}" / "policy.pt", device)
            mrows.extend(_run_all(pol, s))
            print(f"  {name} seed {s} done", flush=True)
        all_rows[name] = mrows

    summary = {name: _summarize_method(rows, all_rows["unit"]) for name, rows in all_rows.items()}
    print("\n=== 50-STEP EQUILIBRIUM SUMMARY (stratum=all) ===")
    for name, blk in summary.items():
        print(f"\n[{name}]")
        for k in CHECKPOINTS:
            c = blk["all"][str(k)]
            rc = c["regime_counts"]
            print(
                f"  step {k:2d}: vs_u(k)={c['mean_rel_vs_unit_k_pct']:+6.3f}% vs_u(15)={c['mean_rel_vs_unit_15_pct']:+6.3f}% | "
                f"med_L1={c['median_step_l1']:.2e} trials={c['mean_cum_trials']:5.1f} feas={100*c['service_feasible_rate']:5.1f}% | "
                f"med_exch(g/J)={c['median_exch_norm_g']:.3f}/{c['median_exch_rel_J']:.3f} P90={c['p90_exch_norm_g']:.3f} | "
                f"eq/full/stop={rc['near_equilibrium']}/{rc['budget_full_imbalanced']}/{rc['backtracking_stopped']} "
                f"stalled_hi={c['stalled_high_imbalance_count']}/{c['total_trajectories']}"
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "schema": SCHEMA,
        "domain": args.domain,
        "steps": args.steps,
        "warm_start": args.warm_start,
        "box_tol": BOX_TOL,
        "near_eq_norm_tol": NEAR_EQ_NORM_TOL,
        "stall_l1_tol": STALL_L1_TOL,
        "stall_high_exch_tol": STALL_HIGH_EXCH_TOL,
        "determinism": det,
        "summary": summary,
        "rows": all_rows,
    }, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
