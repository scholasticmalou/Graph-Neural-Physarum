"""Frozen-weight same-state test of exact KKT movable-edge span (`active_span`) on Water & Linear.

Hypothesis directly motivated by Water Part-A pathology telemetry:
  - 46% of Water stalled_high_imbalance steps had trials==1 (zero rejections) with
    median(span / (q90-q10)) = 20.4x AND median(max_edge_box_pos) = 1.0 (pinned at D_MAX!).
  - Current `span = max_{ALL}(g) - min_{ALL}(g)` includes upper-bound-pinned edges that cannot
    increase and lower-bound-pinned edges that cannot decrease, crushing eta0 by ~20x on Water.
  - Replacing the denominator with the exact feasible-exchange driving range:
        active_span = max(0, max_{i in E_inc} g_i^+ - min_{j in E_dec} g_j^-)
    bounded in [span / C, span] (C in {4, 8, 16, 32}) is 100% domain-agnostic, theoretically
    identical to the KKT exchange residual, removes dead pinned-edge distortion on Water,
    and avoids heuristic quantile clipping of movable high-g edges on Linear!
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

import diagnose_genfp_equilibrium_50step as eq50
import run_genfp as runner
import run_genfp_factorized as lin_fac
import run_genfp_factorized_water as wat_fac
from src.determinism import enable_strict_determinism
from src.genfp_factorized import ConstantGlobalScalePolicy, bind_response
from src.genfp_rollout import Backtracking, _passes_service
from src.hanoi_hydraulics import HydraulicConvergenceError
from src.material_update import MaterialUpdateNumericsError, material_mirror_step
from src.physics import InfeasibleFlowError
from src.transport_feedback import HydraulicTransportFeedback, LinearTransportFeedback


DTYPE = torch.float64
BOX_TOL = 1e-10


def _active_denom(chart, shares: torch.Tensor, g: torch.Tensor, left: torch.Tensor | None, mode: str) -> float:
    mask = chart.edge_mask[0]
    gv = g[0].double()[mask]
    gl = gv if left is None else left[0].double()[mask]
    span = float((gl.max() - gv.min()).item())
    if mode == "span" or span <= 1e-15:
        return span
    xv = shares[0].double()[mask]
    lo = chart.lower[0].double()[mask]
    hi = chart.upper.clamp_max(1.0)[0].double()[mask]
    inc = xv < (hi - BOX_TOL)
    dec = xv > (lo + BOX_TOL)
    if inc.any() and dec.any():
        # Exact KKT movable-edge benefit range (upper-bound-pinned edges excluded from max, lower-pinned from min)
        act = max(0.0, float((gv[inc].max() - gl[dec].min()).item()))
    else:
        act = 0.0
    if mode.startswith("active_cap"):
        cap = float(mode.replace("active_cap", ""))
        return min(span, max(act, span / cap))
    raise ValueError(mode)


@torch.no_grad()
def _run_mode(adapter, graph, policy, *, mode: str, steps: int, warm_start: bool, service_tol_m: float):
    chart = adapter.coordinates(graph)
    atol = 1e-10
    shares = runner._initial(adapter, graph)
    fb = adapter.evaluate_for_update(shares, graph, material_atol=atol)
    bound = bind_response(policy, graph)
    bt = Backtracking()
    bs = (shares, fb) if _passes_service(fb, service_tol_m) else None
    bs15 = bs
    start_level = 0
    cum_trials = 0
    snaps = {}

    for k in range(1, steps + 1):
        g, left = fb.share_benefit, fb.left_share_benefit
        denom = _active_denom(chart, shares, g, left, mode)
        eta0 = bt.initial_scale / denom if denom > 1e-15 else bt.initial_scale
        response = None if bound is None else bound(chart, shares.detach(), fb)
        status = "exhausted"
        step_trials = 0
        step_l1 = 0.0
        for i in range(start_level, bt.max_trials):
            step_trials = i + 1 - start_level
            eta = eta0 * (bt.shrink ** i)
            try:
                y = material_mirror_step(
                    chart, shares.detach(), g, response=None if response is None else response.detach(),
                    left_share_benefit=left, eta=eta, input_atol=atol,
                ).shares
                if (y - shares.detach()).abs().max().item() <= 2e-12:
                    status = "stationary"
                    break
                ev = adapter.evaluate_for_update(y, graph, material_atol=atol)
            except (InfeasibleFlowError, HydraulicConvergenceError, MaterialUpdateNumericsError, FloatingPointError):
                continue
            if _passes_service(ev, service_tol_m):
                if bs is None or ev.objective.item() < bs[1].objective.item():
                    bs = (y, ev)
                if k <= 15 and (bs15 is None or ev.objective.item() < bs15[1].objective.item()):
                    bs15 = (y, ev)
            delta = chart.to_shares(ev.native_design) - chart.to_shares(fb.native_design)
            gain = fb.directional_gain(delta).item()
            old, new = fb.objective.item(), ev.objective.item()
            if gain > 0.0 and new < old and new <= old - bt.armijo * gain:
                step_l1 = float((y - shares)[chart.edge_mask].abs().sum().item())
                shares, fb = y, ev
                status = "accepted"
                if warm_start:
                    start_level = max(0, i - 1)
                break
        cum_trials += step_trials
        if k in (15, steps):
            ex = eq50.compute_exchange_residual(chart, shares, fb)
            b = bs15 if k == 15 else bs
            snaps[str(k)] = {
                "obj": float(fb.objective.item()),
                "feas": bool(_passes_service(fb, service_tol_m)),
                "bs_obj": None if b is None else float(b[1].objective.item()),
                "bs_feas": b is not None,
                "tri": cum_trials,
                "exch_g": ex["norm_g"],
                "eq": bool(ex["norm_g"] <= eq50.NEAR_EQ_NORM_TOL),
                "stall": bool(step_l1 < eq50.STALL_L1_TOL and ex["norm_g"] > eq50.STALL_HIGH_EXCH_TOL),
            }
        if status != "accepted":
            ex = eq50.compute_exchange_residual(chart, shares, fb)
            for rem in (15, steps):
                if rem > k and str(rem) not in snaps:
                    b = bs15 if rem == 15 else bs
                    snaps[str(rem)] = {
                        "obj": float(fb.objective.item()),
                        "feas": bool(_passes_service(fb, service_tol_m)),
                        "bs_obj": None if b is None else float(b[1].objective.item()),
                        "bs_feas": b is not None,
                        "tri": cum_trials,
                        "exch_g": ex["norm_g"],
                        "eq": bool(ex["norm_g"] <= eq50.NEAR_EQ_NORM_TOL),
                        "stall": bool(ex["norm_g"] > eq50.STALL_HIGH_EXCH_TOL),
                    }
            break
    return snaps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--water-dyn7-dir", type=Path, required=True)
    parser.add_argument("--linear-dyn7-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    enable_strict_determinism(0)
    device = torch.device("cpu")
    seeds = [0, 1, 2, 3, 4]
    fixed_pol = ConstantGlobalScalePolicy(1.5).to(device=device, dtype=DTYPE).eval()
    modes = ("span", "active_cap4", "active_cap8", "active_cap16")

    # 1. LINEAR 48 graphs (15 steps) — fast sanity check first!
    print("=== LINEAR 48-GRAPH FROZEN CHECK (15 steps, warm=True) ===", flush=True)
    l_adp = LinearTransportFeedback(gamma=0.5, lambda_fail=0.5)
    l_items = lin_fac._load_transfer_val_items(device)
    l_dyn7 = [eq50._load_ckpt_policy(args.linear_dyn7_dir / f"seed{s}" / "policy.pt", device) for s in seeds]
    lu15 = np.array([_run_mode(l_adp, it["graph"], None, mode="span", steps=15, warm_start=True, service_tol_m=0.0)["15"]["obj"] for it in l_items])
    den_m = np.array([it["density"] == "dense" for it in l_items])
    spr_m = ~den_m

    lin_out = {}
    for label, pols in (("unit", [None]), ("fixed_1.5", [fixed_pol]), ("dyn7", l_dyn7)):
        lin_out[label] = {}
        sp_ref = None
        for mode in modes:
            S, G = len(pols), len(l_items)
            o15, t15 = np.zeros((S, G)), np.zeros((S, G))
            for si, pol in enumerate(pols):
                for gi, it in enumerate(l_items):
                    s15 = _run_mode(l_adp, it["graph"], pol, mode=mode, steps=15, warm_start=True, service_tol_m=0.0)["15"]
                    o15[si, gi], t15[si, gi] = s15["obj"], s15["tri"]
            if mode == "span":
                sp_ref = o15.copy()
            rec = {
                "dense_vs_u15_pct": float(np.mean(100.0 * (o15[:, den_m] / lu15[None, den_m] - 1.0))),
                "sparse_vs_u15_pct": float(np.mean(100.0 * (o15[:, spr_m] / lu15[None, spr_m] - 1.0))),
                "all_vs_u15_pct": float(np.mean(100.0 * (o15 / lu15[None, :] - 1.0))),
                "all_vs_span_pct": float(np.mean(100.0 * (o15 / sp_ref - 1.0))),
                "tri15": float(t15.mean()),
            }
            lin_out[label][mode] = rec
            print(
                f"  [LIN {label:9s} | {mode:12s}] dense={rec['dense_vs_u15_pct']:+.3f}% sparse={rec['sparse_vs_u15_pct']:+.3f}% "
                f"all={rec['all_vs_u15_pct']:+.3f}% (vs_span={rec['all_vs_span_pct']:+.3f}%) tri={rec['tri15']:4.1f}",
                flush=True,
            )

    # 2. WATER 24 graphs (15 & 50 steps)
    print("\n=== WATER 24-GRAPH FROZEN CHECK (15 & 50 steps, warm=True) ===", flush=True)
    w_adp = HydraulicTransportFeedback(lambda_fail=0.5)
    w_items = wat_fac._load_water_tval_items(device)
    w_dyn7 = [eq50._load_ckpt_policy(args.water_dyn7_dir / f"seed{s}" / "policy.pt", device) for s in seeds]
    wu = [_run_mode(w_adp, it["graph"], None, mode="span", steps=50, warm_start=True, service_tol_m=1e-4) for it in w_items]
    wu15 = np.array([r["15"]["obj"] for r in wu])
    wu15_bs = np.array([np.nan if r["15"]["bs_obj"] is None else r["15"]["bs_obj"] for r in wu])

    wat_out = {}
    for label, pols in (("unit", [None]), ("fixed_1.5", [fixed_pol]), ("dyn7", w_dyn7)):
        wat_out[label] = {}
        sp15, sp15_bs = None, None
        for mode in modes:
            S, G = len(pols), len(w_items)
            o15, f15, bso15, bsf15, t15 = np.zeros((S, G)), np.zeros((S, G)), np.full((S, G), np.nan), np.zeros((S, G)), np.zeros((S, G))
            o50, f50, eq50_a, st50_a, ex50, t50 = np.zeros((S, G)), np.zeros((S, G)), np.zeros((S, G)), np.zeros((S, G)), np.zeros((S, G)), np.zeros((S, G))
            for si, pol in enumerate(pols):
                for gi, it in enumerate(w_items):
                    sn = _run_mode(w_adp, it["graph"], pol, mode=mode, steps=50, warm_start=True, service_tol_m=1e-4)
                    s15, s50 = sn["15"], sn["50"]
                    o15[si, gi], f15[si, gi], t15[si, gi] = s15["obj"], float(s15["feas"]), s15["tri"]
                    bsf15[si, gi] = float(s15["bs_feas"])
                    if s15["bs_obj"] is not None:
                        bso15[si, gi] = s15["bs_obj"]
                    o50[si, gi], f50[si, gi], t50[si, gi] = s50["obj"], float(s50["feas"]), s50["tri"]
                    eq50_a[si, gi], st50_a[si, gi], ex50[si, gi] = float(s50["eq"]), float(s50["stall"]), s50["exch_g"]
            if mode == "span":
                sp15, sp15_bs = o15.copy(), bso15.copy()
            v_u = np.isfinite(bso15) & np.isfinite(wu15_bs[None, :])
            v_sp = np.isfinite(bso15) & np.isfinite(sp15_bs)
            rec = {
                "k15_last_vs_u15_pct": float(np.mean(100.0 * (o15 / wu15[None, :] - 1.0))),
                "k15_last_vs_span_pct": float(np.mean(100.0 * (o15 / sp15 - 1.0))),
                "k15_last_feas_pct": float(100.0 * f15.mean()),
                "k15_bs_vs_u15_pct": float(np.mean(100.0 * (bso15[v_u] / np.broadcast_to(wu15_bs[None, :], bso15.shape)[v_u] - 1.0))),
                "k15_bs_vs_span_pct": float(np.mean(100.0 * (bso15[v_sp] / sp15_bs[v_sp] - 1.0))),
                "k15_bs_feas_pct": float(100.0 * bsf15.mean()),
                "tri15": float(t15.mean()),
                "k50_last_vs_u15_pct": float(np.mean(100.0 * (o50 / wu15[None, :] - 1.0))),
                "k50_last_feas_pct": float(100.0 * f50.mean()),
                "k50_eq_pct": float(100.0 * eq50_a.mean()),
                "k50_stall": int(st50_a.sum()),
                "k50_total": int(S * G),
                "k50_med_exch": float(np.median(ex50)),
                "k50_p90_exch": float(np.percentile(ex50, 90)),
                "tri50": float(t50.mean()),
            }
            wat_out[label][mode] = rec
            print(
                f"  [WAT {label:9s} | {mode:12s}] k15 LAST={rec['k15_last_vs_u15_pct']:+.2f}% (vs_sp={rec['k15_last_vs_span_pct']:+.2f}%, f={rec['k15_last_feas_pct']:5.1f}%) | "
                f"BS={rec['k15_bs_vs_u15_pct']:+.2f}% (vs_sp={rec['k15_bs_vs_span_pct']:+.2f}%, f={rec['k15_bs_feas_pct']:5.1f}%) | tri15={rec['tri15']:4.1f} || "
                f"k50 eq={rec['k50_eq_pct']:5.1f}% stall={rec['k50_stall']}/{rec['k50_total']} med/P90={rec['k50_med_exch']:.3f}/{rec['k50_p90_exch']:.3f} tri50={rec['tri50']:4.1f}",
                flush=True,
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"linear": lin_out, "water": wat_out}, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved active_span frozen check -> {args.out}")


if __name__ == "__main__":
    main()
