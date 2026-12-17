"""Frozen-weight diagnostic & bounded robust step-scale intervention on Water (and Linear check).

1. Keeps physics solver, objective, material coordinates, constraints, and Armijo acceptance 100% UNCHANGED.
2. Uses FROZEN Fixed 1.5 and FROZEN Dyn7 (feas_norm, seeds 0-4) weights (zero retraining).
3. Part A (Diagnosis under current `span`): logs per-step eta0, eta_acc, exact rejection reasons
   (`solver_fail`, `gain_nonpos`, `obj_nondecrease`, `armijo_fail`), extreme-edge share & box-pos,
   signed pressure margin (`nom_min_pressure - h_min`), nominal/N-1 head penalties, separating
   "initial step too small" (trials==1, tiny L1, high exch_g) from "backtracking rejected" (trials>1).
4. Part B (Frozen intervention): evaluates bounded robust step denominators on identical frozen weights
   at 15 steps (`last` and `best_service` separately + trials) and 50 steps (`stalled_hi`, `eq`, `P90`).
"""

from __future__ import annotations

import argparse
import json
import math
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


def compute_step_denom(chart, shares: torch.Tensor, g: torch.Tensor, left: torch.Tensor | None, mode: str) -> dict:
    mask = chart.edge_mask[0]
    gv = g[0].double()[mask]
    gl = gv if left is None else left[0].double()[mask]
    g_mid = 0.5 * (gv + gl)
    xv = shares[0].double()[mask]
    lo = chart.lower[0].double()[mask]
    hi = chart.upper.clamp_max(1.0)[0].double()[mask]

    g_max = float(gl.max().item())
    g_min = float(gv.min().item())
    span = g_max - g_min
    i_max = int(torch.argmax(gl).item())
    i_min = int(torch.argmin(gv).item())

    q10, q25, q75, q90 = torch.quantile(
        g_mid, torch.tensor([0.10, 0.25, 0.75, 0.90], dtype=torch.float64, device=g_mid.device)
    ).tolist()
    iqr = q75 - q25
    q90_q10 = q90 - q10
    nu_x = float((xv * g_mid).sum().item() / max(float(xv.sum().item()), 1e-15))
    w_rms = math.sqrt(max(float((xv * (g_mid - nu_x).square()).sum().item()), 0.0))

    if mode == "span":
        denom = span
    elif mode == "q90_q10_cap4":
        denom = min(span, max(q90_q10, span / 4.0))
    elif mode == "q90_q10_cap8":
        denom = min(span, max(q90_q10, span / 8.0))
    elif mode == "w_rms_cap4":
        denom = min(span, max(2.0 * w_rms, span / 4.0))
    elif mode == "w_rms_cap8":
        denom = min(span, max(2.0 * w_rms, span / 8.0))
    elif mode == "w_rms_cap16":
        denom = min(span, max(2.0 * w_rms, span / 16.0))
    else:
        raise ValueError(f"Unknown step scale mode: {mode}")

    def _box_pos(idx: int) -> float:
        w = float((hi[idx] - lo[idx]).item())
        return 0.5 if w <= 1e-15 else float(((xv[idx] - lo[idx]) / w).item())

    return {
        "denom": float(denom),
        "span": float(span),
        "q90_q10": float(q90_q10),
        "iqr": float(iqr),
        "w_rms": float(w_rms),
        "ratio_span_q90_q10": float(span / max(q90_q10, 1e-12)),
        "ratio_span_2wrms": float(span / max(2.0 * w_rms, 1e-12)),
        "max_edge_x": float(xv[i_max].item()),
        "max_edge_box_pos": _box_pos(i_max),
        "min_edge_x": float(xv[i_min].item()),
        "min_edge_box_pos": _box_pos(i_min),
    }


@torch.no_grad()
def trace_rollout(
    adapter,
    graph,
    policy,
    *,
    scale_mode: str = "span",
    steps: int = 50,
    warm_start: bool = True,
    service_tol_m: float = 1e-4,
    is_water: bool = True,
    record_steps: bool = False,
) -> dict:
    chart = adapter.coordinates(graph)
    atol = 1e-10
    shares = runner._initial(adapter, graph)
    fb = adapter.evaluate_for_update(shares, graph, material_atol=atol)
    bound = bind_response(policy, graph)
    bt = Backtracking()
    best_service = (shares, fb) if _passes_service(fb, service_tol_m) else None
    best_service_15 = best_service

    h_min_req = float(graph.h_min.item()) if is_water else 0.0
    start_level = 0
    cum_trials = 0
    step_logs = []
    snaps = {}

    for k in range(1, steps + 1):
        g, left = fb.share_benefit, fb.left_share_benefit
        sc = compute_step_denom(chart, shares, g, left, scale_mode)
        eta0 = bt.initial_scale / sc["denom"] if sc["denom"] > 1e-15 else bt.initial_scale
        response = None if bound is None else bound(chart, shares.detach(), fb)

        rej_solver, rej_gain, rej_nondec, rej_armijo = 0, 0, 0, 0
        status = "exhausted"
        step_trials = 0
        eta_acc = 0.0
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
            except (InfeasibleFlowError, HydraulicConvergenceError, MaterialUpdateNumericsError):
                rej_solver += 1
                continue
            if _passes_service(ev, service_tol_m):
                if best_service is None or ev.objective.item() < best_service[1].objective.item():
                    best_service = (y, ev)
                if k <= 15 and (best_service_15 is None or ev.objective.item() < best_service_15[1].objective.item()):
                    best_service_15 = (y, ev)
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
                step_l1 = float((y - shares)[chart.edge_mask].abs().sum().item())
                shares, fb = y, ev
                eta_acc = eta
                status = "accepted"
                if warm_start:
                    start_level = max(0, i - 1)
                break
        cum_trials += step_trials

        ex = eq50.compute_exchange_residual(chart, shares, fb)
        signed_margin = (float(fb.scores["nom_min_pressure"].item()) - h_min_req) if is_water else 0.0
        nom_def = float(fb.scores["nom_max_deficit"].item()) if is_water else 0.0
        nom_hpen = float(fb.scores["nom_head_pen"].item()) if is_water else 0.0
        n1_hpen = float(fb.scores.get("n1_head_pen", torch.tensor(0.0)).item()) if is_water else 0.0
        stalled_hi = bool(step_l1 < eq50.STALL_L1_TOL and ex["norm_g"] > eq50.STALL_HIGH_EXCH_TOL)

        if record_steps:
            step_logs.append({
                "k": k,
                "status": status,
                "trials": step_trials,
                "eta0": eta0,
                "eta_acc": eta_acc,
                "start_level": start_level,
                "rej_solver": rej_solver,
                "rej_gain": rej_gain,
                "rej_nondec": rej_nondec,
                "rej_armijo": rej_armijo,
                "step_l1": step_l1,
                "exch_norm_g": ex["norm_g"],
                "stalled_hi": stalled_hi,
                "objective": float(fb.objective.item()),
                "signed_margin_m": signed_margin,
                "nom_max_deficit_m": nom_def,
                "nom_head_pen": nom_hpen,
                "n1_head_pen": n1_hpen,
                **sc,
            })

        if k in (15, 50):
            bs = best_service_15 if k == 15 else best_service
            snaps[str(k)] = {
                "objective": float(fb.objective.item()),
                "feasible": bool(_passes_service(fb, service_tol_m)),
                "nom_max_deficit_m": nom_def,
                "signed_margin_m": signed_margin,
                "bs_feasible": bs is not None,
                "bs_objective": None if bs is None else float(bs[1].objective.item()),
                "cum_trials": cum_trials,
                "step_l1": step_l1,
                "exch_norm_g": ex["norm_g"],
                "near_eq": bool(ex["norm_g"] <= eq50.NEAR_EQ_NORM_TOL),
                "stalled_hi": stalled_hi,
                "status": status,
                "last_trials": step_trials,
                "rej_total": rej_solver + rej_gain + rej_nondec + rej_armijo,
            }
        if status != "accepted":
            for rem in (15, 50):
                if rem > k and str(rem) not in snaps:
                    bs = best_service_15 if rem == 15 else best_service
                    snaps[str(rem)] = {
                        "objective": float(fb.objective.item()),
                        "feasible": bool(_passes_service(fb, service_tol_m)),
                        "nom_max_deficit_m": nom_def,
                        "signed_margin_m": signed_margin,
                        "bs_feasible": bs is not None,
                        "bs_objective": None if bs is None else float(bs[1].objective.item()),
                        "cum_trials": cum_trials,
                        "step_l1": 0.0,
                        "exch_norm_g": ex["norm_g"],
                        "near_eq": bool(ex["norm_g"] <= eq50.NEAR_EQ_NORM_TOL),
                        "stalled_hi": bool(ex["norm_g"] > eq50.STALL_HIGH_EXCH_TOL),
                        "status": status,
                        "last_trials": 0,
                        "rej_total": 0,
                    }
            break

    return {"snaps": snaps, "steps": step_logs}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--water-dyn7-dir", type=Path, required=True)
    parser.add_argument("--linear-dyn7-dir", type=Path, default=None)
    parser.add_argument("--seeds", type=str, default="0,1,2,3,4")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    enable_strict_determinism(0)
    device = torch.device("cpu")
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    adapter = HydraulicTransportFeedback(lambda_fail=0.5)
    items = wat_fac._load_water_tval_items(device)
    fixed_pol = ConstantGlobalScalePolicy(1.5).to(device=device, dtype=DTYPE).eval()
    dyn7_models = [eq50._load_ckpt_policy(args.water_dyn7_dir / f"seed{s}" / "policy.pt", device) for s in seeds]

    # Part A: Detailed step-by-step pathology telemetry under current `span`
    print("=== PART A: WATER PATHOLOGY TELEMETRY UNDER CURRENT `span` (50 steps, warm=True) ===", flush=True)
    telemetry = {"fixed_1.5": [], "dyn7": []}
    for it in items:
        tr = trace_rollout(adapter, it["graph"], fixed_pol, scale_mode="span", steps=50, warm_start=True, record_steps=True)
        telemetry["fixed_1.5"].append({"size": it["size"], "index": it["index"], **tr})
    for si, m in enumerate(dyn7_models):
        for it in items:
            tr = trace_rollout(adapter, it["graph"], m, scale_mode="span", steps=50, warm_start=True, record_steps=True)
            telemetry["dyn7"].append({"seed": seeds[si], "size": it["size"], "index": it["index"], **tr})

    part_a_summary = {}
    for label in ("fixed_1.5", "dyn7"):
        rows = telemetry[label]
        all_steps = [st for r in rows for st in r["steps"]]
        stalled_steps = [st for st in all_steps if st["stalled_hi"]]
        stalled_no_rej = [st for st in stalled_steps if st["trials"] == 1]
        stalled_with_rej = [st for st in stalled_steps if st["trials"] > 1]
        rej_steps = [st for st in all_steps if st["trials"] > 1]

        def _margin_buckets(lst):
            if not lst:
                return {}
            ms = [st["signed_margin_m"] for st in lst]
            return {
                "n": len(ms),
                "neg_deficit": int(sum(1 for x in ms if x < 0.0)),
                "near_zero_0_to_1m": int(sum(1 for x in ms if 0.0 <= x <= 1.0)),
                "moderate_1_to_5m": int(sum(1 for x in ms if 1.0 < x <= 5.0)),
                "safe_gt_5m": int(sum(1 for x in ms if x > 5.0)),
                "median_margin_m": float(np.median(ms)),
                "median_span_to_q90q10": float(np.median([st["ratio_span_q90_q10"] for st in lst])),
                "median_span_to_2wrms": float(np.median([st["ratio_span_2wrms"] for st in lst])),
                "median_max_edge_x": float(np.median([st["max_edge_x"] for st in lst])),
                "median_max_edge_box_pos": float(np.median([st["max_edge_box_pos"] for st in lst])),
            }

        part_a_summary[label] = {
            "total_steps": len(all_steps),
            "rejected_steps_count": len(rej_steps),
            "rej_causes_total": {
                "solver_fail": int(sum(st["rej_solver"] for st in all_steps)),
                "gain_nonpos": int(sum(st["rej_gain"] for st in all_steps)),
                "obj_nondecrease": int(sum(st["rej_nondec"] for st in all_steps)),
                "armijo_fail": int(sum(st["rej_armijo"] for st in all_steps)),
            },
            "stalled_hi_steps_total": len(stalled_steps),
            "stalled_hi_trial1_eta0_too_small": _margin_buckets(stalled_no_rej),
            "stalled_hi_gt1_backtracking_rejected": _margin_buckets(stalled_with_rej),
            "all_backtracking_rejected_steps": _margin_buckets(rej_steps),
        }
        s = part_a_summary[label]
        print(f"\n[{label}] total_steps={s['total_steps']} rej_steps={s['rejected_steps_count']} causes={s['rej_causes_total']}")
        print(f"  stalled_hi_total={s['stalled_hi_steps_total']}:")
        print(f"    (1) trial==1 (eta0 too small): {s['stalled_hi_trial1_eta0_too_small']}")
        print(f"    (2) trials>1 (BT rejected):    {s['stalled_hi_gt1_backtracking_rejected']}")
        print(f"  all BT-rejected steps:           {s['all_backtracking_rejected_steps']}", flush=True)

    # Part B: Frozen-weight bounded robust step-scale intervention on Water (15 & 50 steps)
    modes = ("span", "q90_q10_cap4", "q90_q10_cap8", "w_rms_cap4", "w_rms_cap8")
    print("\n=== PART B: WATER FROZEN-WEIGHT BOUNDED ROBUST STEP-SCALE INTERVENTION ===", flush=True)
    # Unit reference under default `span`
    unit_ref = [trace_rollout(adapter, it["graph"], None, scale_mode="span", steps=50, warm_start=True)["snaps"] for it in items]
    u15 = np.array([r["15"]["objective"] for r in unit_ref])
    u15_bs = np.array([np.nan if r["15"]["bs_objective"] is None else r["15"]["bs_objective"] for r in unit_ref])

    part_b = {}
    for label, pols in (("fixed_1.5", [fixed_pol]), ("dyn7", dyn7_models)):
        part_b[label] = {}
        span_ref_15 = None
        span_ref_bs15 = None
        for mode in modes:
            S, G = len(pols), len(items)
            o15, f15, bso15, bsf15, t15 = np.zeros((S, G)), np.zeros((S, G)), np.full((S, G), np.nan), np.zeros((S, G)), np.zeros((S, G))
            o50, f50, eq50_arr, st50_arr, ex50, t50 = np.zeros((S, G)), np.zeros((S, G)), np.zeros((S, G)), np.zeros((S, G)), np.zeros((S, G)), np.zeros((S, G))
            for si, pol in enumerate(pols):
                for gi, it in enumerate(items):
                    sn = trace_rollout(adapter, it["graph"], pol, scale_mode=mode, steps=50, warm_start=True)["snaps"]
                    s15, s50 = sn["15"], sn["50"]
                    o15[si, gi], f15[si, gi], t15[si, gi] = s15["objective"], float(s15["feasible"]), s15["cum_trials"]
                    bsf15[si, gi] = float(s15["bs_feasible"])
                    if s15["bs_objective"] is not None:
                        bso15[si, gi] = s15["bs_objective"]
                    o50[si, gi], f50[si, gi], t50[si, gi] = s50["objective"], float(s50["feasible"]), s50["cum_trials"]
                    eq50_arr[si, gi], st50_arr[si, gi], ex50[si, gi] = float(s50["near_eq"]), float(s50["stalled_hi"]), s50["exch_norm_g"]

            if mode == "span":
                span_ref_15 = o15.copy()
                span_ref_bs15 = bso15.copy()

            vs_u15 = float(np.mean(100.0 * (o15 / u15[None, :] - 1.0)))
            vs_span15 = float(np.mean(100.0 * (o15 / span_ref_15 - 1.0)))
            valid_bs_u = np.isfinite(bso15) & np.isfinite(u15_bs[None, :])
            bs_vs_u15 = float(np.mean(100.0 * (bso15[valid_bs_u] / np.broadcast_to(u15_bs[None, :], bso15.shape)[valid_bs_u] - 1.0)))
            valid_bs_sp = np.isfinite(bso15) & np.isfinite(span_ref_bs15)
            bs_vs_sp15 = float(np.mean(100.0 * (bso15[valid_bs_sp] / span_ref_bs15[valid_bs_sp] - 1.0)))
            vs_u50_from15 = float(np.mean(100.0 * (o50 / u15[None, :] - 1.0)))

            rec = {
                "k15_last_vs_u15_pct": vs_u15,
                "k15_last_vs_span_pct": vs_span15,
                "k15_last_feas_pct": float(100.0 * f15.mean()),
                "k15_bs_vs_u15_pct": bs_vs_u15,
                "k15_bs_vs_span_pct": bs_vs_sp15,
                "k15_bs_feas_pct": float(100.0 * bsf15.mean()),
                "k15_mean_trials": float(t15.mean()),
                "k50_last_vs_u15_pct": vs_u50_from15,
                "k50_last_feas_pct": float(100.0 * f50.mean()),
                "k50_eq_rate_pct": float(100.0 * eq50_arr.mean()),
                "k50_stalled_hi_count": int(st50_arr.sum()),
                "k50_total": int(S * G),
                "k50_med_exch_g": float(np.median(ex50)),
                "k50_p90_exch_g": float(np.percentile(ex50, 90)),
                "k50_mean_trials": float(t50.mean()),
            }
            part_b[label][mode] = rec
            print(
                f"  [{label:9s} | {mode:13s}] k15 LAST={vs_u15:+.2f}% (vs_span={vs_span15:+.2f}%, feas={rec['k15_last_feas_pct']:5.1f}%) | "
                f"BS={bs_vs_u15:+.2f}% (vs_span={bs_vs_sp15:+.2f}%, feas={rec['k15_bs_feas_pct']:5.1f}%) | tri15={rec['k15_mean_trials']:4.1f} || "
                f"k50 eq={rec['k50_eq_rate_pct']:5.1f}% stall={rec['k50_stalled_hi_count']}/{rec['k50_total']} "
                f"med/P90={rec['k50_med_exch_g']:.3f}/{rec['k50_p90_exch_g']:.3f} tri50={rec['k50_mean_trials']:4.1f}",
                flush=True,
            )

    # Part C: Sanity check bounded robust scales on Linear 48 graphs (15 steps, frozen Fixed 1.5 & Dyn7)
    part_c = {}
    if args.linear_dyn7_dir is not None:
        print("\n=== PART C: LINEAR 48-GRAPH SANITY CHECK OF BOUNDED ROBUST STEP SCALES (15 steps) ===", flush=True)
        l_adp = LinearTransportFeedback(gamma=0.5, lambda_fail=0.5)
        l_items = lin_fac._load_transfer_val_items(device)
        l_dyn7 = [eq50._load_ckpt_policy(args.linear_dyn7_dir / f"seed{s}" / "policy.pt", device) for s in seeds]
        lu15 = np.array([
            trace_rollout(l_adp, it["graph"], None, scale_mode="span", steps=15, warm_start=True, service_tol_m=0.0, is_water=False)["snaps"]["15"]["objective"]
            for it in l_items
        ])
        for label, pols in (("fixed_1.5", [fixed_pol]), ("dyn7", l_dyn7)):
            part_c[label] = {}
            sp_ref = None
            for mode in modes:
                S, G = len(pols), len(l_items)
                o15, t15 = np.zeros((S, G)), np.zeros((S, G))
                for si, pol in enumerate(pols):
                    for gi, it in enumerate(l_items):
                        sn = trace_rollout(l_adp, it["graph"], pol, scale_mode=mode, steps=15, warm_start=True, service_tol_m=0.0, is_water=False)["snaps"]["15"]
                        o15[si, gi], t15[si, gi] = sn["objective"], sn["cum_trials"]
                if mode == "span":
                    sp_ref = o15.copy()
                den_m = np.array([it["density"] == "dense" for it in l_items])
                spr_m = ~den_m
                rec = {
                    "dense_vs_u15_pct": float(np.mean(100.0 * (o15[:, den_m] / lu15[None, den_m] - 1.0))),
                    "sparse_vs_u15_pct": float(np.mean(100.0 * (o15[:, spr_m] / lu15[None, spr_m] - 1.0))),
                    "all_vs_u15_pct": float(np.mean(100.0 * (o15 / lu15[None, :] - 1.0))),
                    "all_vs_span_pct": float(np.mean(100.0 * (o15 / sp_ref - 1.0))),
                    "mean_trials": float(t15.mean()),
                }
                part_c[label][mode] = rec
                print(
                    f"  [LIN {label:9s} | {mode:13s}] dense={rec['dense_vs_u15_pct']:+.3f}% sparse={rec['sparse_vs_u15_pct']:+.3f}% "
                    f"all={rec['all_vs_u15_pct']:+.3f}% (vs_span={rec['all_vs_span_pct']:+.3f}%) tri={rec['mean_trials']:4.1f}",
                    flush=True,
                )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"part_a_pathology": part_a_summary, "part_b_water_intervention": part_b, "part_c_linear_check": part_c}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved Water step-scale diagnostic -> {args.out}")


if __name__ == "__main__":
    main()
