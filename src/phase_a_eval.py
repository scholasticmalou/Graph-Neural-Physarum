"""Phase A Unified Online Evaluation, Strict Feasible Delivery, and Interleaved Timing Harness.

Implements every Phase A contract in docs/SHARED_NEURAL_POLICY_PLAN.md §3:
  1. Reuses already-solved hydraulic states (and Linear TI states) via the exact shared scoring
     reduction (`fb.current_eval`), with explicit toggle `reuse_hydraulic_state=False` to measure
     exact GGA call-count and wall-clock savings against independent per-step re-scoring.
  2. Strict zero-slack pressure feasibility (`feas_tol_m = 0.0` by default): uses canonical
     `nom_feasible_strict` (`H >= h_min_eff` at every user node/scenario and `minP >= P_min` for
     uniform-threshold networks) with explicit finite-value guards.
  3. End-to-end timed candidate verification & delivery: includes physics solve, scoring reduction,
     online feasibility check, `adapter.finalize_state`, and deliverable tensor retention BEFORE
     taking the synchronized candidate timestamp `t_verified_ms`. Design `w_t` enters the candidate
     pool ONLY if `t_verified_ms <= budget_ms`; proposed next design `w_{t+1}` never inherits `w_t`'s
     score. Checks budget before each step, after verification, and after `apply_step`.
  4. Final-step verification: if `max_steps` finishes before `budget_ms`, verifies `w_T` (including
     nominal + required N-1 solves, `finalize_state`, and selection, all fully timed); `w_T` is
     accepted ONLY if verification completes at or before `budget_ms`.
  5. Saves BOTH best-feasible delivery and last-verified iterate side-by-side, along with exact
     per-step traces, Time-to-First-Feasibility, `wall_overrun_ms`, `overtime_step_discarded`,
     `hit_step_cap`, and `GGACallStats`.
  6. Interleaved warmup + cyclically rotated repeats (`run_interleaved_replay`) for clean
     timing repeatability on an idle GPU.
"""

from __future__ import annotations

import math
from statistics import mean, median, stdev
from time import perf_counter
from typing import Any, Dict, List, Optional

import torch

from .hanoi_hydraulics import track_gga_calls
from .unified_updater import ConstantScaleUpdater, LinearKirchhoffAdapter, TransportDomainAdapter


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _extract_scalar_eval(ev: Dict[str, torch.Tensor], feas_tol_m: float = 0.0) -> Dict[str, Any]:
    """Extract canonical scalar candidate metrics from either Water or Linear eval dict (B=1).

    Strict feasibility defaults to `feas_tol_m = 0.0` (zero slack below threshold) and always
    rejects non-finite totals, pressures, or deficits.
    """
    total = float(ev["total"].reshape(-1)[0].item())
    finite_tot = math.isfinite(total)
    if "nom_max_deficit" in ev:
        max_def = float(ev["nom_max_deficit"].reshape(-1)[0].item())
        min_p = float(ev["nom_min_pressure"].reshape(-1)[0].item())
        finite_ok = finite_tot and math.isfinite(max_def) and math.isfinite(min_p)
        if feas_tol_m == 0.0 and "nom_feasible_strict" in ev:
            strict_flag = bool(ev["nom_feasible_strict"].reshape(-1)[0].item())
            feasible = bool(finite_ok and strict_flag and (max_def <= 0.0))
        else:
            feasible = bool(finite_ok and (max_def <= feas_tol_m))
    else:
        max_def = 0.0
        min_p = None
        strict_flag = bool(ev.get("nom_feasible_strict", torch.tensor([True])).reshape(-1)[0].item())
        feasible = bool(finite_tot and strict_flag)
    return {
        "total": total,
        "feasible": feasible,
        "min_pressure_m": min_p,
        "max_deficit_m": max_def,
    }


@torch.no_grad()
def run_online_budgeted_eval(
    updater: torch.nn.Module,
    batch: Any,
    adapter: TransportDomainAdapter,
    *,
    max_steps: int = 50,
    budget_ms: Optional[float] = None,
    device: torch.device,
    reuse_hydraulic_state: bool = True,
    verify_final_state: bool = True,
    feas_tol_m: float = 0.0,
    return_tensors: bool = False,
) -> Dict[str, Any]:
    """Single canonical online rollout + end-to-end verification + feasible-candidate delivery.

    Assumes single-instance evaluation (`B == 1`). Times EVERYTHING from `init_state` through
    physics solves, policy readout, projection/backtracking, online feasibility checking,
    `finalize_state`, deliverable tensor retention, and final-state verification with CUDA sync.
    """
    is_const = isinstance(updater, ConstantScaleUpdater)
    is_linear = isinstance(adapter, LinearKirchhoffAdapter)

    trace: List[Dict[str, Any]] = []
    best_feasible: Optional[Dict[str, Any]] = None
    best_feasible_w: Optional[torch.Tensor] = None
    first_feasible: Optional[Dict[str, Any]] = None
    last_verified: Optional[Dict[str, Any]] = None
    last_verified_w: Optional[torch.Tensor] = None

    budget_exhausted = False
    overtime_step_discarded = False
    final_verify_attempted = False
    final_verify_over_budget = False
    final_verify_ms = 0.0
    scoring_overhead_ms = 0.0
    steps_taken = 0

    with track_gga_calls() as gga_stats:
        with torch.inference_mode():
            _sync(device)
            t0 = perf_counter()

            w, dom_state = adapter.init_state(batch)
            upd_state = None if is_const else updater.init_updater_state(w)

            for t in range(max_steps):
                # 0. Strict pre-step budget cutoff (never launch a new step after budget is gone)
                if budget_ms is not None:
                    _sync(device)
                    if (perf_counter() - t0) * 1000.0 >= budget_ms:
                        budget_exhausted = True
                        break

                # 1. Physics feedback on CURRENT design w_t (solves GGA / TI for w_t)
                fb = adapter.step_feedback(w, batch, dom_state, t, max_steps)

                t_sc0 = perf_counter()
                w_cur_fin = adapter.finalize_state(w, batch)
                if reuse_hydraulic_state and fb.current_eval is not None:
                    ev = fb.current_eval
                else:
                    ev = adapter.compute_loss(w_cur_fin, batch)

                # End-to-end verification + feasibility check + deliverable materialization
                # are ALL completed BEFORE capturing the candidate timestamp t_verified_ms!
                sc = _extract_scalar_eval(ev, feas_tol_m=feas_tol_m)
                cand_w_copy = w_cur_fin.detach().clone()
                is_better_feas = sc["feasible"] and (
                    best_feasible is None or sc["total"] < best_feasible["total"]
                )
                _sync(device)
                t_now = perf_counter()
                scoring_overhead_ms += (t_now - t_sc0) * 1000.0
                t_verified_ms = (t_now - t0) * 1000.0

                within_budget = (budget_ms is None) or (t_verified_ms <= budget_ms + 1e-9)
                event = {
                    "step": t,
                    "verified_ms": t_verified_ms,
                    "within_budget": within_budget,
                    **sc,
                }
                trace.append(event)

                if not within_budget:
                    budget_exhausted = True
                    overtime_step_discarded = True
                    break

                # Commit w_t ONLY after end-to-end verification & materialization complete within budget
                last_verified = dict(event)
                last_verified_w = cand_w_copy

                if sc["feasible"]:
                    if first_feasible is None:
                        first_feasible = dict(event)
                    if is_better_feas:
                        best_feasible = dict(event)
                        best_feasible_w = cand_w_copy

                # If budget is already exhausted at t_verified_ms, do NOT run policy readout or apply_step
                if budget_ms is not None and t_verified_ms >= budget_ms:
                    budget_exhausted = True
                    break

                # 2. Policy scale readout & update step w_t -> w_{t+1} (w_{t+1} does NOT inherit w_t's score!)
                if is_const:
                    scale = torch.where(
                        fb.edge_mask,
                        torch.full(w.shape, updater.scale_value, dtype=w.dtype, device=w.device),
                        torch.ones(w.shape, dtype=w.dtype, device=w.device),
                    )
                else:
                    phi, upd_state = updater.build_features(fb, upd_state)
                    scale = updater.predict_scale(phi, fb.edge_mask).to(w.dtype)

                mask_f = fb.edge_mask.to(w.dtype)
                delta_scaled = scale * fb.delta_base.to(w.dtype)
                if fb.max_log_step is not None:
                    delta_applied = delta_scaled.clamp(-fb.max_log_step, fb.max_log_step) * mask_f
                else:
                    delta_applied = delta_scaled * mask_f

                w = adapter.apply_step(w, delta_applied, batch, fb.state, scale=scale)
                dom_state = fb.state
                steps_taken = t + 1

                # Strict post-apply budget cutoff (e.g. if Linear backtracking crossed budget_ms)
                if budget_ms is not None:
                    _sync(device)
                    if (perf_counter() - t0) * 1000.0 >= budget_ms:
                        budget_exhausted = True
                        break

            # 3. Optional final-state verification for w_{max_steps} if still strictly within budget
            if (not budget_exhausted) and verify_final_state:
                _sync(device)
                t_before_final_ms = (perf_counter() - t0) * 1000.0
                if (budget_ms is None) or (t_before_final_ms < budget_ms):
                    final_verify_attempted = True
                    t_fv0 = perf_counter()
                    w_T_fin = adapter.finalize_state(w, batch)
                    if reuse_hydraulic_state and is_linear and "info" in dom_state:
                        info_T = dom_state["info"]
                        ev_T = {
                            "total": info_T["total_obj"].to(batch.lengths.dtype),
                            "diss": info_T["total_diss"].to(batch.lengths.dtype),
                            "n1": info_T["mean_n1"].to(batch.lengths.dtype),
                            "nom_feasible_strict": torch.ones(
                                info_T["total_obj"].shape, dtype=torch.bool, device=info_T["total_obj"].device
                            ),
                        }
                    else:
                        ev_T = adapter.compute_loss(w_T_fin, batch)
                    sc_T = _extract_scalar_eval(ev_T, feas_tol_m=feas_tol_m)
                    cand_T_copy = w_T_fin.detach().clone()
                    is_better_feas_T = sc_T["feasible"] and (
                        best_feasible is None or sc_T["total"] < best_feasible["total"]
                    )
                    _sync(device)
                    t_fv_end = perf_counter()
                    final_verify_ms = (t_fv_end - t_fv0) * 1000.0
                    t_final_ms = (t_fv_end - t0) * 1000.0

                    within_T = (budget_ms is None) or (t_final_ms <= budget_ms + 1e-9)
                    ev_rec = {
                        "step": max_steps,
                        "verified_ms": t_final_ms,
                        "within_budget": within_T,
                        **sc_T,
                    }
                    trace.append(ev_rec)
                    if within_T:
                        last_verified = dict(ev_rec)
                        last_verified_w = cand_T_copy
                        if sc_T["feasible"]:
                            if first_feasible is None:
                                first_feasible = dict(ev_rec)
                            if is_better_feas_T:
                                best_feasible = dict(ev_rec)
                                best_feasible_w = cand_T_copy
                    else:
                        final_verify_over_budget = True
                        overtime_step_discarded = True
                        budget_exhausted = True
                else:
                    budget_exhausted = True

            _sync(device)
            total_wall_ms = (perf_counter() - t0) * 1000.0

    wall_overrun_ms = 0.0 if budget_ms is None else max(0.0, total_wall_ms - budget_ms)
    last_verified_ms = None if last_verified is None else last_verified["verified_ms"]
    delivery_ready_ms = (
        best_feasible["verified_ms"]
        if best_feasible is not None
        else last_verified_ms
    )
    hit_step_cap = bool(steps_taken >= max_steps and not budget_exhausted)

    result: Dict[str, Any] = {
        "budget_ms": budget_ms,
        "max_steps": max_steps,
        "feas_tol_m": feas_tol_m,
        "reuse_hydraulic_state": reuse_hydraulic_state,
        "steps_taken": steps_taken,
        "hit_step_cap": hit_step_cap,
        "budget_exhausted": budget_exhausted,
        "overtime_step_discarded": overtime_step_discarded,
        "verified_candidates_within_budget": sum(1 for r in trace if r["within_budget"]),
        "total_wall_ms": total_wall_ms,
        "wall_overrun_ms": wall_overrun_ms,
        "delivery_ready_ms": delivery_ready_ms,
        "last_verified_ms": last_verified_ms,
        "scoring_overhead_ms": scoring_overhead_ms,
        "final_verify_attempted": final_verify_attempted,
        "final_verify_over_budget": final_verify_over_budget,
        "final_verify_ms": final_verify_ms,
        "delivered_feasible": best_feasible is not None,
        "delivered_total": None if best_feasible is None else best_feasible["total"],
        "delivered_step": None if best_feasible is None else best_feasible["step"],
        "delivered_verified_ms": None if best_feasible is None else best_feasible["verified_ms"],
        "delivered_min_pressure_m": None if best_feasible is None else best_feasible["min_pressure_m"],
        "delivered_max_deficit_m": None if best_feasible is None else best_feasible["max_deficit_m"],
        "first_feasible": first_feasible,
        "last_verified": last_verified,
        "gga_stats": gga_stats.to_dict(),
        "trace": trace,
    }
    if return_tensors:
        result["delivered_w"] = best_feasible_w
        result["last_verified_w"] = last_verified_w
    return result


@torch.no_grad()
def run_interleaved_replay(
    methods: Dict[str, torch.nn.Module],
    batch: Any,
    adapter: TransportDomainAdapter,
    *,
    max_steps: int = 50,
    budget_ms: Optional[float] = None,
    repeats: int = 3,
    device: torch.device,
    reuse_hydraulic_state: bool = True,
    verify_final_state: bool = True,
    feas_tol_m: float = 0.0,
) -> Dict[str, Any]:
    """Interleaved warmup + cyclically rotated multi-repeat timing & candidate delivery replay."""
    names = list(methods.keys())
    # 1. Warmup every method once (untimed, short 2-step warmup to stabilize CUDA kernels & allocators)
    for name in names:
        _ = run_online_budgeted_eval(
            methods[name], batch, adapter,
            max_steps=min(2, max_steps), budget_ms=None, device=device,
            reuse_hydraulic_state=reuse_hydraulic_state, verify_final_state=False,
            feas_tol_m=feas_tol_m,
        )

    # 2. Interleaved cyclically rotated repeats
    per_method_runs: Dict[str, List[Dict[str, Any]]] = {n: [] for n in names}
    for r in range(repeats):
        rot = names[r % len(names):] + names[:r % len(names)]
        for name in rot:
            res = run_online_budgeted_eval(
                methods[name], batch, adapter,
                max_steps=max_steps, budget_ms=budget_ms, device=device,
                reuse_hydraulic_state=reuse_hydraulic_state,
                verify_final_state=verify_final_state,
                feas_tol_m=feas_tol_m,
            )
            res["repeat_idx"] = r
            res["round_order"] = rot
            per_method_runs[name].append(res)

    summary: Dict[str, Any] = {}
    for name in names:
        runs = per_method_runs[name]
        wall_list = [r["total_wall_ms"] for r in runs]
        wall_med = float(median(wall_list))
        wall_cv_pct = (100.0 * stdev(wall_list) / max(mean(wall_list), 1e-9)) if len(wall_list) > 1 else 0.0
        deliv_totals = [r["delivered_total"] for r in runs if r["delivered_feasible"]]
        deliv_ms_list = [r["delivered_verified_ms"] for r in runs if r["delivered_feasible"]]
        last_ms_list = [r["last_verified_ms"] for r in runs if r["last_verified_ms"] is not None]
        ff_ms = [r["first_feasible"]["verified_ms"] for r in runs if r["first_feasible"] is not None]
        ff_st = [r["first_feasible"]["step"] for r in runs if r["first_feasible"] is not None]
        summary[name] = {
            "repeats": repeats,
            "wall_ms_median": wall_med,
            "wall_ms_all": [round(x, 2) for x in wall_list],
            "wall_ms_cv_pct": round(wall_cv_pct, 3),
            "wall_overrun_ms_max": round(max(r["wall_overrun_ms"] for r in runs), 2),
            "delivered_verified_ms_median": float(median(deliv_ms_list)) if deliv_ms_list else None,
            "last_verified_ms_median": float(median(last_ms_list)) if last_ms_list else None,
            "hit_step_cap_count": sum(1 for r in runs if r["hit_step_cap"]),
            "overtime_step_discarded_count": sum(1 for r in runs if r["overtime_step_discarded"]),
            "delivered_feasible_rate": sum(1 for r in runs if r["delivered_feasible"]) / len(runs),
            "delivered_total_median": float(median(deliv_totals)) if deliv_totals else None,
            "delivered_step_median": float(median(r["delivered_step"] for r in runs if r["delivered_feasible"])) if deliv_totals else None,
            "first_feasible_ms_median": float(median(ff_ms)) if ff_ms else None,
            "first_feasible_step_median": float(median(ff_st)) if ff_st else None,
            "last_verified_total_median": float(median(r["last_verified"]["total"] for r in runs if r["last_verified"] is not None)) if any(r["last_verified"] for r in runs) else None,
            "final_verify_ms_median": float(median(r["final_verify_ms"] for r in runs)),
            "gga_stats_rep0": runs[0]["gga_stats"],
            "runs": runs,
        }
    return summary
