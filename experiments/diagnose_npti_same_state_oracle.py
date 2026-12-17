"""Same-state oracle diagnostic: can free positive multipliers in material_mirror_step
reproduce legacy NP-TI Full's effective updates on independent dense & sparse holdout graphs?

Protocol (diagnostic only — legacy trajectories are NEVER used for training):
  - Dataset: exact 48-graph independent dense (24) + sparse (24) stratified holdout set
    from `diagnose_genfp_history_scale.py` (12 small N in [18,24] + 12 large N in [48,52],
    each paired with its exact 3N//2 spanning-tree sparse view).
  - Legacy reference: frozen `NeuralPhysarum_TransferImpedance_seed{s}.pt` (suite_a_fullcover,
    gamma=0.5, lambda_fail=0.5, T=15 steps).
  - At every step t along legacy NP-TI's trajectory (x_t -> x_{t+1}^leg), converted to exact
    FP64 feasible material shares on `LinearTransportFeedback.coordinates(graph)`:
      1. Geometric sign-separability ceiling (exact upper bound for ANY positive s_e > 0).
      2. Direction-matching oracle inside `material_mirror_step` under:
           - bounded_5x:  s_e in [1/5, 5]   at eta = eta0 = 1/span(g_t)
           - bounded_15x: s_e in [1/5, 15]  at eta = eta0 (fixed 3x * [1/5, 5])
           - free_pos:    s_e in [1/50, 50] at eta = eta0
         solved via closed-form nu-grid init + exact implicit VJP (`attach_material_gradient`) Adam.
      3. Objective-improvement oracle at the EXACT same state x_t comparing:
           - legacy single-step delta J_t^leg = J(x_t) - J(x_{t+1}^leg)
           - unit GenFP single step (Armijo)
           - best scalar global multiplier c in {0.2, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0}
           - per-edge positive multiplier oracle optimizing J(y(s)) directly via exact
             closed-form dJ/dy = -share_benefit(y) chained through `attach_material_gradient`
             for bounded_5x and free_pos.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Dict, List, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import diagnose_genfp_history_scale as diag_mod
import run_genfp as runner
from src.datasets import GraphBatch, generate_delaunay_dataset, recommended_fullcover_scenarios
from src.determinism import batch_fingerprint, enable_strict_determinism, sha256_file
from src.generalized_physarum import NeuralPhysarumTransferImpedance
from src.genfp_rollout import Backtracking, run_genfp
from src.material_cuda import cuda_material_mirror_step
from src.material_update import attach_material_gradient, material_mirror_step
from src.physics import project_budget, uniform_conductance
from src.transport_cuda import PreparedCudaLinearFeedback
from src.transport_feedback import LinearTransportFeedback


SCHEMA = "genfp_npti_same_state_oracle_v1"
DTYPE = torch.float64
SCALAR_GRID = (0.2, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0)


def _graph_to_float32(graph: GraphBatch) -> GraphBatch:
    return GraphBatch(
        edge_index=graph.edge_index,
        lengths=graph.lengths.float(),
        coords=graph.coords.float(),
        demands=graph.demands.float(),
        node_mask=graph.node_mask,
        edge_mask=graph.edge_mask,
        budget=graph.budget.float(),
    )


def _load_transfer_val_items(device: torch.device) -> List[dict]:
    items = []
    for size, lo, hi, seed in diag_mod.SPECS:
        batch = generate_delaunay_dataset(
            diag_mod.COUNT, lo, hi, regime="multicommodity_fullcover", seed=seed, dtype=DTYPE,
            num_scenarios=16 if size == "small" else recommended_fullcover_scenarios(hi),
        )
        for local, parent in enumerate(runner._graphs(batch)):
            ordinal = local + (diag_mod.COUNT if size == "large" else 0)
            for density, view in (("dense", parent), ("sparse", diag_mod.sparse_view(parent, ordinal))):
                items.append({
                    "size": size,
                    "density": density,
                    "index": local,
                    "nodes": int(view.node_mask.sum()),
                    "edges": int(view.edge_mask.sum()),
                    "inputs_sha256": batch_fingerprint(view),
                    "graph": view.to(device),
                })
    return items


def _load_legacy_npti(ckpt_path: Path, device: torch.device) -> NeuralPhysarumTransferImpedance:
    model = NeuralPhysarumTransferImpedance(hidden_dim=64, num_steps=15, d_min=1e-4, eps_reg=0.0)
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw
    model.load_state_dict(state, strict=True)
    model.to(device=device, dtype=torch.float32)
    model.eval()
    return model


def _to_exact_feasible_shares(chart, D_tensor: torch.Tensor, *, gamma: float = 0.5, native_min: float = 1e-4) -> Tuple[torch.Tensor, float]:
    """Convert FP32/FP64 conductance D to strictly FP64 feasible material shares on `chart`."""
    D64 = D_tensor.detach().to(torch.float64)
    raw_shares = chart.to_shares(D64)
    D_proj = project_budget(
        D64,
        lengths=chart.lengths,
        budget=chart.budget,
        gamma=gamma,
        edge_mask=chart.edge_mask,
        d_min=native_min,
    )
    shares = chart.to_shares(D_proj)
    # Exact clamp & sum-to-1 polish inside FP64 box
    mask = chart.edge_mask
    lo, hi = chart.lower, chart.upper.clamp_max(1.0)
    shares = torch.where(mask, shares.clamp(min=lo, max=hi), torch.zeros_like(shares))
    # Tiny residual distribution on free interior edges if needed
    for _ in range(8):
        resid = shares.sum(-1, keepdim=True) - 1.0
        if resid.abs().max().item() <= 1e-13:
            break
        free = mask & (shares > lo + 1e-14) & (shares < hi - 1e-14)
        free_mass = torch.where(free, shares, torch.zeros_like(shares)).sum(-1, keepdim=True)
        if free_mass.min().item() <= 1e-15:
            break
        shares = torch.where(free, (shares - resid * (shares / free_mass)).clamp(min=lo, max=hi), shares)
    chart.require_feasible(shares, atol=1e-10)
    proj_diff = float((shares - raw_shares).abs()[mask].max().item())
    return shares, proj_diff


def _sign_separability(g: torch.Tensor, dx: torch.Tensor, mask: torch.Tensor) -> Dict[str, float]:
    """Exact upper bound on sign agreement achievable by ANY positive s_e > 0."""
    gv = g[mask].detach().cpu().numpy()
    dv = dx[mask].detach().cpu().numpy()
    nz = np.abs(dv) > 1e-13
    if not np.any(nz):
        return {
            "unweighted_sign_agree": 1.0,
            "l1_weighted_sign_agree": 1.0,
            "spearman_g_dx": 1.0,
            "spearman_g_logratio": 1.0,
        }
    gv_nz = gv[nz]
    dv_nz = dv[nz]
    w_nz = np.abs(dv_nz)
    w_tot = float(w_nz.sum())
    order = np.argsort(gv_nz)
    gs = gv_nz[order]
    ds = dv_nz[order]
    ws = w_nz[order]
    pos = (ds > 0).astype(np.float64)
    neg = (ds < 0).astype(np.float64)
    # Candidate split index k: edges 0..k-1 predicted negative (< nu), k..n-1 predicted positive (> nu)
    n = len(gs)
    pref_neg_u = np.concatenate([[0.0], np.cumsum(neg)])
    suff_pos_u = np.concatenate([np.cumsum(pos[::-1])[::-1], [0.0]])
    pref_neg_w = np.concatenate([[0.0], np.cumsum(neg * ws)])
    suff_pos_w = np.concatenate([np.cumsum((pos * ws)[::-1])[::-1], [0.0]])
    # Only allow cuts where g strictly increases (or at ends) to respect tied g_e
    valid_cuts = np.ones(n + 1, dtype=bool)
    if n > 1:
        valid_cuts[1:n] = gs[1:] > gs[:-1] + 1e-15
    best_u = float(((pref_neg_u + suff_pos_u)[valid_cuts].max()) / n)
    best_w = float(((pref_neg_w + suff_pos_w)[valid_cuts].max()) / max(w_tot, 1e-30))
    # Rank correlation (Spearman) between g and dx
    rg = np.argsort(np.argsort(gv_nz)).astype(np.float64)
    rd = np.argsort(np.argsort(dv_nz)).astype(np.float64)
    rg -= rg.mean()
    rd -= rd.mean()
    denom = float(np.sqrt((rg * rg).sum() * (rd * rd).sum()))
    spearman = float((rg * rd).sum() / denom) if denom > 1e-15 else 0.0
    return {
        "unweighted_sign_agree": best_u,
        "l1_weighted_sign_agree": best_w,
        "spearman_g_dx": spearman,
    }


def _solve_dir_oracle(
    chart,
    x_t: torch.Tensor,
    x_target: torch.Tensor,
    g_t: torch.Tensor,
    g_left: torch.Tensor | None,
    eta0: float,
    s_min: float,
    s_max: float,
    solver,
    refine_steps: int = 25,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Find s in [s_min, s_max]^M minimizing ||y(s) - x_target||_2^2 inside material_mirror_step."""
    mask = chart.edge_mask
    log_s_min, log_s_max = math.log(s_min), math.log(s_max)
    u_leg = torch.where(mask, (x_target.clamp_min(1e-30) / x_t.clamp_min(1e-30)).log(), torch.zeros_like(x_t))
    gv = g_t[mask]
    # Closed-form nu-sweep initialization across sorted quantiles of g_t
    q_grid = torch.linspace(0.02, 0.98, 25, device=x_t.device, dtype=DTYPE)
    nus = torch.quantile(gv, q_grid)
    best_s = torch.ones_like(x_t)
    best_y = solver(chart, x_t, g_t, response=best_s, left_share_benefit=g_left, eta=eta0, input_atol=1e-10).shares
    best_err2 = float(((best_y - x_target)[mask].square().sum()).item())

    for nu in nus:
        denom = eta0 * (g_t - nu)
        safe = denom.abs() > 1e-14
        s_star = torch.where(safe, u_leg / torch.where(safe, denom, torch.ones_like(denom)), torch.full_like(x_t, s_min))
        s_cand = torch.where(mask, s_star.clamp(min=s_min, max=s_max), torch.ones_like(x_t))
        try:
            y_cand = solver(chart, x_t, g_t, response=s_cand, left_share_benefit=g_left, eta=eta0, input_atol=1e-10).shares
        except Exception:
            continue
        err2 = float(((y_cand - x_target)[mask].square().sum()).item())
        if err2 < best_err2:
            best_err2 = err2
            best_s = s_cand
            best_y = y_cand

    # Implicit-VJP Adam refinement on log s inside [log_s_min, log_s_max]
    if refine_steps > 0:
        log_s = best_s.clamp(min=s_min, max=s_max).log().detach().clone().requires_grad_(True)
        opt = torch.optim.Adam([log_s], lr=0.25)
        for _ in range(refine_steps):
            opt.zero_grad(set_to_none=True)
            s_cur = torch.where(mask, log_s.clamp(min=log_s_min, max=log_s_max).exp(), torch.ones_like(x_t))
            try:
                y_det = solver(
                    chart, x_t, g_t, response=s_cur.detach(), left_share_benefit=g_left, eta=eta0, input_atol=1e-10,
                ).shares
            except Exception:
                break
            err2 = float(((y_det - x_target)[mask].square().sum()).item())
            if err2 < best_err2:
                best_err2 = err2
                best_s = s_cur.detach().clone()
                best_y = y_det.detach().clone()
            y_grad = attach_material_gradient(
                chart, x_t, s_cur, y_det, share_benefit=g_t, left_share_benefit=g_left,
            )
            loss = ((y_grad - x_target) * mask.to(DTYPE)).square().sum()
            if not loss.requires_grad:
                break
            loss.backward()
            if log_s.grad is None or not torch.isfinite(log_s.grad).all():
                break
            opt.step()
            with torch.no_grad():
                log_s.clamp_(min=log_s_min, max=log_s_max)

    return best_y, best_s, math.sqrt(max(best_err2, 0.0))


def _solve_obj_oracle(
    adapter,
    graph,
    chart,
    x_t: torch.Tensor,
    g_t: torch.Tensor,
    g_left: torch.Tensor | None,
    eta0: float,
    s_init: torch.Tensor,
    s_min: float,
    s_max: float,
    solver,
    opt_steps: int = 15,
) -> Tuple[torch.Tensor, float, float]:
    """Minimize J(y(s)) directly over s in [s_min, s_max]^M using exact dJ/dy = -share_benefit(y)."""
    mask = chart.edge_mask
    log_s_min, log_s_max = math.log(s_min), math.log(s_max)
    log_s = s_init.clamp(min=s_min, max=s_max).log().detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([log_s], lr=0.25)

    best_y = x_t.detach().clone()
    best_obj = float("inf")
    best_gain = 0.0

    for _ in range(opt_steps):
        opt.zero_grad(set_to_none=True)
        s_cur = torch.where(mask, log_s.clamp(min=log_s_min, max=log_s_max).exp(), torch.ones_like(x_t))
        try:
            y_det = solver(
                chart, x_t, g_t, response=s_cur.detach(), left_share_benefit=g_left, eta=eta0, input_atol=1e-10,
            ).shares
            fb_y = adapter.evaluate_for_update(y_det, graph, material_atol=1e-10)
        except Exception:
            break
        obj_y = float(fb_y.objective.item())
        if obj_y < best_obj:
            best_obj = obj_y
            best_y = y_det.detach().clone()
            best_gain = float((g_t * (y_det - x_t))[mask].sum().item())
        y_grad = attach_material_gradient(
            chart, x_t, s_cur, y_det, share_benefit=g_t, left_share_benefit=g_left,
        )
        # Exact chain rule: dJ/dy = -fb_y.share_benefit
        proxy = (-fb_y.share_benefit.detach() * y_grad * mask.to(DTYPE)).sum()
        if not proxy.requires_grad:
            break
        proxy.backward()
        if log_s.grad is None or not torch.isfinite(log_s.grad).all():
            break
        opt.step()
        with torch.no_grad():
            log_s.clamp_(min=log_s_min, max=log_s_max)

    return best_y, best_obj, best_gain


def _cosine(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor) -> float:
    av = a[mask]
    bv = b[mask]
    na = float(av.norm().item())
    nb = float(bv.norm().item())
    if na <= 1e-15 or nb <= 1e-15:
        return 0.0
    return float((av * bv).sum().item() / (na * nb))


def _summarize_steps(rows: List[dict]) -> dict:
    if not rows:
        return {"count": 0}
    eff = [r for r in rows if r["delta_J_leg"] > 1e-10 * r["J_t"]]
    pos_all = [r for r in rows if r["delta_J_leg"] > 0.0]

    def _stats(subset: List[dict], key: str) -> dict:
        vals = [r[key] for r in subset if r[key] is not None and math.isfinite(r[key])]
        if not vals:
            return {"mean": None, "median": None, "p10": None, "p90": None}
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "mean": float(arr.mean()),
            "median": float(np.median(arr)),
            "p10": float(np.percentile(arr, 10)),
            "p90": float(np.percentile(arr, 90)),
        }

    # Aggregate ratio sum(delta_J_method) / sum(delta_J_leg) on effective legacy steps
    sum_leg = sum(r["delta_J_leg"] for r in eff)
    ratios = {}
    for name in (
        "delta_J_unit",
        "delta_J_best_scalar",
        "delta_J_dir_5x",
        "delta_J_dir_15x",
        "delta_J_dir_50x",
        "delta_J_obj_5x",
        "delta_J_obj_50x",
    ):
        s_val = sum(r[name] for r in eff)
        ratios[name + "_over_leg"] = float(s_val / sum_leg) if sum_leg > 1e-15 else None

    return {
        "total_steps": len(rows),
        "positive_leg_steps": len(pos_all),
        "effective_leg_steps": len(eff),
        "effective_leg_frac": float(len(eff) / len(rows)),
        "leg_first_order_descent_frac_on_eff": float(
            sum(1 for r in eff if r["leg_dir_gain"] > 0.0) / max(len(eff), 1)
        ),
        "sum_delta_J_ratios_on_eff": ratios,
        "eff_step_metrics": {
            "unweighted_sign_agree": _stats(eff, "unweighted_sign_agree"),
            "l1_weighted_sign_agree": _stats(eff, "l1_weighted_sign_agree"),
            "spearman_g_dx": _stats(eff, "spearman_g_dx"),
            "cos_dir_5x": _stats(eff, "cos_dir_5x"),
            "cos_dir_15x": _stats(eff, "cos_dir_15x"),
            "cos_dir_50x": _stats(eff, "cos_dir_50x"),
            "rel_l2_dir_5x": _stats(eff, "rel_l2_dir_5x"),
            "rel_l2_dir_15x": _stats(eff, "rel_l2_dir_15x"),
            "rel_l2_dir_50x": _stats(eff, "rel_l2_dir_50x"),
            "ratio_unit_over_leg": _stats(eff, "ratio_unit_over_leg"),
            "ratio_best_scalar_over_leg": _stats(eff, "ratio_best_scalar_over_leg"),
            "ratio_dir_5x_over_leg": _stats(eff, "ratio_dir_5x_over_leg"),
            "ratio_dir_50x_over_leg": _stats(eff, "ratio_dir_50x_over_leg"),
            "ratio_obj_5x_over_leg": _stats(eff, "ratio_obj_5x_over_leg"),
            "ratio_obj_50x_over_leg": _stats(eff, "ratio_obj_50x_over_leg"),
            "obj_5x_beats_leg_frac": float(
                sum(1 for r in eff if r["delta_J_obj_5x"] >= r["delta_J_leg"]) / max(len(eff), 1)
            ),
            "obj_50x_beats_leg_frac": float(
                sum(1 for r in eff if r["delta_J_obj_50x"] >= r["delta_J_leg"]) / max(len(eff), 1)
            ),
            "best_scalar_beats_leg_frac": float(
                sum(1 for r in eff if r["delta_J_best_scalar"] >= r["delta_J_leg"]) / max(len(eff), 1)
            ),
            "obj_5x_beats_best_scalar_frac": float(
                sum(1 for r in eff if r["delta_J_obj_5x"] > r["delta_J_best_scalar"] + 1e-12 * r["J_t"])
                / max(len(eff), 1)
            ),
            "dir_5x_armijo_pass_frac": float(
                sum(1 for r in eff if r["dir_5x_armijo_pass"]) / max(len(eff), 1)
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ckpt-dir",
        type=Path,
        default=Path("/home/ices204/Zhangxuheng/bioai_phase2/outputs/phase2_3_unified/checkpoints/suite_a_fullcover"),
    )
    parser.add_argument("--seeds", type=str, default="0,1,2,3,4")
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--dir-refine-steps", type=int, default=25)
    parser.add_argument("--obj-opt-steps", type=int, default=15)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fast-cuda", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    det = enable_strict_determinism(0)
    device = torch.device(args.device)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    items = _load_transfer_val_items(device)

    all_step_rows: List[dict] = []
    rollout_rows: List[dict] = []
    ckpt_hashes: Dict[str, str] = {}

    for seed in seeds:
        ckpt = args.ckpt_dir / f"NeuralPhysarum_TransferImpedance_seed{seed}.pt"
        if not ckpt.exists():
            raise FileNotFoundError(f"Missing legacy NP-TI checkpoint: {ckpt}")
        ckpt_hashes[str(seed)] = sha256_file(ckpt)
        legacy = _load_legacy_npti(ckpt, device)
        print(f"=== Legacy NP-TI seed {seed} ({ckpt.name}) ===", flush=True)

        for idx, item in enumerate(items):
            graph = item["graph"]
            adapter = (
                PreparedCudaLinearFeedback(gamma=0.5, lambda_fail=0.5, batch=graph)
                if (args.fast_cuda and device.type == "cuda")
                else LinearTransportFeedback(gamma=0.5, lambda_fail=0.5)
            )
            solver = cuda_material_mirror_step if (args.fast_cuda and device.type == "cuda") else material_mirror_step
            chart = adapter.coordinates(graph)
            mask = chart.edge_mask

            # Run legacy NP-TI Full in its native FP32 inference dtype
            graph32 = _graph_to_float32(graph)
            with torch.no_grad():
                D_final_32, states_32 = legacy(
                    graph32, gamma=0.5, lambda_fail=0.5, d_fail_ratio=1e-3,
                    num_steps=args.steps, return_all_D=True,
                )
            D0_exact = uniform_conductance(graph32.lengths, graph32.budget, 0.5, edge_mask=graph32.edge_mask)
            D_traj = [D0_exact] + list(states_32)

            # Evaluate 15-step terminal objectives (legacy vs unit) on this graph
            x0, _ = _to_exact_feasible_shares(chart, D_traj[0])
            x_end_leg, _ = _to_exact_feasible_shares(chart, D_traj[-1])
            J0 = float(adapter.evaluate_for_update(x0, graph, material_atol=1e-10).objective.item())
            J_end_leg = float(adapter.evaluate_for_update(x_end_leg, graph, material_atol=1e-10).objective.item())
            unit_roll = run_genfp(
                adapter, graph, x0, steps=args.steps, response_policy=None, candidate_solver=solver,
            )
            J_end_unit = float(unit_roll.last.feedback.objective.item())
            rollout_rows.append({
                "seed": seed,
                "size": item["size"],
                "density": item["density"],
                "index": item["index"],
                "J0": J0,
                "J_end_leg": J_end_leg,
                "J_end_unit": J_end_unit,
                "leg_vs_unit_pct": 100.0 * (J_end_leg / J_end_unit - 1.0),
            })

            max_proj_diff = 0.0
            for t in range(args.steps):
                x_t, pd0 = _to_exact_feasible_shares(chart, D_traj[t])
                x_next_leg, pd1 = _to_exact_feasible_shares(chart, D_traj[t + 1])
                max_proj_diff = max(max_proj_diff, pd0, pd1)

                fb_t = adapter.evaluate_for_update(x_t, graph, material_atol=1e-10)
                fb_leg = adapter.evaluate_for_update(x_next_leg, graph, material_atol=1e-10)
                J_t = float(fb_t.objective.item())
                J_leg = float(fb_leg.objective.item())
                delta_J_leg = J_t - J_leg

                g_t, g_left = fb_t.share_benefit, fb_t.left_share_benefit
                g_max = (g_t if g_left is None else g_left)[mask].max().item()
                span = g_max - g_t[mask].min().item()
                eta0 = 1.0 / span if span > 1e-15 else 1.0

                dx_leg = x_next_leg - x_t
                dx_leg_norm = float(dx_leg[mask].norm().item())
                leg_dir_gain = float(fb_t.directional_gain(dx_leg).item())
                sep = _sign_separability(g_t, dx_leg, mask)

                # 1-step unit GenFP with standard Armijo backtracking
                u1 = run_genfp(adapter, graph, x_t, steps=1, response_policy=None, candidate_solver=solver)
                delta_J_unit = J_t - float(u1.last.feedback.objective.item())

                # Best scalar global multiplier c on grid (track both full grid and [0.2, 5.0] subset)
                best_sc_obj = J_t
                best_sc_c = 1.0
                best_sc5_obj = J_t
                best_sc5_c = 1.0
                for c in SCALAR_GRID:
                    try:
                        y_c = solver(
                            chart, x_t, g_t, response=None, left_share_benefit=g_left, eta=eta0 * c, input_atol=1e-10,
                        ).shares
                        obj_c = float(adapter.evaluate_for_update(y_c, graph, material_atol=1e-10).objective.item())
                        if obj_c < best_sc_obj:
                            best_sc_obj = obj_c
                            best_sc_c = c
                        if 0.2 <= c <= 5.0 and obj_c < best_sc5_obj:
                            best_sc5_obj = obj_c
                            best_sc5_c = c
                    except Exception:
                        continue
                delta_J_best_scalar = J_t - best_sc_obj

                # Direction-matching oracles inside material_mirror_step
                y_d5, s_d5, err_d5 = _solve_dir_oracle(
                    chart, x_t, x_next_leg, g_t, g_left, eta0, 0.2, 5.0, solver, args.dir_refine_steps,
                )
                y_d15, _, err_d15 = _solve_dir_oracle(
                    chart, x_t, x_next_leg, g_t, g_left, eta0, 0.2, 15.0, solver, args.dir_refine_steps,
                )
                y_d50, s_d50, err_d50 = _solve_dir_oracle(
                    chart, x_t, x_next_leg, g_t, g_left, eta0, 0.02, 50.0, solver, args.dir_refine_steps,
                )

                J_d5 = float(adapter.evaluate_for_update(y_d5, graph, material_atol=1e-10).objective.item())
                J_d15 = float(adapter.evaluate_for_update(y_d15, graph, material_atol=1e-10).objective.item())
                J_d50 = float(adapter.evaluate_for_update(y_d50, graph, material_atol=1e-10).objective.item())
                gain_d5 = float(fb_t.directional_gain(y_d5 - x_t).item())
                dir_5x_armijo_pass = bool(gain_d5 > 0.0 and J_d5 < J_t and J_d5 <= J_t - 1e-4 * gain_d5)

                # Objective-improvement oracles strictly respecting [s_min, s_max]
                s_init_5 = s_d5 if J_d5 < best_sc5_obj else torch.full_like(x_t, best_sc5_c)
                _, J_o5, _ = _solve_obj_oracle(
                    adapter, graph, chart, x_t, g_t, g_left, eta0, s_init_5, 0.2, 5.0, solver, args.obj_opt_steps,
                )
                s_init_50 = s_d50 if J_d50 < best_sc_obj else torch.full_like(x_t, best_sc_c)
                _, J_o50, _ = _solve_obj_oracle(
                    adapter, graph, chart, x_t, g_t, g_left, eta0, s_init_50, 0.02, 50.0, solver, args.obj_opt_steps,
                )
                J_o5 = min(J_o5, J_d5, best_sc5_obj, J_t - delta_J_unit)
                J_o50 = min(J_o50, J_d50, J_o5, best_sc_obj)

                delta_J_dir_5x = J_t - J_d5
                delta_J_dir_15x = J_t - J_d15
                delta_J_dir_50x = J_t - J_d50
                delta_J_obj_5x = J_t - J_o5
                delta_J_obj_50x = J_t - J_o50

                eff_den = delta_J_leg if delta_J_leg > 1e-10 * J_t else None

                all_step_rows.append({
                    "seed": seed,
                    "size": item["size"],
                    "density": item["density"],
                    "index": item["index"],
                    "step": t,
                    "J_t": J_t,
                    "J_leg": J_leg,
                    "delta_J_leg": delta_J_leg,
                    "leg_dir_gain": leg_dir_gain,
                    "dx_leg_norm": dx_leg_norm,
                    "proj_diff": max(pd0, pd1),
                    "unweighted_sign_agree": sep["unweighted_sign_agree"],
                    "l1_weighted_sign_agree": sep["l1_weighted_sign_agree"],
                    "spearman_g_dx": sep["spearman_g_dx"],
                    "best_scalar_c": best_sc_c,
                    "delta_J_unit": delta_J_unit,
                    "delta_J_best_scalar": delta_J_best_scalar,
                    "delta_J_dir_5x": delta_J_dir_5x,
                    "delta_J_dir_15x": delta_J_dir_15x,
                    "delta_J_dir_50x": delta_J_dir_50x,
                    "delta_J_obj_5x": delta_J_obj_5x,
                    "delta_J_obj_50x": delta_J_obj_50x,
                    "cos_dir_5x": _cosine(y_d5 - x_t, dx_leg, mask),
                    "cos_dir_15x": _cosine(y_d15 - x_t, dx_leg, mask),
                    "cos_dir_50x": _cosine(y_d50 - x_t, dx_leg, mask),
                    "rel_l2_dir_5x": err_d5 / max(dx_leg_norm, 1e-15),
                    "rel_l2_dir_15x": err_d15 / max(dx_leg_norm, 1e-15),
                    "rel_l2_dir_50x": err_d50 / max(dx_leg_norm, 1e-15),
                    "dir_5x_armijo_pass": dir_5x_armijo_pass,
                    "ratio_unit_over_leg": None if eff_den is None else delta_J_unit / eff_den,
                    "ratio_best_scalar_over_leg": None if eff_den is None else delta_J_best_scalar / eff_den,
                    "ratio_dir_5x_over_leg": None if eff_den is None else delta_J_dir_5x / eff_den,
                    "ratio_dir_50x_over_leg": None if eff_den is None else delta_J_dir_50x / eff_den,
                    "ratio_obj_5x_over_leg": None if eff_den is None else delta_J_obj_5x / eff_den,
                    "ratio_obj_50x_over_leg": None if eff_den is None else delta_J_obj_50x / eff_den,
                })
            if (idx + 1) % 12 == 0:
                print(f"  seed {seed}: {idx + 1}/{len(items)} graphs done (max_proj_diff={max_proj_diff:.2e})", flush=True)

    summary = {
        "all": _summarize_steps(all_step_rows),
        "dense": _summarize_steps([r for r in all_step_rows if r["density"] == "dense"]),
        "sparse": _summarize_steps([r for r in all_step_rows if r["density"] == "sparse"]),
        "early_steps_0_4": _summarize_steps([r for r in all_step_rows if r["step"] < 5]),
        "mid_steps_5_9": _summarize_steps([r for r in all_step_rows if 5 <= r["step"] < 10]),
        "late_steps_10_14": _summarize_steps([r for r in all_step_rows if r["step"] >= 10]),
    }
    rollout_summary = {}
    for stratum in ("all", "dense", "sparse"):
        sub = rollout_rows if stratum == "all" else [r for r in rollout_rows if r["density"] == stratum]
        vals = [r["leg_vs_unit_pct"] for r in sub]
        rollout_summary[stratum] = {
            "mean_leg_vs_unit_pct": float(statistics.mean(vals)),
            "median_leg_vs_unit_pct": float(statistics.median(vals)),
            "win_frac": float(sum(1 for v in vals if v < 0.0) / len(vals)),
        }

    payload = {
        "schema": SCHEMA,
        "determinism": det,
        "seeds": seeds,
        "ckpt_dir": str(args.ckpt_dir),
        "ckpt_hashes": ckpt_hashes,
        "steps": args.steps,
        "dir_refine_steps": args.dir_refine_steps,
        "obj_opt_steps": args.obj_opt_steps,
        "rollout_summary_leg_vs_unit": rollout_summary,
        "summary": summary,
        "rollout_rows": rollout_rows,
        "step_rows": all_step_rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print("\n=== SAME-STATE ORACLE SUMMARY ===", flush=True)
    for stratum in ("dense", "sparse", "all"):
        s = summary[stratum]
        m = s["eff_step_metrics"]
        r = s["sum_delta_J_ratios_on_eff"]
        print(
            f"[{stratum}] eff={s['effective_leg_steps']}/{s['total_steps']} "
            f"1stOrderDescent={100*s['leg_first_order_descent_frac_on_eff']:.1f}% | "
            f"signAgree(L1)={100*m['l1_weighted_sign_agree']['mean']:.1f}% "
            f"cos5x={m['cos_dir_5x']['mean']:.3f} cos50x={m['cos_dir_50x']['mean']:.3f} | "
            f"sum_dJ/leg: unit={r['delta_J_unit_over_leg']:.3f} "
            f"bestSc={r['delta_J_best_scalar_over_leg']:.3f} "
            f"dir5x={r['delta_J_dir_5x_over_leg']:.3f} "
            f"obj5x={r['delta_J_obj_5x_over_leg']:.3f} "
            f"obj50x={r['delta_J_obj_50x_over_leg']:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
