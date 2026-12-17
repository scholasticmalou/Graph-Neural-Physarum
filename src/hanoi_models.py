"""Phase 2.4 Nonlinear Hydraulic Models & Fair Baselines for EPANET Hanoi / Municipal WDNs.

Implements:
  1. Pure-forward exact nonlinear envelope + single-solve tangent adjoint sensitivity oracle
     (`compute_nonlinear_forward_sensitivities`), runnable inside `torch.inference_mode()` with
     ZERO backward autograd tape, verified to float64 machine precision against implicit autograd.
  2. `run_nonlinear_gen_physarum_fp`: 0-parameter pure-forward Generalized Nonlinear Physarum
     fixed-point / damped mirror dynamics on the box-constrained budget manifold.
  3. `NonlinearNeuralPhysarumAdjoint`: ~5.6k-param pure-forward (zero inference autograd)
     edge-local adaptive preconditioner using exact decomposed nominal + N-1 power & head-adjoint
     forces, nonlinear tangent leverage, box-bound proximity, and multi-timescale EMA momentum.
  4. `NonlinearLearnedMirrorDescentL2O`: ~5.5k-param fair Tier-3 coordinate-wise L2O baseline
     using PyTorch autograd through the exact implicit Hazen-Williams solver.
  5. `run_linear_kirchhoff_proxy`: Linear Kirchhoff (alpha=1, gamma_eff=1.5/4.8704) baseline
     directly quantifying the cost of ignoring nonlinear turbulent Hazen-Williams physics.
  6. `run_nonlinear_pgd` & `run_best_known_nonlinear_ref`: Projected mirror gradient descent
     and 4-start high-precision reference optimizer + commercial discrete diameter rounding audit.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .hanoi_hydraulics import (
    HANOI_COMMERCIAL_METERS,
    HANOI_COST_COEFF,
    HANOI_COST_GAMMA,
    HANOI_D_MAX,
    HANOI_D_MIN,
    HW_ALPHA,
    HW_KAPPA,
    HW_OMEGA_EPANET,
    WATER_GAMMA_KW,
    WaterNetworkBatch,
    _assemble_gga_system,
    _compute_resistance_coeff,
    _headloss_and_deriv_q,
    _solve_hw_newton_f64,
    combine_hydraulic_objective,
    compute_hanoi_objective,
    compute_head_penalty,
    empty_n1_hydraulic_metrics,
    pipe_cost,
    project_box_budget,
    reduce_n1_hydraulic_metrics,
    reduce_nominal_hydraulic_metrics,
    solve_hazen_williams,
)


def _solve_single_state_sensitivities_f64(
    d64: torch.Tensor,
    lengths64: torch.Tensor,
    roughness64: torch.Tensor,
    edge_index: torch.Tensor,
    demands64: torch.Tensor,
    res_idx: torch.Tensor,
    res_head64: torch.Tensor,
    h_min64: torch.Tensor,
    node_mask: torch.Tensor,
    edge_mask: torch.Tensor,
    *,
    smooth_tau: float = 0.25,
    log_head_scale: Optional[float] = None,
    log_power_scale_kw: Optional[float] = None,
    compute_leverage: bool = False,
    omega: float = HW_OMEGA_EPANET,
    alpha: float = HW_ALPHA,
    kappa: float = HW_KAPPA,
    eps_q: float = 1e-14,
    res_mask: Optional[torch.Tensor] = None,
    res_heads_node64: Optional[torch.Tensor] = None,
    call_tag: str = "other",
) -> Dict[str, torch.Tensor]:
    """Pure-forward exact float64 GGA solve + exact single-factorization 2-RHS tangent adjoint
    for BOTH hydraulic dissipation power and head-deficit penalty (ZERO autograd!).

    Exact to float64 machine precision for BOTH single-reservoir and unequal-head multi-reservoir
    networks, as well as per-node minimum total head requirements H_min_i = z_i + P_min.
    """
    B, K, N = demands64.shape
    M = edge_index.shape[-1]
    device = d64.device

    H, Q, dH, _, g_tan, J, _ = _solve_hw_newton_f64(
        d64, lengths64, roughness64, edge_index, demands64,
        res_idx, res_head64, node_mask, edge_mask,
        omega=omega, alpha=alpha, kappa=kappa, eps_q=eps_q,
        res_mask=res_mask, res_heads_node64=res_heads_node64,
        call_tag=call_tag,
    )
    if res_mask is None:
        rm = torch.zeros((B, N), dtype=torch.bool, device=device)
        rm.scatter_(1, res_idx.view(B, 1), True)
        rm = rm & node_mask.bool()
    else:
        rm = res_mask.bool() & node_mask.bool()
    user_mask = node_mask.bool() & (~rm)
    um = user_mask.to(torch.float64).unsqueeze(1)
    mask_f = edge_mask.to(torch.float64).unsqueeze(1)

    r = _compute_resistance_coeff(d64, lengths64, roughness64, edge_mask, omega=omega, alpha=alpha, kappa=kappa)
    h_f, _, _ = _headloss_and_deriv_q(Q, r, edge_mask, alpha=alpha, eps_q=eps_q)

    d_safe = d64.clamp_min(1e-6).unsqueeze(1)
    u = edge_index[:, 0, :].unsqueeze(1).expand(B, K, M)
    v = edge_index[:, 1, :].unsqueeze(1).expand(B, K, M)
    diss_k = WATER_GAMMA_KW * (Q * dH * mask_f).sum(dim=-1)  # [B, K]
    if log_power_scale_kw is not None:
        w_p = (1.0 / (1.0 + diss_k.clamp_min(0.0) / log_power_scale_kw)) / float(K)
    else:
        w_p = torch.full((B, K), 1.0 / float(K), dtype=torch.float64, device=device)

    # 1. Exact power adjoint RHS (handles both single-reservoir envelope AND unequal multi-reservoir boundary work!)
    gQ_diss = w_p.unsqueeze(-1) * WATER_GAMMA_KW * dH * mask_f
    gdH_diss = w_p.unsqueeze(-1) * WATER_GAMMA_KW * Q * mask_f
    edge_to_H_diss = (gdH_diss + gQ_diss * g_tan) * mask_f
    gH_diss = torch.zeros((B, K, N), dtype=torch.float64, device=device)
    gH_diss.scatter_add_(2, u, edge_to_H_diss)
    gH_diss.scatter_add_(2, v, -edge_to_H_diss)
    gH_diss = gH_diss * um

    # 2. Exact head-penalty adjoint RHS (supports scalar [B] or per-node [B, N] h_min64)
    h_min_b = h_min64.unsqueeze(1) if h_min64.ndim == 2 else h_min64.view(B, 1, 1)
    deficit_raw = h_min_b - H
    if smooth_tau > 0.0:
        z = deficit_raw / smooth_tau
        eff = torch.nn.functional.softplus(z) * smooth_tau * um
        d_eff_dH = -torch.sigmoid(z) * um
    else:
        eff = torch.relu(deficit_raw) * um
        d_eff_dH = -(deficit_raw > 0.0).to(torch.float64) * um

    if log_head_scale is not None:
        gH_hpen = (d_eff_dH / (1.0 + eff / log_head_scale)) / float(K)
        head_pen = (log_head_scale * torch.log1p(eff / log_head_scale) * um).sum(dim=-1).mean(dim=-1)
    else:
        gH_hpen = (2.0 * eff * d_eff_dH) / float(K)
        head_pen = (eff * eff).sum(dim=-1).mean(dim=-1)

    # Single SPD/pivoted LU solve with batched 2-column RHS: J * [lam_hpen, lam_diss] = [-gH_hpen, -gH_diss]
    # (Pivoted LU matches _ImplicitHazenWilliamsFn.backward and stays exact even when near-zero-flow pipes
    # produce large g_tan entries in J.)
    rhs2 = torch.stack((-gH_hpen, -gH_diss), dim=-1)  # [B, K, N, 2]
    lam2 = torch.linalg.solve(J, rhs2)
    L_chol = None
    lam_hpen = lam2[..., 0] * um
    lam_diss = lam2[..., 1] * um

    dQ_dd = g_tan * kappa * (h_f / d_safe) * mask_f
    dlam_hpen = torch.gather(lam_hpen, 2, u) - torch.gather(lam_hpen, 2, v)
    dlam_diss = torch.gather(lam_diss, 2, u) - torch.gather(lam_diss, 2, v)
    grad_hpen_d = (dlam_hpen * dQ_dd).sum(dim=1) * edge_mask.to(torch.float64)
    grad_diss_d = ((gQ_diss + dlam_diss) * dQ_dd).sum(dim=1) * edge_mask.to(torch.float64)

    diss_kw = diss_k.mean(dim=-1)
    min_head = torch.where(user_mask.unsqueeze(1), H, torch.full_like(H, float("inf"))).amin(dim=(1, 2))

    out: Dict[str, torch.Tensor] = {
        "H": H,
        "Q": Q,
        "dH": dH,
        "user_mask": user_mask,
        "grad_diss_d": grad_diss_d,
        "grad_hpen_d": grad_hpen_d,
        "diss_kw": diss_kw,
        "head_pen": head_pen,
        "min_head": min_head,
        "Q_rms": torch.sqrt((Q * Q).mean(dim=1).clamp_min(1e-24)) * edge_mask.to(torch.float64),
        "dH_rms": torch.sqrt((dH * dH).mean(dim=1).clamp_min(1e-24)) * edge_mask.to(torch.float64),
    }

    if compute_leverage:
        # Exact nonlinear tangent leverage: ell_e = g_tan_e * (R_uu + R_vv - 2 R_uv) in [0, 1]
        eye = torch.eye(N, dtype=torch.float64, device=device).view(1, 1, N, N).expand(B, K, N, N)
        rhs_eye = eye * um.unsqueeze(-1)
        if L_chol is not None:
            R_tan = torch.cholesky_solve(rhs_eye, L_chol)
        else:
            R_tan = torch.linalg.solve(J, rhs_eye)
        R_tan = R_tan * um.unsqueeze(-1) * um.unsqueeze(-2)
        u_e = edge_index[:, 0, :].unsqueeze(1).expand(B, K, M)
        v_e = edge_index[:, 1, :].unsqueeze(1).expand(B, K, M)
        R_uu = torch.gather(R_tan, 2, u_e.unsqueeze(-1).expand(B, K, M, N))
        r_uu = torch.gather(R_uu, 3, u_e.unsqueeze(-1)).squeeze(-1)
        r_uv = torch.gather(R_uu, 3, v_e.unsqueeze(-1)).squeeze(-1)
        R_vv = torch.gather(R_tan, 2, v_e.unsqueeze(-1).expand(B, K, M, N))
        r_vv = torch.gather(R_vv, 3, v_e.unsqueeze(-1)).squeeze(-1)
        r_eff_tan = (r_uu + r_vv - 2.0 * r_uv).clamp_min(0.0)
        lev = (g_tan * r_eff_tan).clamp(0.0, 1.0).mean(dim=1) * edge_mask.to(torch.float64)
        out["leverage"] = lev

    return out


@torch.no_grad()
def compute_nonlinear_forward_sensitivities(
    d: torch.Tensor,
    batch: WaterNetworkBatch,
    *,
    lambda_fail: float = 0.5,
    nom_head_weight: float = 250.0,
    n1_head_weight: float = 15.0,
    n1_power_scale_kw: float = 3000.0,
    n1_head_log_scale: float = 20.0,
    d_fail_ratio: float = 0.05,
    smooth_tau: float = 0.25,
    n1_h_min_offset: float = 10.0,
    d_min: float = HANOI_D_MIN,
    d_max: float = HANOI_D_MAX,
    gamma: float = HANOI_COST_GAMMA,
    cost_coeff: float = HANOI_COST_COEFF,
    return_objective: bool = False,
) -> Dict[str, torch.Tensor]:
    """Pure-forward exact nonlinear gradient decomposition (ZERO autograd, works in inference_mode!).

    Matches compute_hanoi_objective's exact total gradient dJ/dd to float64 machine precision.
    When `return_objective=True`, reuses the ALREADY-solved nominal & N-1 (H, Q, dH) states through
    the exact same shared reduction functions as `compute_hanoi_objective` (zero extra GGA solves!).
    """
    orig_dtype = d.dtype
    device = d.device
    B, M = d.shape
    d64 = d.detach().to(torch.float64)
    L64 = batch.lengths.to(torch.float64)
    C64 = batch.roughness.to(torch.float64)
    dem64 = batch.demands.to(torch.float64)
    rh64 = batch.res_head.to(torch.float64)
    res_mask_all = batch.effective_res_mask()
    res_heads_all = batch.effective_res_heads(dtype=torch.float64)
    hm_node64 = batch.effective_h_min(dtype=torch.float64)
    elev64 = torch.zeros_like(hm_node64) if batch.elevations is None else batch.elevations.to(torch.float64)

    # 1. Nominal state + exact nonlinear tangent leverage
    nom = _solve_single_state_sensitivities_f64(
        d64, L64, C64, batch.edge_index, dem64, batch.res_idx, rh64, hm_node64,
        batch.node_mask, batch.edge_mask,
        smooth_tau=smooth_tau, log_head_scale=None, log_power_scale_kw=None,
        compute_leverage=True,
        res_mask=res_mask_all, res_heads_node64=res_heads_all,
        call_tag="nominal",
    )

    # 2. Exact nonlinear N-1 pipe bursts (batched in one mega solve, ZERO autograd!)
    g_n1_diss = torch.zeros((B, M), dtype=torch.float64, device=device)
    g_n1_hpen = torch.zeros((B, M), dtype=torch.float64, device=device)
    n1_sol: Optional[Dict[str, torch.Tensor]] = None
    counts: List[int] = []
    flat_hm_n1: List[torch.Tensor] = []
    flat_elev_n1: List[torch.Tensor] = []
    flat_em_n1: List[torch.Tensor] = []
    if lambda_fail > 0.0:
        h_min_n1_node = torch.maximum(hm_node64 - n1_h_min_offset, elev64)
        flat_d, flat_L, flat_C, flat_ei, flat_dem = [], [], [], [], []
        flat_res, flat_rh, flat_hm, flat_rm, flat_rhn, flat_nm, flat_em = [], [], [], [], [], [], []
        nb_lists = []
        for b in range(B):
            nb_idx = torch.nonzero(batch.non_bridge_mask[b] & batch.edge_mask[b], as_tuple=False).squeeze(-1)
            nb_lists.append(nb_idx)
            cnt = int(nb_idx.numel())
            counts.append(cnt)
            if cnt == 0:
                continue
            d_rep = d64[b].unsqueeze(0).expand(cnt, M).clone()
            d_rep[torch.arange(cnt, device=device), nb_idx] *= d_fail_ratio
            flat_d.append(d_rep)
            flat_L.append(L64[b].unsqueeze(0).expand(cnt, M))
            flat_C.append(C64[b].unsqueeze(0).expand(cnt, M))
            flat_ei.append(batch.edge_index[b].unsqueeze(0).expand(cnt, 2, M))
            flat_dem.append(dem64[b].unsqueeze(0).expand(cnt, batch.num_scenarios, batch.num_nodes))
            flat_res.append(batch.res_idx[b].expand(cnt))
            flat_rh.append(rh64[b].expand(cnt))
            hm_b = h_min_n1_node[b].unsqueeze(0).expand(cnt, batch.num_nodes)
            flat_hm.append(hm_b)
            flat_hm_n1.append(hm_b)
            flat_elev_n1.append(elev64[b].unsqueeze(0).expand(cnt, batch.num_nodes))
            flat_rm.append(res_mask_all[b].unsqueeze(0).expand(cnt, batch.num_nodes))
            flat_rhn.append(res_heads_all[b].unsqueeze(0).expand(cnt, batch.num_nodes))
            flat_nm.append(batch.node_mask[b].unsqueeze(0).expand(cnt, batch.num_nodes))
            em_b = batch.edge_mask[b].unsqueeze(0).expand(cnt, M)
            flat_em.append(em_b)
            flat_em_n1.append(em_b)

        if flat_d:
            n1_sol = _solve_single_state_sensitivities_f64(
                torch.cat(flat_d, dim=0),
                torch.cat(flat_L, dim=0),
                torch.cat(flat_C, dim=0),
                torch.cat(flat_ei, dim=0),
                torch.cat(flat_dem, dim=0),
                torch.cat(flat_res, dim=0),
                torch.cat(flat_rh, dim=0),
                torch.cat(flat_hm, dim=0),
                torch.cat(flat_nm, dim=0),
                torch.cat(flat_em, dim=0),
                smooth_tau=smooth_tau,
                log_head_scale=n1_head_log_scale,
                log_power_scale_kw=n1_power_scale_kw,
                compute_leverage=False,
                res_mask=torch.cat(flat_rm, dim=0),
                res_heads_node64=torch.cat(flat_rhn, dim=0),
                call_tag="n1",
            )
            cursor = 0
            for b, nb_idx in enumerate(nb_lists):
                cnt = int(nb_idx.numel())
                if cnt == 0:
                    continue
                sl = slice(cursor, cursor + cnt)
                cursor += cnt
                gd = n1_sol["grad_diss_d"][sl].clone()
                gh = n1_sol["grad_hpen_d"][sl].clone()
                rows = torch.arange(cnt, device=device)
                gd[rows, nb_idx] *= d_fail_ratio
                gh[rows, nb_idx] *= d_fail_ratio
                g_n1_diss[b] = gd.mean(dim=0)
                g_n1_hpen[b] = gh.mean(dim=0)

    # Combine exact total gradient dJ/dd matching compute_hanoi_objective
    grad_nom_diss = nom["grad_diss_d"]
    grad_nom_hpen = nom_head_weight * nom["grad_hpen_d"]
    grad_n1_diss = lambda_fail * g_n1_diss
    grad_n1_hpen = lambda_fail * n1_head_weight * g_n1_hpen
    grad_total_d = grad_nom_diss + grad_nom_hpen + grad_n1_diss + grad_n1_hpen

    # Generalized Nonlinear Physarum KKT quantities on box-constrained budget manifold:
    # S_e = -d_e * (dJ/dd_e),  budget weight c_e = cost_coeff * gamma * d_e^gamma * L_e
    # KKT ratio r_e = S_e / c_e  (at KKT optimum, r_e == nu* on all interior edges!)
    mask_f = batch.edge_mask.to(torch.float64)
    c_e = (cost_coeff * gamma * (d64.clamp_min(1e-12) ** gamma) * L64).clamp_min(1e-24)
    S_total = -d64 * grad_total_d
    r_total = (S_total / c_e) * mask_f

    # Exact budget-share weighted mean multiplier nu_bar on the FREE interior set A = {d_min < d_e < d_max}
    # (falls back to all valid edges if all are pinned)
    free = batch.edge_mask & (d64 > d_min * (1.0 + 1e-6)) & (d64 < d_max * (1.0 - 1e-6))
    use_set = torch.where(free.any(dim=-1, keepdim=True), free, batch.edge_mask)
    p_w = c_e * use_set.to(torch.float64)
    p_w = p_w / p_w.sum(dim=-1, keepdim=True).clamp_min(1e-24)
    nu_bar = (p_w * r_total).sum(dim=-1, keepdim=True)  # [B, 1]

    # Exact manifold tangent ascent force in log-diameter space: tau_e = r_e - nu_bar
    # (positive => pipe wants to GROW; negative => pipe wants to SHRINK!)
    tangent_force = (r_total - nu_bar) * mask_f
    # Also decompose signed normalized force components
    r_nom_diss = ((-d64 * grad_nom_diss) / c_e) * mask_f
    r_nom_hpen = ((-d64 * grad_nom_hpen) / c_e) * mask_f
    r_n1_diss = ((-d64 * grad_n1_diss) / c_e) * mask_f
    r_n1_hpen = ((-d64 * grad_n1_hpen) / c_e) * mask_f

    out_dict: Dict[str, Any] = {
        "grad_total_d": grad_total_d.to(orig_dtype),
        "r_total": r_total.to(orig_dtype),
        "nu_bar": nu_bar.to(orig_dtype),
        "tangent_force": tangent_force.to(orig_dtype),
        "r_nom_diss": r_nom_diss.to(orig_dtype),
        "r_nom_hpen": r_nom_hpen.to(orig_dtype),
        "r_n1_diss": r_n1_diss.to(orig_dtype),
        "r_n1_hpen": r_n1_hpen.to(orig_dtype),
        "leverage": nom["leverage"].to(orig_dtype),
        "Q_rms": nom["Q_rms"].to(orig_dtype),
        "dH_rms": nom["dH_rms"].to(orig_dtype),
        "nom_min_head": nom["min_head"].to(orig_dtype),
    }
    if return_objective:
        nom_metrics = reduce_nominal_hydraulic_metrics(
            nom["H"].to(orig_dtype), nom["Q"].to(orig_dtype), nom["dH"].to(orig_dtype),
            batch, nom_head_weight=nom_head_weight, smooth_tau=smooth_tau,
        )
        if lambda_fail > 0.0:
            if n1_sol is not None:
                n1_metrics = reduce_n1_hydraulic_metrics(
                    n1_sol["H"].to(orig_dtype),
                    n1_sol["Q"].to(orig_dtype),
                    n1_sol["dH"].to(orig_dtype),
                    counts,
                    torch.cat(flat_hm_n1, dim=0).to(orig_dtype),
                    n1_sol["user_mask"],
                    torch.cat(flat_em_n1, dim=0),
                    torch.cat(flat_elev_n1, dim=0).to(orig_dtype),
                    batch,
                    n1_head_weight=n1_head_weight,
                    n1_power_scale_kw=n1_power_scale_kw,
                    n1_head_log_scale=n1_head_log_scale,
                    smooth_tau=smooth_tau,
                )
            else:
                zeros = torch.zeros(B, dtype=orig_dtype, device=device)
                n1_metrics = {
                    "mean_n1_diss_kw": zeros,
                    "worst_n1_diss_kw": zeros,
                    "mean_n1_head_loss": zeros,
                    "worst_n1_min_head": batch.res_head.to(orig_dtype).clone(),
                    "mean_n1_min_head": batch.res_head.to(orig_dtype).clone(),
                    "n1_pos_pressure_rate": torch.ones(B, dtype=orig_dtype, device=device),
                    "n1_service_rate": torch.ones(B, dtype=orig_dtype, device=device),
                    "n1_max_deficit": zeros,
                    "mean_n1_obj": zeros,
                }
        else:
            n1_metrics = empty_n1_hydraulic_metrics(nom_metrics)
        out_dict["objective"] = combine_hydraulic_objective(nom_metrics, n1_metrics, lambda_fail=lambda_fail)
    return out_dict


@torch.no_grad()
def run_uniform_water(batch: WaterNetworkBatch, d_min: float = HANOI_D_MIN, d_max: float = HANOI_D_MAX) -> torch.Tensor:
    ones = torch.ones_like(batch.lengths)
    return project_box_budget(ones, batch.lengths, batch.budget, batch.edge_mask, d_min=d_min, d_max=d_max)


@torch.no_grad()
def run_nonlinear_gen_physarum_fp(
    batch: WaterNetworkBatch,
    *,
    num_steps: int = 50,
    lambda_fail: float = 0.5,
    nom_head_weight: float = 250.0,
    n1_head_weight: float = 15.0,
    d_fail_ratio: float = 0.05,
    smooth_tau: float = 0.25,
    n1_h_min_offset: float = 10.0,
    d_min: float = HANOI_D_MIN,
    d_max: float = HANOI_D_MAX,
    step_scale: float = 0.35,
    max_log_step: float = 0.35,
) -> torch.Tensor:
    """0-parameter Pure-Forward Generalized Nonlinear Physarum Fixed-Point / Damped Mirror Flow."""
    d = run_uniform_water(batch, d_min=d_min, d_max=d_max)
    mask_f = batch.edge_mask.to(d.dtype)
    n_edges = mask_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
    ema = torch.zeros_like(d)
    for t in range(num_steps):
        sens = compute_nonlinear_forward_sensitivities(
            d, batch,
            lambda_fail=lambda_fail, nom_head_weight=nom_head_weight, n1_head_weight=n1_head_weight,
            d_fail_ratio=d_fail_ratio, smooth_tau=smooth_tau,
            n1_h_min_offset=n1_h_min_offset, d_min=d_min, d_max=d_max,
        )
        tau = sens["tangent_force"]
        tau_rms = torch.sqrt((tau * tau * mask_f).sum(dim=-1, keepdim=True) / n_edges).clamp_min(1e-12)
        g_norm = (tau / tau_rms) * mask_f
        ema = 0.5 * ema + 0.5 * g_norm
        decay = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * t / max(num_steps, 1)))
        delta = (step_scale * decay * ema).clamp(-max_log_step, max_log_step)
        d = project_box_budget(d * delta.exp(), batch.lengths, batch.budget, batch.edge_mask, d_min=d_min, d_max=d_max)
    return d


@torch.no_grad()
def run_linear_kirchhoff_proxy(
    batch: WaterNetworkBatch,
    *,
    num_steps: int = 50,
    lambda_fail: float = 0.35,
    d_min: float = HANOI_D_MIN,
    d_max: float = HANOI_D_MAX,
) -> torch.Tensor:
    """Linear Kirchhoff (alpha=1) Proxy Baseline — directly measures the nonlinearity gap!

    Maps pipe diameter d_e to linear hydraulic conductance D_e = d_e^kappa (kappa=4.8704)
    so pipe cost c_0 * d_e^1.5 * L_e corresponds to linear conductance cost D_e^(gamma_eff) * L_e
    with gamma_eff = 1.5 / 4.8704 = 0.3080, runs 50-step linear Generalized Physarum Fixed-Point
    (alpha=1, linear resistance r_e ~ L_e / D_e, linear N-1 Sherman-Morrison, zero nonlinear head
    constraints), and projects the resulting diameters onto the exact Hanoi box-budget manifold.
    """
    from .datasets import GraphBatch
    from .generalized_physarum import run_generalized_physarum_fixed_point

    B, K, N = batch.demands.shape
    M = batch.num_edges
    device = batch.lengths.device
    dtype = batch.lengths.dtype

    # Build zero-sum balanced linear demand vectors I (reservoirs inject +sum(q)/R, users withdraw -q)
    res_mask_all = batch.effective_res_mask()
    dem_lin = -batch.demands.clone()
    for b in range(B):
        r_nodes = torch.nonzero(res_mask_all[b], as_tuple=False).squeeze(-1)
        dem_lin[b, :, r_nodes] = 0.0
        total_out = -dem_lin[b].sum(dim=-1, keepdim=True)
        dem_lin[b, :, r_nodes] = total_out / float(max(int(r_nodes.numel()), 1))

    # Normalize lengths & budget to linear GraphBatch convention (sum(L) = B_lin)
    L_norm = batch.lengths / batch.lengths.mean(dim=-1, keepdim=True).clamp_min(1e-6)
    B_lin = (L_norm * batch.edge_mask.to(dtype)).sum(dim=-1)
    g_batch = GraphBatch(
        coords=torch.zeros((B, N, 2), dtype=dtype, device=device) if batch.coords is None else batch.coords,
        edge_index=batch.edge_index,
        lengths=L_norm,
        demands=dem_lin.transpose(1, 2).contiguous(),
        budget=B_lin,
        node_mask=batch.node_mask,
        edge_mask=batch.edge_mask,
    )
    gamma_eff = HANOI_COST_GAMMA / HW_KAPPA  # 1.5 / 4.8704 = 0.30798
    D_lin = run_generalized_physarum_fixed_point(
        g_batch, gamma=gamma_eff, lambda_fail=lambda_fail,
        num_steps=num_steps, damping=0.45, d_min=1e-4, d_fail_ratio=1e-3,
    )
    # Invert D_e = d_e^kappa -> d_raw = D_e^(1/kappa), then exact box-budget project!
    d_raw = D_lin.clamp_min(1e-12) ** (1.0 / HW_KAPPA)
    return project_box_budget(d_raw, batch.lengths, batch.budget, batch.edge_mask, d_min=d_min, d_max=d_max)


def run_nonlinear_pgd(
    batch: WaterNetworkBatch,
    *,
    num_steps: int = 50,
    step_scale: float = 0.35,
    max_log_step: float = 0.35,
    lambda_fail: float = 0.5,
    nom_head_weight: float = 500.0,
    n1_head_weight: float = 15.0,
    d_fail_ratio: float = 0.05,
    smooth_tau: float = 0.25,
    n1_h_min_offset: float = 10.0,
    d_min: float = HANOI_D_MIN,
    d_max: float = HANOI_D_MAX,
) -> torch.Tensor:
    """Fair 50-step Momentum + Cosine RMS-Normalized Projected Log-Gradient Descent (NormGrad_PGD_50).

    Matches `run_nonlinear_gen_physarum_fp` in step count, momentum (beta=0.5), step_scale (0.35),
    and cosine schedule, differing ONLY by using standard Euclidean log-diameter gradients via
    autograd instead of Theorem 5b's cost-manifold natural metric (1 / (gamma * c_0 * d^gamma * L)).
    """
    d = run_uniform_water(batch, d_min=d_min, d_max=d_max)
    mask_f = batch.edge_mask.to(d.dtype)
    n_edges = mask_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
    ema = torch.zeros_like(d)
    best_d = d.clone()
    best_val = torch.full((batch.batch_size,), float("inf"), dtype=d.dtype, device=d.device)

    for t in range(num_steps):
        with torch.enable_grad():
            z = d.detach().clamp_min(1e-6).log().requires_grad_(True)
            d_proj = project_box_budget(z.exp(), batch.lengths, batch.budget, batch.edge_mask, d_min=d_min, d_max=d_max)
            out = compute_hanoi_objective(
                d_proj, batch,
                lambda_fail=lambda_fail, nom_head_weight=nom_head_weight, n1_head_weight=n1_head_weight,
                d_fail_ratio=d_fail_ratio, smooth_tau=smooth_tau,
                n1_h_min_offset=n1_h_min_offset,
            )
            (g_z,) = torch.autograd.grad(out["total"].sum(), z, create_graph=False)

        with torch.no_grad():
            better = out["total"] < best_val
            best_val = torch.where(better, out["total"], best_val)
            best_d = torch.where(better.unsqueeze(-1), d_proj.detach(), best_d)

            g_z = g_z.detach() * mask_f
            g_rms = torch.sqrt((g_z * g_z * mask_f).sum(dim=-1, keepdim=True) / n_edges).clamp_min(1e-12)
            g_norm = (-g_z / g_rms) * mask_f
            ema = 0.5 * ema + 0.5 * g_norm
            decay = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * t / max(num_steps, 1)))
            delta = (step_scale * decay * ema).clamp(-max_log_step, max_log_step)
            d = project_box_budget(d * delta.exp(), batch.lengths, batch.budget, batch.edge_mask, d_min=d_min, d_max=d_max)

    # Check final iterate too
    with torch.no_grad():
        out_f = compute_hanoi_objective(
            d, batch,
            lambda_fail=lambda_fail, nom_head_weight=nom_head_weight, n1_head_weight=n1_head_weight,
            d_fail_ratio=d_fail_ratio, smooth_tau=smooth_tau,
            n1_h_min_offset=n1_h_min_offset,
        )
        better = out_f["total"] < best_val
        best_d = torch.where(better.unsqueeze(-1), d.detach(), best_d)
    return best_d.detach()


def run_best_known_nonlinear_ref(
    batch: WaterNetworkBatch,
    *,
    steps: int = 200,
    lambda_fail: float = 0.5,
    nom_head_weight: float = 500.0,
    n1_head_weight: float = 15.0,
    d_fail_ratio: float = 0.05,
    smooth_tau: float = 0.25,
    n1_h_min_offset: float = 10.0,
    d_min: float = HANOI_D_MIN,
    d_max: float = HANOI_D_MAX,
    seed: int = 0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """4-start high-precision exact nonlinear reference optimizer (GenFP_150 + 3 Adam multi-starts)."""
    B, M = batch.lengths.shape
    device = batch.lengths.device
    dtype = batch.lengths.dtype
    g = torch.Generator(device=device).manual_seed(seed)

    d_unif = run_uniform_water(batch, d_min=d_min, d_max=d_max)
    d_fp = run_nonlinear_gen_physarum_fp(
        batch, num_steps=max(80, steps // 2), lambda_fail=lambda_fail,
        nom_head_weight=nom_head_weight, n1_head_weight=n1_head_weight,
        d_fail_ratio=d_fail_ratio, smooth_tau=smooth_tau, n1_h_min_offset=n1_h_min_offset,
        d_min=d_min, d_max=d_max,
    )
    if batch.d_ref is not None:
        d_s3 = project_box_budget(batch.d_ref, batch.lengths, batch.budget, batch.edge_mask, d_min=d_min, d_max=d_max)
    else:
        d_s3 = project_box_budget(d_fp * torch.exp(0.15 * torch.randn((B, M), generator=g, device=device, dtype=dtype)), batch.lengths, batch.budget, batch.edge_mask, d_min=d_min, d_max=d_max)
    d_s4 = project_box_budget(torch.exp(0.35 * torch.randn((B, M), generator=g, device=device, dtype=dtype)), batch.lengths, batch.budget, batch.edge_mask, d_min=d_min, d_max=d_max)

    starts = [("gen_fp", d_fp), ("uniform", d_unif), ("ref_or_perturb", d_s3), ("random", d_s4)]
    best_d = d_fp.clone()
    with torch.no_grad():
        best_val = compute_hanoi_objective(
            d_fp, batch, lambda_fail=lambda_fail, nom_head_weight=nom_head_weight, n1_head_weight=n1_head_weight,
            d_fail_ratio=d_fail_ratio, smooth_tau=smooth_tau, n1_h_min_offset=n1_h_min_offset,
        )["total"].clone()
    win_counts = {name: 0 for name, _ in starts}
    winner_name = ["gen_fp"] * B

    for name, d_init in starts:
        log_d = d_init.clamp_min(1e-6).log().detach().clone().requires_grad_(True)
        opt = torch.optim.Adam([log_d], lr=0.05 if name == "gen_fp" else 0.08)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.002)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            d_cur = project_box_budget(log_d.exp(), batch.lengths, batch.budget, batch.edge_mask, d_min=d_min, d_max=d_max)
            out = compute_hanoi_objective(
                d_cur, batch,
                lambda_fail=lambda_fail, nom_head_weight=nom_head_weight, n1_head_weight=n1_head_weight,
                d_fail_ratio=d_fail_ratio, smooth_tau=smooth_tau,
                n1_h_min_offset=n1_h_min_offset,
            )
            out["total"].sum().backward()
            with torch.no_grad():
                better = out["total"] < best_val
                for b in range(B):
                    if better[b]:
                        winner_name[b] = name
                best_val = torch.where(better, out["total"], best_val)
                best_d = torch.where(better.unsqueeze(-1), d_cur.detach(), best_d)
            opt.step()
            sched.step()
    for wn in winner_name:
        if wn in win_counts:
            win_counts[wn] += 1
    return best_d.detach(), {"best_start_counts": win_counts}


class NonlinearNeuralPhysarumAdjoint(nn.Module):
    """Pure-Forward (ZERO inference autograd) Nonlinear Neural Physarum with Exact Tangent Adjoint.

    Architecture (~5.6k params, strictly scale/edge-flip/padding invariant):
      Every step computes exact nonlinear GGA + single-solve tangent adjoint forces completely
      inside @torch.no_grad() (verified under torch.inference_mode()), feeding 16 dimensionless
      physics features into a lightweight 2-layer shared edge MLP + learnable KKT skip step.
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        num_steps: int = 15,
        max_step: float = 0.85,
        d_min: float = HANOI_D_MIN,
        d_max: float = HANOI_D_MAX,
    ):
        super().__init__()
        self.num_steps = num_steps
        self.max_step = max_step
        self.d_min = d_min
        self.d_max = d_max
        self.in_dim = 16

        self.net = nn.Sequential(
            nn.Linear(self.in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3),  # (log_precond, mom_logit, slow_blend)
        )
        nn.init.zeros_(self.net[-1].bias)
        nn.init.normal_(self.net[-1].weight, mean=0.0, std=0.005)
        self.raw_skip_lr = nn.Parameter(torch.tensor(math.log(0.35)))

    def forward(
        self,
        batch: WaterNetworkBatch,
        *,
        lambda_fail: float = 0.5,
        nom_head_weight: float = 250.0,
        n1_head_weight: float = 15.0,
        d_fail_ratio: float = 0.05,
        smooth_tau: float = 0.25,
        n1_h_min_offset: float = 10.0,
        num_steps: Optional[int] = None,
        return_all_d: bool = False,
        d_min: Optional[float] = None,
        d_max: Optional[float] = None,
    ) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]]]:
        T = self.num_steps if num_steps is None else num_steps
        d_lo = self.d_min if d_min is None else float(d_min)
        d_hi = self.d_max if d_max is None else float(d_max)
        d0 = run_uniform_water(batch, d_min=d_lo, d_max=d_hi)
        d = d0
        mask_f = batch.edge_mask.to(d.dtype)
        n_edges = mask_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
        log_L = batch.lengths.clamp_min(1e-6).log()
        log_L_mean = (log_L * mask_f).sum(dim=-1, keepdim=True) / n_edges
        log_L_rel = (log_L - log_L_mean) * mask_f
        nb_f = batch.non_bridge_mask.to(d.dtype) * mask_f
        log_d0 = d0.clamp_min(1e-6).log()

        ema_fast = torch.zeros_like(d)
        ema_slow = torch.zeros_like(d)
        v_ema = torch.zeros_like(d)
        states: Optional[List[torch.Tensor]] = [] if return_all_d else None

        for t in range(T):
            with torch.no_grad():
                sens = compute_nonlinear_forward_sensitivities(
                    d, batch,
                    lambda_fail=lambda_fail, nom_head_weight=nom_head_weight, n1_head_weight=n1_head_weight,
                    d_fail_ratio=d_fail_ratio, smooth_tau=smooth_tau,
                    n1_h_min_offset=n1_h_min_offset, d_min=d_lo, d_max=d_hi,
                )
                tau = sens["tangent_force"]
                tau_rms = torch.sqrt((tau * tau * mask_f).sum(dim=-1, keepdim=True) / n_edges).clamp_min(1e-12)
                g = (tau / tau_rms) * mask_f

                ema_fast = 0.5 * ema_fast + 0.5 * g
                ema_slow = 0.85 * ema_slow + 0.15 * g
                v_ema = 0.85 * v_ema + 0.15 * (g * g)
                m_hat = ema_fast / (1.0 - 0.5 ** (t + 1))
                m_slow_hat = ema_slow / (1.0 - 0.85 ** (t + 1))
                v_hat = v_ema / (1.0 - 0.85 ** (t + 1))
                adam_fast = m_hat / (v_hat.sqrt() + 1e-3)
                adam_slow = m_slow_hat / (v_hat.sqrt() + 1e-3)

                # Decomposed normalized force shares
                r_scale = sens["r_total"].abs().mul(mask_f).sum(dim=-1, keepdim=True) / n_edges
                r_scale = r_scale.clamp_min(1e-12)
                f_nd = torch.asinh(sens["r_nom_diss"] / r_scale) * mask_f
                f_nh = torch.asinh(sens["r_nom_hpen"] / r_scale) * mask_f
                f_fd = torch.asinh(sens["r_n1_diss"] / r_scale) * mask_f
                f_fh = torch.asinh(sens["r_n1_hpen"] / r_scale) * mask_f

                log_d_cur = d.clamp_min(1e-6).log()
                prox_lo = (log_d_cur - math.log(d_lo)) * mask_f
                prox_hi = (math.log(d_hi) - log_d_cur) * mask_f
                log_d_rel = (log_d_cur - log_d0) * mask_f
                lev = sens["leverage"] * mask_f
                t_frac = torch.full_like(d, float(t) / max(T - 1, 1)) * mask_f

                feats = torch.stack([
                    torch.asinh(g),
                    torch.asinh(m_hat),
                    torch.asinh(m_slow_hat),
                    adam_fast.clamp(-5.0, 5.0),
                    adam_slow.clamp(-5.0, 5.0),
                    f_nd,
                    f_nh,
                    f_fd,
                    f_fh,
                    lev,
                    nb_f,
                    prox_lo,
                    prox_hi,
                    log_d_rel,
                    log_L_rel,
                    t_frac,
                ], dim=-1)

            raw_out = self.net(feats)
            # A zero drive and zero history give a zero update. Behavior at active
            # bounds also depends on how the drive and the projection treat them.
            precond = torch.exp(0.95 * torch.tanh(raw_out[..., 0]))  # strictly positive in [0.39, 2.59]
            mom_w = torch.sigmoid(raw_out[..., 1])                    # instant vs fast EMA blend
            slow_w = 0.25 * torch.tanh(raw_out[..., 2])               # bounded slow-momentum damping/boost
            force_dir = mom_w * g + (1.0 - mom_w) * ema_fast + slow_w * (ema_slow - ema_fast)
            skip_lr = self.raw_skip_lr.clamp(-3.0, 0.2).exp()
            decay = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * t / max(T, 1)))
            delta = decay * skip_lr * precond * force_dir * mask_f
            delta = self.max_step * torch.tanh(delta / self.max_step)
            d = project_box_budget(d * delta.exp(), batch.lengths, batch.budget, batch.edge_mask, d_min=d_lo, d_max=d_hi)
            if states is not None:
                states.append(d)
        return d, states


class NonlinearLearnedMirrorDescentL2O(nn.Module):
    """Fair Tier-3 Coordinate-Wise L2O baseline using exact PyTorch autograd through implicit GGA."""

    def __init__(
        self,
        hidden_dim: int = 64,
        num_steps: int = 15,
        max_step: float = 0.85,
        d_min: float = HANOI_D_MIN,
        d_max: float = HANOI_D_MAX,
    ):
        super().__init__()
        self.num_steps = num_steps
        self.max_step = max_step
        self.d_min = d_min
        self.d_max = d_max
        self.betas = (0.5, 0.9, 0.99)
        self.in_dim = 14
        self.opt_mlp = nn.Sequential(
            nn.Linear(self.in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2),
        )
        nn.init.zeros_(self.opt_mlp[-1].bias)
        nn.init.normal_(self.opt_mlp[-1].weight, mean=0.0, std=0.01)
        self.raw_skip_lr = nn.Parameter(torch.tensor(math.log(0.25)))

    def _autograd_log_grad(
        self,
        d: torch.Tensor,
        batch: WaterNetworkBatch,
        *,
        lambda_fail: float,
        nom_head_weight: float,
        n1_head_weight: float,
        d_fail_ratio: float,
        smooth_tau: float,
        n1_h_min_offset: float,
        d_min: float,
        d_max: float,
    ) -> torch.Tensor:
        with torch.enable_grad():
            z = d.detach().clamp_min(1e-6).log().requires_grad_(True)
            d_proj = project_box_budget(z.exp(), batch.lengths, batch.budget, batch.edge_mask, d_min=d_min, d_max=d_max)
            loss = compute_hanoi_objective(
                d_proj, batch,
                lambda_fail=lambda_fail, nom_head_weight=nom_head_weight, n1_head_weight=n1_head_weight,
                d_fail_ratio=d_fail_ratio, smooth_tau=smooth_tau,
                n1_h_min_offset=n1_h_min_offset,
            )["total"].sum()
            (g_z,) = torch.autograd.grad(loss, z, create_graph=False)
        return g_z.detach() * batch.edge_mask.to(d.dtype)

    def forward(
        self,
        batch: WaterNetworkBatch,
        *,
        lambda_fail: float = 0.5,
        nom_head_weight: float = 250.0,
        n1_head_weight: float = 15.0,
        d_fail_ratio: float = 0.05,
        smooth_tau: float = 0.25,
        n1_h_min_offset: float = 10.0,
        num_steps: Optional[int] = None,
        return_all_d: bool = False,
        d_min: Optional[float] = None,
        d_max: Optional[float] = None,
    ) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]]]:
        T = self.num_steps if num_steps is None else num_steps
        d_lo = self.d_min if d_min is None else float(d_min)
        d_hi = self.d_max if d_max is None else float(d_max)
        d0 = run_uniform_water(batch, d_min=d_lo, d_max=d_hi)
        d = d0
        mask_f = batch.edge_mask.to(d.dtype)
        n_edges = mask_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
        log_d0 = d0.clamp_min(1e-6).log()
        log_L = batch.lengths.clamp_min(1e-6).log()
        log_L_rel = (log_L - (log_L * mask_f).sum(dim=-1, keepdim=True) / n_edges) * mask_f

        ms = [torch.zeros_like(d) for _ in self.betas]
        vs = [torch.zeros_like(d) for _ in self.betas]
        states: Optional[List[torch.Tensor]] = [] if return_all_d else None

        for t in range(T):
            g_raw = self._autograd_log_grad(
                d, batch,
                lambda_fail=lambda_fail, nom_head_weight=nom_head_weight, n1_head_weight=n1_head_weight,
                d_fail_ratio=d_fail_ratio, smooth_tau=smooth_tau,
                n1_h_min_offset=n1_h_min_offset, d_min=d_lo, d_max=d_hi,
            )
            g_rms = torch.sqrt((g_raw * g_raw * mask_f).sum(dim=-1, keepdim=True) / n_edges).clamp_min(1e-12)
            g = (g_raw / g_rms) * mask_f

            adam_ratios, log_v_rels, m_normed = [], [], []
            for j, beta in enumerate(self.betas):
                ms[j] = beta * ms[j] + (1.0 - beta) * g
                vs[j] = beta * vs[j] + (1.0 - beta) * (g * g)
                m_hat = ms[j] / (1.0 - beta ** (t + 1))
                v_hat = vs[j] / (1.0 - beta ** (t + 1))
                v_sqrt = v_hat.sqrt()
                v_rms = torch.sqrt((v_hat * mask_f).sum(dim=-1, keepdim=True) / n_edges).clamp_min(1e-12)
                adam_ratios.append((m_hat / (v_sqrt + 1e-3)).clamp(-5.0, 5.0) * mask_f)
                log_v_rels.append(torch.log((v_sqrt / v_rms).clamp_min(1e-3)) * mask_f)
                m_normed.append(torch.asinh(m_hat) * mask_f)

            log_d_rel = (d.clamp_min(1e-6).log() - log_d0) * mask_f
            t_f = torch.full_like(d, float(t) / max(T - 1, 1)) * mask_f
            feats = torch.stack([
                torch.asinh(g),
                *adam_ratios,
                *log_v_rels,
                *m_normed,
                log_d_rel,
                log_L_rel,
                t_f,
                (1.0 - t_f) * mask_f,
            ], dim=-1)

            raw_out = self.opt_mlp(feats)
            direction = raw_out[..., 0]
            gain = torch.exp(raw_out[..., 1].clamp(-3.0, 2.0))
            skip_lr = self.raw_skip_lr.clamp(-4.0, 0.5).exp()
            delta = (-skip_lr * adam_ratios[0] - 0.25 * direction * gain) * mask_f
            delta = self.max_step * torch.tanh(delta / self.max_step)
            d = project_box_budget(d * delta.exp(), batch.lengths, batch.budget, batch.edge_mask, d_min=d_lo, d_max=d_hi)
            if states is not None:
                states.append(d)
        return d, states


@torch.no_grad()
def round_to_commercial_diameters(
    d_cont: torch.Tensor,
    batch: WaterNetworkBatch,
    *,
    catalog_m: Tuple[float, ...] = HANOI_COMMERCIAL_METERS,
    repair_min_head: bool = True,
) -> Dict[str, object]:
    """Snap continuous diameters [1, M] to Hanoi commercial catalog {12,16,20,24,30,40 in}.

    First snaps each pipe to nearest commercial size; if repair_min_head=True and min_head < h_min,
    performs greedy minimal-cost sensitivity-guided upsizing (1 pipe step at a time using exact
    nonlinear tangent head sensitivity d(min_head)/d(cost)) until H_min >= 30.0 m is satisfied!
    """
    assert d_cont.shape[0] == 1, "Commercial rounding audit operates on a single network (B=1)"
    device = d_cont.device
    cat = torch.tensor(catalog_m, dtype=torch.float64, device=device)
    d64 = d_cont.detach().to(torch.float64)
    idx = (d64.unsqueeze(-1) - cat.view(1, 1, -1)).abs().argmin(dim=-1)  # [1, M]
    d_snap = cat[idx]

    # Raw nearest-snap evaluation
    b64 = WaterNetworkBatch(
        edge_index=batch.edge_index, lengths=batch.lengths.to(torch.float64),
        roughness=batch.roughness.to(torch.float64), demands=batch.demands.to(torch.float64),
        res_idx=batch.res_idx, res_head=batch.res_head.to(torch.float64),
        h_min=batch.h_min.to(torch.float64), budget=batch.budget.to(torch.float64),
        node_mask=batch.node_mask, edge_mask=batch.edge_mask, non_bridge_mask=batch.non_bridge_mask,
    )
    sol_snap = solve_hazen_williams(d_snap, b64)
    snap_cost = float(pipe_cost(d_snap, b64.lengths).item())
    snap_min_h = float(sol_snap["min_head"].amin().item())

    # Greedy sensitivity-guided feasibility repair if below h_min
    idx_rep = idx.clone()
    d_rep = d_snap.clone()
    h_target = float(b64.h_min[0].item())
    repairs = 0
    if repair_min_head:
        for _ in range(40):
            sol_cur = solve_hazen_williams(d_rep, b64)
            cur_min_h = float(sol_cur["min_head"].amin().item())
            if cur_min_h >= h_target:
                break
            sens = compute_nonlinear_forward_sensitivities(
                d_rep, b64, lambda_fail=0.0, nom_head_weight=250.0, smooth_tau=0.05,
            )
            # Pick upsizable pipe with best head-penalty reduction per marginal dollar!
            can_up = idx_rep[0] < (len(catalog_m) - 1)
            if not can_up.any():
                break
            next_d = cat[(idx_rep[0] + 1).clamp_max(len(catalog_m) - 1)]
            delta_cost = HANOI_COST_COEFF * ((next_d ** HANOI_COST_GAMMA) - (d_rep[0] ** HANOI_COST_GAMMA)) * b64.lengths[0]
            marginal_gain = (-sens["grad_total_d"][0] * (next_d - d_rep[0])) / delta_cost.clamp_min(1.0)
            marginal_gain = torch.where(can_up, marginal_gain, torch.full_like(marginal_gain, -1e30))
            best_e = int(marginal_gain.argmax().item())
            idx_rep[0, best_e] += 1
            d_rep = cat[idx_rep]
            repairs += 1

    sol_rep = solve_hazen_williams(d_rep, b64)
    return {
        "snap_cost_usd": snap_cost,
        "snap_min_head_m": snap_min_h,
        "snap_diss_kw": float(sol_snap["mean_diss_kw"].item()),
        "repaired_cost_usd": float(pipe_cost(d_rep, b64.lengths).item()),
        "repaired_min_head_m": float(sol_rep["min_head"].amin().item()),
        "repaired_diss_kw": float(sol_rep["mean_diss_kw"].item()),
        "repair_steps": repairs,
        "repaired_diameters_in": [round(float(x / 0.0254), 1) for x in d_rep[0].cpu().tolist()],
    }
