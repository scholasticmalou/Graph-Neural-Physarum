"""Pure-forward Generalized Physarum & Foster-Kirchhoff Transfer-Impedance Theory.

Implements the closed-form mathematical identities of Fault-Tolerant Physarum
Transport in exact float64 without requiring autograd during forward inference:

1. Foster-Kirchhoff Mutual Transfer Impedance Matrix C = B L^+ B^T and exact
   3-term decomposition (Nominal + Rerouting Interference + Backup Corridor Load)
   of the N-1 expected post-outage dissipation gradient and diagonal Hessian.
2. Exact Generalized Fault-Aware Flow tilde_Q_e, KKT ratio, and Lyapunov
   weighted-variance dissipation rate under hard material budget constraints.
3. Zero-parameter, strictly monotone Generalized Physarum Fixed-Point solver.
4. Exact pitchfork bifurcation boundary and Twin-Rung impossibility counterexample.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn

from .datasets import GraphBatch
from .physics import (
    InfeasibleFlowError, failure_downdate, project_budget, solve_failed_cases,
    solve_kirchhoff, uniform_conductance,
)


def _mask_pair(edge_mask: torch.Tensor) -> torch.Tensor:
    return edge_mask.unsqueeze(2) & edge_mask.unsqueeze(1)


def compute_transfer_impedance_quantities(
    D: torch.Tensor,
    lengths: torch.Tensor,
    edge_index: torch.Tensor,
    demands: torch.Tensor,
    budget: float | torch.Tensor,
    gamma: float,
    *,
    node_mask: Optional[torch.Tensor] = None,
    edge_mask: Optional[torch.Tensor] = None,
    lambda_fail: float = 0.5,
    d_fail_ratio: float = 1e-3,
    mode: str = "absolute_floor",
    weighting: str = "uniform",
    eps_reg: float = 0.0,
    return_float64: bool = True,
    compute_second_order: bool = True,
    failed_conductance: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Compute exact pure-forward transfer-impedance, generalized flow, and 2nd-order terms.

    Requires zero autograd; all linear solves and contractions run in float64.
    Explicit failed conductance supplies an independent coordinate and its gradient.
    """
    if mode not in ("absolute_floor", "relative_drop"):
        raise ValueError(f"Unknown N-1 failure mode: {mode}")
    if weighting not in ("uniform", "length"):
        raise ValueError(f"Unknown N-1 weighting: {weighting}")

    B, N, K = demands.shape
    M = D.shape[1]
    device = D.device
    orig_dtype = D.dtype

    if node_mask is None:
        node_mask = torch.ones((B, N), dtype=torch.bool, device=device)
    if edge_mask is None:
        edge_mask = torch.ones((B, M), dtype=torch.bool, device=device)

    D64 = D.double()
    L64 = lengths.double()
    mask_f64 = edge_mask.double()
    safe_L64 = torch.where(edge_mask, L64, 1.0)
    sol = solve_kirchhoff(
        D, lengths, edge_index, demands, node_mask=node_mask, edge_mask=edge_mask,
        eps_reg=eps_reg, compute_resistance=True,
    )
    R64 = sol["grounded_inverse64"]
    dp64 = sol["dp64"]
    dp_rms2 = dp64.square().mean(dim=-1)
    w64 = torch.where(edge_mask, D64, 0.0) / safe_L64
    q_nom_rms2 = w64.square() * dp_rms2
    total_diss = sol["total_dissipation64"]
    u, v = edge_index[:, 0, :], edge_index[:, 1, :]
    u_exp = u.unsqueeze(-1).expand(B, M, K)
    v_exp = v.unsqueeze(-1).expand(B, M, K)

    # Foster-Kirchhoff Mutual Transfer Impedance Matrix C = B L^+ B^T: [B, M, M]
    # Branchless gather formulation: Z = B R = R[u] - R[v], then C = Z[:, :, u] - Z[:, :, v]
    u_n = u.unsqueeze(-1).expand(B, M, N)
    v_n = v.unsqueeze(-1).expand(B, M, N)
    Z_BR = torch.gather(R64, 1, u_n) - torch.gather(R64, 1, v_n)  # [B, M, N]
    u_m = u.unsqueeze(1).expand(B, M, M)
    v_m = v.unsqueeze(1).expand(B, M, M)
    pair_mask = _mask_pair(edge_mask)
    C = torch.where(
        pair_mask,
        torch.gather(Z_BR, 2, u_m) - torch.gather(Z_BR, 2, v_m),
        torch.zeros((B, M, M), dtype=torch.float64, device=device),
    )

    diag_idx = torch.arange(M, device=device)
    r_e = sol["effective_resistance64"]
    ell_e = (w64 * r_e).clamp(0.0, 1.0)

    d_unif64 = uniform_conductance(L64, budget, gamma, edge_mask=edge_mask)
    if weighting == "uniform":
        pi = mask_f64 / mask_f64.sum(dim=-1, keepdim=True).clamp_min(1.0)
    else:
        l_valid = L64 * mask_f64
        pi = l_valid / l_valid.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    # Zero diagonal of C for off-diagonal contractions (j != e)
    C_off = C.clone()
    C_off[:, diag_idx, diag_idx] = 0.0

    direct_count = D64.new_zeros(())
    if lambda_fail == 0.0:
        alpha = torch.zeros_like(D64)
        mean_n1 = total_diss
        total_obj = total_diss
        N_term = dp_rms2 * mask_f64
        I_term = torch.zeros_like(D64)
        B_term = torch.zeros_like(D64)
        dp_n1_rms2 = dp_rms2 * mask_f64
        dp_eff_rms2 = dp_rms2 * mask_f64
        tilde_q_rms2 = q_nom_rms2
        d2_nom_dw2 = 2.0 * r_e * dp_rms2
        hess_diag_D = torch.where(edge_mask, d2_nom_dw2 / (safe_L64 ** 2), torch.zeros_like(D64))
        corridor_stiffness = torch.zeros_like(D64)
    else:
        after, delta_w, denom, bad = failure_downdate(
            D64, L64, edge_mask, d_unif64, r_e, d_fail_ratio, mode,
            after_override=None if failed_conductance is None else failed_conductance.double(),
        )
        self_slope = (
            (D64 <= d_fail_ratio * d_unif64).double()
            if mode == "absolute_floor" else torch.full_like(D64, d_fail_ratio)
        )
        if failed_conductance is not None:
            self_slope = torch.zeros_like(D64)
        pi_all = pi
        pi = pi_all.masked_fill(bad, 0.0)
        analytical_weight = pi.sum(dim=-1, keepdim=True)
        active_downdate = edge_mask & ~bad
        denom = torch.where(active_downdate, denom, 1.0)
        alpha = torch.where(active_downdate, delta_w / denom, 0.0)
        if failed_conductance is not None:
            failed_port_dp2 = dp_rms2 / denom.square()

        # Exact N-1 total objective via rank-1 updates
        delta_J = (alpha * dp_rms2) * mask_f64
        mean_n1 = total_diss + (pi * delta_J).sum(dim=-1)

        # Exact 3-Term Decomposition of -d(D_{N-1})/d(w_e) == E_j[(dp_e^{(-j)})^2]
        N_term = (analytical_weight - pi + pi * self_slope / denom.square()) * dp_rms2

        # Exact O(N^2 K + M K) associative contraction for I_term = 2 * mean_k((C_off @ U) * dp):
        # C @ U = B (R (B^T U)), then subtract diagonal r_e * U_e -> avoids O(M^2 K) matmul!
        U = (pi * alpha).unsqueeze(-1) * dp64  # [B, M, K]
        bt_u = torch.zeros((B, N, K), dtype=torch.float64, device=device)
        bt_u.scatter_add_(1, u_exp, U)
        bt_u.scatter_add_(1, v_exp, -U)
        r_bt_u = torch.bmm(R64, bt_u)  # [B, N, K]
        c_u = torch.gather(r_bt_u, 1, u_exp) - torch.gather(r_bt_u, 1, v_exp)  # [B, M, K]
        c_off_u = c_u - r_e.unsqueeze(-1) * U
        I_term = 2.0 * (c_off_u * dp64).mean(dim=-1) * mask_f64

        psi = pi * (alpha ** 2) * dp_rms2  # [B, M]
        B_term = torch.bmm(C_off ** 2, psi.unsqueeze(-1)).squeeze(-1) * mask_f64

        if compute_second_order:
            # Exact diagonal second derivative d^2 J / d D_e^2 using pure 2D contractions
            d2_nom_dw2 = 2.0 * r_e * dp_rms2
            offdiag_dp_sum = (analytical_weight - pi) * dp_rms2 + I_term + B_term
            part_A = 2.0 * r_e * offdiag_dp_sum

            b1 = dp_rms2 * torch.bmm(C_off ** 2, (pi * alpha).unsqueeze(-1)).squeeze(-1)
            b2 = 2.0 * (torch.bmm(C_off ** 3, (pi * (alpha ** 2)).unsqueeze(-1) * dp64) * dp64).mean(dim=-1)
            b3 = torch.bmm(C_off ** 4, (pi * (alpha ** 3) * dp_rms2).unsqueeze(-1)).squeeze(-1)
            part_B = 2.0 * (b1 + b2 + b3) * mask_f64

            d2_self_dw2 = pi * 2.0 * self_slope.square() * r_e * dp_rms2 / denom.pow(3)
            d2_n1_dw2 = (part_A + part_B + d2_self_dw2) * mask_f64
            hess_diag_D = torch.where(
                edge_mask,
                ((1.0 - lambda_fail) * d2_nom_dw2 + lambda_fail * d2_n1_dw2) / (safe_L64 ** 2),
                torch.zeros_like(D64),
            )

            # Max critical rerouting stiffness proxy across supported edges j != e
            stiff_weight = pi * alpha / denom
            corridor_stiffness = ((C_off ** 2) * stiff_weight.unsqueeze(1)).amax(dim=-1) * mask_f64
        else:
            hess_diag_D = torch.zeros_like(D64)
            corridor_stiffness = torch.zeros_like(D64)

        if bad.any():
            graphs, edges, direct, infeasible = solve_failed_cases(
                D64, after, bad, L64, edge_index, demands, node_mask, edge_mask,
                eps_reg, compute_resistance=compute_second_order,
            )
            if infeasible.any():
                raise InfeasibleFlowError("At least one N-1 failure cannot serve the supplied demands")
            direct_count = bad.sum().to(D64.dtype)
            weight = pi_all[graphs, edges]
            mean_n1 = mean_n1.index_add(
                0, graphs, weight * (direct["total_dissipation64"] - total_diss[graphs]),
            )
            same = diag_idx.unsqueeze(0) == edges.unsqueeze(1)
            before = dp64[graphs]
            failed = direct["dp64"]
            change = failed - before
            scale = weight.unsqueeze(1)
            self_factor = torch.where(same, self_slope[graphs], 1.0)
            failed_rms2 = failed.square().mean(dim=-1)
            if failed_conductance is not None:
                failed_port_dp2 = failed_port_dp2.index_put(
                    (graphs, edges), failed_rms2[torch.arange(edges.numel(), device=device), edges],
                )
            N_term = N_term.index_add(0, graphs, scale * torch.where(
                same, self_factor * failed_rms2, dp_rms2[graphs],
            ))
            I_term = I_term.index_add(
                0, graphs, (2.0 * scale * (before * change).mean(dim=-1)).masked_fill(same, 0.0),
            )
            B_term = B_term.index_add(
                0, graphs, (scale * change.square().mean(dim=-1)).masked_fill(same, 0.0),
            )
            if compute_second_order:
                post_r = direct["effective_resistance64"]
                contribution = 2.0 * lambda_fail * scale * post_r * failed_rms2 * self_factor.square()
                hess_diag_D = hess_diag_D.index_add(0, graphs, contribution / safe_L64[graphs].square())

                # Recover the downdate margin from the failed graph's port resistance.
                R = direct["grounded_inverse64"]
                rows = torch.arange(edges.numel(), device=device)
                src, dst = u[graphs, edges], v[graphs, edges]
                port_r = R[rows, src, src] + R[rows, dst, dst] - R[rows, src, dst] - R[rows, dst, src]
                inverse_margin = 1.0 + delta_w[graphs, edges] * port_r
                stiffness = scale * inverse_margin.unsqueeze(1) * (post_r - r_e[graphs]).clamp_min(0.0)
                stiffness = stiffness.masked_fill(same | direct["disconnected"].unsqueeze(1), 0.0)
                scatter_rows = graphs.unsqueeze(1).expand_as(stiffness)
                corridor_stiffness = corridor_stiffness.scatter_reduce(
                    0, scatter_rows, stiffness, reduce="amax",
                )

        total_obj = (1.0 - lambda_fail) * total_diss + lambda_fail * mean_n1
        dp_n1_rms2 = (N_term + I_term + B_term).clamp_min(0.0) * mask_f64
        dp_eff_rms2 = ((1.0 - lambda_fail) * dp_rms2 + lambda_fail * dp_n1_rms2) * mask_f64
        tilde_q_rms2 = w64.square() * dp_eff_rms2

    # Exact first derivative dJ/dD_e and budget-tangent projected log-gradient
    grad_D = torch.where(edge_mask, -dp_eff_rms2 / safe_L64, torch.zeros_like(D64))
    g_log = D64 * grad_D
    w_b = torch.where(edge_mask, gamma * (D64.clamp_min(1e-30) ** gamma) * safe_L64, torch.zeros_like(D64))
    w_b_norm2 = (w_b * w_b).sum(dim=-1, keepdim=True).clamp_min(1e-30)
    grad_log_proj = g_log - ((g_log * w_b).sum(dim=-1, keepdim=True) / w_b_norm2) * w_b
    grad_log_proj = grad_log_proj * mask_f64

    # Generalized KKT ratio tilde_Q_e^2 / D_e^(gamma + 1) and budget-weighted mean nu_bar
    d_safe = D64.clamp_min(1e-30)
    kkt_ratio = torch.where(edge_mask, tilde_q_rms2 / (d_safe ** (gamma + 1.0)), torch.zeros_like(D64))
    cost_vec = torch.where(edge_mask, (d_safe ** gamma) * safe_L64, torch.zeros_like(D64))
    total_cost = cost_vec.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    nu_bar = (cost_vec * kkt_ratio).sum(dim=-1, keepdim=True) / total_cost

    result: Dict[str, torch.Tensor] = {
        "total_diss": total_diss,
        "mean_n1": mean_n1,
        "total_obj": total_obj,
        "direct_failure_solves": direct_count,
        "dp": dp64,
        "dp_rms2": dp_rms2,
        "q_nom_rms2": q_nom_rms2,
        "C": C,
        "r_e": r_e,
        "ell_e": ell_e,
        "alpha": alpha,
        "N_term": N_term,
        "I_term": I_term,
        "B_term": B_term,
        "dp_n1_rms2": dp_n1_rms2,
        "dp_eff_rms2": dp_eff_rms2,
        "tilde_q_rms2": tilde_q_rms2,
        "grad_D": grad_D,
        "grad_log_proj": grad_log_proj,
        "kkt_ratio": kkt_ratio,
        "nu_bar": nu_bar,
        "hess_diag_D": hess_diag_D,
        "corridor_stiffness": corridor_stiffness,
    }
    if failed_conductance is not None:
        result["grad_failed_D"] = (
            -lambda_fail * pi_all * failed_port_dp2 / safe_L64
            if lambda_fail > 0 else torch.zeros_like(D64)
        )
    if not return_float64:
        result = {k: v.to(orig_dtype) for k, v in result.items()}
    return result


@torch.no_grad()
def run_generalized_physarum_fixed_point(
    batch: GraphBatch,
    gamma: float = 0.5,
    lambda_fail: float = 0.5,
    *,
    num_steps: int = 50,
    damping: float = 0.5,
    d_min: float = 1e-4,
    d_fail_ratio: float = 1e-3,
    mode: str = "absolute_floor",
    weighting: str = "uniform",
    eps_reg: float = 0.0,
    monotone_safeguard: bool = True,
    return_trajectory: bool = False,
):
    """Pure-forward, zero-parameter Generalized Physarum Fixed-Point / Mirror Solver.

    Uses exact closed-form Theorem 3 generalized flow tilde_Q_e with zero autograd:
        D_star <- project((tilde_Q_e^2)^(1 / (gamma + 1)))
        D <- project(D^(1 - alpha) * D_star^alpha)
    with optional per-graph monotone backtracking safeguard.
    """
    L64 = batch.lengths.to(torch.float64)
    B64 = batch.budget.to(torch.float64)
    D = uniform_conductance(L64, B64, gamma, edge_mask=batch.edge_mask)

    obj_hist = []
    diss_hist = []
    n1_hist = []

    info = compute_transfer_impedance_quantities(
        D, L64, batch.edge_index, batch.demands, B64, gamma,
        node_mask=batch.node_mask, edge_mask=batch.edge_mask,
        lambda_fail=lambda_fail, d_fail_ratio=d_fail_ratio,
        mode=mode, weighting=weighting, eps_reg=eps_reg, return_float64=True,
        compute_second_order=False,
    )
    if return_trajectory:
        obj_hist.append(info["total_obj"].cpu().tolist())
        diss_hist.append(info["total_diss"].cpu().tolist())
        n1_hist.append(info["mean_n1"].cpu().tolist())

    for _ in range(num_steps):
        target_raw = info["tilde_q_rms2"].clamp_min(1e-30).pow(1.0 / (gamma + 1.0))
        D_star = project_budget(target_raw, L64, B64, gamma, edge_mask=batch.edge_mask, d_min=d_min)

        cur_alpha = torch.full((D.shape[0], 1), damping, dtype=torch.float64, device=D.device)
        log_D = D.clamp_min(1e-30).log()
        log_star = D_star.clamp_min(1e-30).log()
        D_cand = project_budget(
            ((1.0 - cur_alpha) * log_D + cur_alpha * log_star).exp(),
            L64, B64, gamma, edge_mask=batch.edge_mask, d_min=d_min,
        )

        if monotone_safeguard:
            cand_info = compute_transfer_impedance_quantities(
                D_cand, L64, batch.edge_index, batch.demands, B64, gamma,
                node_mask=batch.node_mask, edge_mask=batch.edge_mask,
                lambda_fail=lambda_fail, d_fail_ratio=d_fail_ratio,
                mode=mode, weighting=weighting, eps_reg=eps_reg, return_float64=True,
                compute_second_order=False,
            )
            accepted = cand_info["total_obj"] <= info["total_obj"] + 1e-12
            if accepted.all():
                D = D_cand
                info = cand_info
            else:
                best_D = torch.where(accepted.unsqueeze(-1), D_cand, D)
                best_obj = torch.where(accepted, cand_info["total_obj"], info["total_obj"])
                for _bt in range(6):
                    if accepted.all():
                        break
                    cur_alpha = torch.where(accepted.unsqueeze(-1), cur_alpha, 0.5 * cur_alpha)
                    D_try = project_budget(
                        ((1.0 - cur_alpha) * log_D + cur_alpha * log_star).exp(),
                        L64, B64, gamma, edge_mask=batch.edge_mask, d_min=d_min,
                    )
                    try_info = compute_transfer_impedance_quantities(
                        D_try, L64, batch.edge_index, batch.demands, B64, gamma,
                        node_mask=batch.node_mask, edge_mask=batch.edge_mask,
                        lambda_fail=lambda_fail, d_fail_ratio=d_fail_ratio,
                        mode=mode, weighting=weighting, eps_reg=eps_reg, return_float64=True,
                        compute_second_order=False,
                    )
                    improve = (~accepted) & (try_info["total_obj"] <= best_obj + 1e-12)
                    best_D = torch.where(improve.unsqueeze(-1), D_try, best_D)
                    best_obj = torch.where(improve, try_info["total_obj"], best_obj)
                    accepted = accepted | improve
                D = best_D
                info = compute_transfer_impedance_quantities(
                    D, L64, batch.edge_index, batch.demands, B64, gamma,
                    node_mask=batch.node_mask, edge_mask=batch.edge_mask,
                    lambda_fail=lambda_fail, d_fail_ratio=d_fail_ratio,
                    mode=mode, weighting=weighting, eps_reg=eps_reg, return_float64=True,
                    compute_second_order=False,
                )
        else:
            D = D_cand
            info = compute_transfer_impedance_quantities(
                D, L64, batch.edge_index, batch.demands, B64, gamma,
                node_mask=batch.node_mask, edge_mask=batch.edge_mask,
                lambda_fail=lambda_fail, d_fail_ratio=d_fail_ratio,
                mode=mode, weighting=weighting, eps_reg=eps_reg, return_float64=True,
                compute_second_order=False,
            )
        if return_trajectory:
            obj_hist.append(info["total_obj"].cpu().tolist())
            diss_hist.append(info["total_diss"].cpu().tolist())
            n1_hist.append(info["mean_n1"].cpu().tolist())

    D_out = D.to(batch.lengths.dtype)
    if return_trajectory:
        return D_out, {
            "total_obj": obj_hist,
            "total_diss": diss_hist,
            "mean_n1": n1_hist,
            "final_info": info,
        }
    return D_out


def build_twin_rung_counterexample(
    dtype: torch.dtype = torch.float64,
    device: str | torch.device = "cpu",
) -> Tuple[GraphBatch, Dict[str, int]]:
    """Construct the connected 7-node, 10-edge Twin-Rung impossibility counterexample.

    Subgraph W_1 = {0,1,2,3} carries demand (+1,+1 at {1,2}, -2 at 0), making
    symmetric rung e_A = (1,2) have identically zero nominal flow and identical
    local/self-leverage features to idle twin rung e_B = (4,5) in W_2 = {3,4,5,6}.
    Yet e_A is a vital N-1 backup corridor while e_B is purely redundant.
    """
    edge_index = torch.tensor(
        [[[0, 0, 1, 2, 1, 3, 3, 4, 5, 4],
          [1, 2, 3, 3, 2, 4, 5, 6, 6, 5]]],
        dtype=torch.long, device=device,
    )
    lengths = torch.tensor(
        [[1.0, 1.0, 4.0, 4.0, 0.5, 1.0, 1.0, 4.0, 4.0, 0.5]],
        dtype=dtype, device=device,
    )
    coords = torch.tensor(
        [[[0.0, 0.0], [1.0, 1.0], [1.0, -1.0], [3.0, 0.0],
          [4.0, 1.0], [4.0, -1.0], [6.0, 0.0]]],
        dtype=dtype, device=device,
    )
    demands = torch.zeros((1, 7, 1), dtype=dtype, device=device)
    demands[0, 1, 0] = 1.0
    demands[0, 2, 0] = 1.0
    demands[0, 0, 0] = -2.0

    batch = GraphBatch(
        edge_index=edge_index,
        lengths=lengths,
        coords=coords,
        demands=demands,
        node_mask=torch.ones((1, 7), dtype=torch.bool, device=device),
        edge_mask=torch.ones((1, 10), dtype=torch.bool, device=device),
        budget=lengths.sum(dim=-1),
    )
    return batch, {"e_A": 4, "e_B": 9}


def parallel_circuit_second_variation(
    k: int,
    gamma: float,
    lambda_fail: float,
    d0: float = 1.0,
    rho: float = 0.0,
) -> float:
    """Exact second variation d^2 J / d eps^2 at uniform x_i = 1/k on k unit parallel edges.

    Evaluates along any unit-norm zero-sum budget-share direction (sum delta_x = 0,
    ||delta_x||_2 = 1) for unit-length k-edge parallel circuit with unit demand under
    relative-drop factor rho in [0, 1).
    """
    if k < 2:
        raise ValueError("k must be >= 2 for parallel bifurcation")
    if not (0.0 <= rho < 1.0):
        raise ValueError("rho must lie in [0, 1)")

    g2d = (gamma ** 2) * d0
    d2_nom = -(1.0 - gamma) / g2d

    # Exact formula for k parallel edges of unit length at uniform D = d0, where
    # total conductance is W = k*d0 and post-failure conductance for each failure is
    # W^{(-j)} = (k - 1 + rho)*d0.
    # For perturbation x_j = 1/k + eps * delta_j with sum delta_j = 0, sum delta_j^2 = 1:
    # D_j(eps) = d0 * (1 + k * eps * delta_j)^{1/gamma}
    # = d0 * [1 + (k/gamma) delta_j eps + (k^2 (1-gamma)/(2 gamma^2)) delta_j^2 eps^2 + ...]
    # Since sum delta_j = 0 and sum delta_j^2 = 1:
    # Let S = sum D_j = k d0 + eps^2 * d0 * k^2 (1-gamma)/(2 gamma^2).
    # For failure on edge m: W^{(-m)} = S - (1 - rho) D_m
    # = (k - 1 + rho) d0 - (1 - rho) d0 (k/gamma) delta_m eps
    #   + d0 * (k^2 (1-gamma)/(2 gamma^2)) * (1 - (1 - rho) delta_m^2) eps^2 + ...
    # Expanding 1 / W^{(-m)} to O(eps^2) and averaging over m = 1..k (noting
    # sum_m delta_m^2 = 1) gives exact closed form valid for ALL rho in [0, 1):
    a = k - 1.0 + rho
    lin_coeff = (1.0 - rho) * k / gamma
    quad_coeff = (k ** 2) * (1.0 - gamma) / (2.0 * (gamma ** 2))
    # For each edge m, coeff of eps^2 in 1 / W^{(-m)} is:
    # (1 / d0) * [ (lin_coeff^2 / a^3) delta_m^2 - (quad_coeff / a^2) * (1 - (1 - rho) delta_m^2) ]
    # Multiply by 2 (d2/deps2 = 2 * coeff_eps2) and average over m=1..k (mean(delta_m^2) = 1/k):
    # (2 / d0) * [ (lin_coeff^2 / (k * a^3)) - (quad_coeff / a^2) * (1 - (1 - rho)/k) ]
    # Notice 1 - (1 - rho)/k = a / k ! So quad term simplifies cleanly to -quad_coeff / (k * a) !
    d2_n1 = (2.0 / d0) * (
        ((lin_coeff ** 2) / (k * (a ** 3)))
        - (quad_coeff / (k * a))
    )
    # Wait: simplify algebra to see it matches plan for rho=0:
    # For rho=0, a = k-1:
    # 2/d0 * [ k / (gamma^2 (k-1)^3) - k(1-gamma) / (2 gamma^2 (k-1)) ]
    # = (1/(gamma^2 d0)) * k * [ 2/(k-1)^3 - (1-gamma)/(k-1) ] ! Exact!
    return (1.0 - lambda_fail) * d2_nom + lambda_fail * d2_n1


def parallel_circuit_bifurcation_threshold(
    gamma: float,
    rho: float = 0.0,
    k: int = 2,
) -> float:
    """Exact critical lambda_fail where uniform k-parallel circuit loses stability.

    For k = 2, reproduces ((1+rho)^3*(1-gamma)) / ((1-rho)*(4*(1-rho) - (1+rho)^2*(1-gamma))).
    Note: for gamma >= 1, uniform solution is always globally convex (returns 0.0).
    """
    if gamma >= 1.0:
        return 0.0
    # At lambda = 0, d2J(0) = -(1-gamma)/g2d; at lambda = 1, d2J(1) = d2_n1.
    # Since d2J(lambda) = (1 - lambda)*d2_nom + lambda*d2_n1 = 0 => lambda_c = -d2_nom / (d2_n1 - d2_nom).
    d2_0 = parallel_circuit_second_variation(k, gamma, 0.0, d0=1.0, rho=rho)
    d2_1 = parallel_circuit_second_variation(k, gamma, 1.0, d0=1.0, rho=rho)
    denom = d2_1 - d2_0
    if denom <= 0.0:
        return float("inf")
    return float(-d2_0 / denom)


class NeuralPhysarumTransferImpedance(nn.Module):
    """Pure-Forward Transfer-Impedance Neural Physarum (Zero Inference Autograd).

    Derived directly from Theorems 2-4:
    - Uses ONLY pure-forward closed-form transfer-impedance observables
      (generalized flow tilde_Q, backup corridor energy B_e, rerouting
      interference I_e, exact KKT ratio, exact diagonal curvature hess_diag_D,
      corridor stiffness, and multi-timescale EMA of the forward tangent force).
    - Zero reverse-mode autodiff at inference (runs natively under torch.no_grad()).
    - ~5.8k parameters, orientation-invariant (u <-> v exact), scale-invariant,
      exact hard budget manifold preservation at every step.
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        num_steps: int = 15,
        max_step: float = 1.5,
        d_min: float = 1e-4,
        eps_reg: float = 0.0,
        use_second_order: bool = True,
    ):
        super().__init__()
        self.num_steps = num_steps
        self.max_step = max_step
        self.d_min = d_min
        self.eps_reg = eps_reg
        self.use_second_order = use_second_order
        self.betas = (0.5, 0.9, 0.99)

        # Full (use_second_order=True, 18 features, backward-compatible with Phase 2.3 ckpts):
        #   [asinh(g/g_rms), asinh(s_newton/s_rms), delta_fp/3, log(h/h_rms),
        #    backup_share, interf_ratio, ell_e, log(1-ell_e), log(stiff/stiff_rms),
        #    3*adam_ratios, 3*asinh(m_hat/g_rms), log(D/D0), log(L/L_mean), t/(T-1)]
        # 1st-Order Ablation (use_second_order=False, 15 features, skips C^3/C^4):
        #   drops [asinh(s_newton/s_rms), log(h/h_rms), log(stiff/stiff_rms)].
        self.in_dim = 18 if use_second_order else 15
        self.rule_mlp = nn.Sequential(
            nn.Linear(self.in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2),  # (direction, log_magnitude)
        )
        nn.init.zeros_(self.rule_mlp[-1].bias)
        nn.init.normal_(self.rule_mlp[-1].weight, mean=0.0, std=0.01)

        # Learnable physics-guided mirror skip coefficients:
        # starts smoothly as damped Generalized Physarum + normalized forward mirror descent
        self.raw_skip_fp = nn.Parameter(torch.tensor(math.log(0.25)))
        self.raw_skip_mom = nn.Parameter(torch.tensor(math.log(0.15)))

    def forward(
        self,
        batch: GraphBatch,
        gamma: float = 0.5,
        lambda_fail: float = 0.5,
        d_fail_ratio: float = 1e-3,
        num_steps: Optional[int] = None,
        return_all_D: bool = False,
        mode: str = "absolute_floor",
        weighting: str = "uniform",
    ) -> Tuple[torch.Tensor, Optional[list[torch.Tensor]]]:
        T = self.num_steps if num_steps is None else num_steps
        outer_grad = torch.is_grad_enabled()
        dtype = batch.lengths.dtype

        D0 = uniform_conductance(batch.lengths, batch.budget, gamma, edge_mask=batch.edge_mask)
        D = D0
        log_D0 = D0.clamp_min(1e-12).log()

        mask_f = batch.edge_mask.to(dtype)
        count = mask_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
        l_mean = (batch.lengths * mask_f).sum(dim=-1, keepdim=True) / count
        log_l_rel = (batch.lengths / l_mean.clamp_min(1e-12)).clamp_min(1e-5).log()

        m_states = [torch.zeros_like(D) for _ in self.betas]
        v_states = [torch.zeros_like(D) for _ in self.betas]
        states = [] if return_all_D else None

        skip_fp = self.raw_skip_fp.exp().clamp(1e-3, 1.0)
        skip_mom = self.raw_skip_mom.exp().clamp(1e-3, 1.0)

        for step_idx in range(T):
            # 100% pure-forward physical observables (ZERO autograd!)
            with torch.no_grad():
                info = compute_transfer_impedance_quantities(
                    D.detach(),
                    batch.lengths,
                    batch.edge_index,
                    batch.demands,
                    batch.budget,
                    gamma,
                    node_mask=batch.node_mask,
                    edge_mask=batch.edge_mask,
                    lambda_fail=lambda_fail,
                    d_fail_ratio=d_fail_ratio,
                    mode=mode,
                    weighting=weighting,
                    eps_reg=self.eps_reg,
                    return_float64=True,
                    compute_second_order=self.use_second_order,
                )
                g64 = info["grad_log_proj"]
                D64 = D.detach().to(torch.float64)
                mask64 = batch.edge_mask.to(torch.float64)
                cnt64 = mask64.sum(dim=-1, keepdim=True).clamp_min(1.0)

                # Exact Theorem 3a Generalized Physarum Fixed-Point log-displacement
                kkt_rel = (info["kkt_ratio"] / info["nu_bar"].clamp_min(1e-30)).clamp(1e-8, 1e8)
                delta_fp = (kkt_rel.log() / (gamma + 1.0)).clamp(-6.0, 6.0)
                delta_fp = torch.where(batch.edge_mask, delta_fp, torch.zeros_like(delta_fp))

                if self.use_second_order:
                    # Exact log-space diagonal curvature h_e ~= D_e^2 * d^2 J / d D_e^2 (Theorem 4)
                    h64 = (D64 * D64) * info["hess_diag_D"].clamp_min(0.0)
                    h_rms = ((h64.square() * mask64).sum(dim=-1, keepdim=True) / cnt64 + 1e-24).sqrt()
                    s_newton64 = -g64 / (h64 + 0.05 * h_rms + 1e-12)
                    s_rms = ((s_newton64.square() * mask64).sum(dim=-1, keepdim=True) / cnt64 + 1e-24).sqrt()
                    s_newton_norm = (s_newton64 / s_rms).clamp(-50.0, 50.0)
                    log_h_rel = ((h64 + 1e-12 * h_rms) / (h_rms + 1e-12)).clamp(1e-5, 1e5).log()

                    stiff = info["corridor_stiffness"].clamp_min(0.0)
                    stiff_rms = ((stiff.square() * mask64).sum(dim=-1, keepdim=True) / cnt64 + 1e-24).sqrt()
                    log_stiff_rel = ((stiff + 1e-12 * stiff_rms) / (stiff_rms + 1e-12)).clamp(1e-5, 1e5).log()

                    s_newton_t = s_newton_norm.to(dtype)
                    log_h_t = log_h_rel.to(dtype)
                    log_stiff_t = log_stiff_rel.to(dtype)

                dp_eff = info["dp_eff_rms2"].clamp_min(1e-24)
                backup_share = (lambda_fail * info["B_term"] / dp_eff).clamp(0.0, 2.0)
                interf_ratio = (lambda_fail * info["I_term"] / dp_eff).clamp(-2.0, 2.0)

                ell_e = info["ell_e"].clamp(0.0, 1.0)
                log_one_minus_ell = (1.0 - ell_e).clamp_min(1e-4).log()

                # Cast forward observables to model dtype
                g = g64.to(dtype)
                delta_fp_t = delta_fp.to(dtype)
                backup_t = backup_share.to(dtype)
                interf_t = interf_ratio.to(dtype)
                ell_t = ell_e.to(dtype)
                log_red_t = log_one_minus_ell.to(dtype)

                g_rms = ((g.square() * mask_f).sum(dim=-1, keepdim=True) / count + 1e-12).sqrt()
                g_norm = (g / g_rms).clamp(-50.0, 50.0)

                adam_ratios = []
                m_norms = []
                for j, beta in enumerate(self.betas):
                    m_states[j] = beta * m_states[j] + (1.0 - beta) * g
                    v_states[j] = beta * v_states[j] + (1.0 - beta) * g.square()
                    bc = 1.0 - (beta ** (step_idx + 1))
                    m_hat = m_states[j] / bc
                    v_hat = (v_states[j] / bc).clamp_min(1e-16)
                    adam_ratios.append((m_hat / (v_hat.sqrt() + 1e-6 * g_rms)).clamp(-5.0, 5.0))
                    m_norms.append(torch.asinh((m_hat / g_rms).clamp(-50.0, 50.0)))

            frac = float(step_idx) / max(T - 1, 1)
            t_feat = torch.full_like(D, frac)
            log_d_rel = (D.detach().clamp_min(1e-12).log() - log_D0).clamp(-12.0, 12.0)

            if self.use_second_order:
                feat_list = [
                    torch.asinh(g_norm),
                    torch.asinh(s_newton_t),
                    delta_fp_t / 3.0,
                    log_h_t,
                    backup_t,
                    interf_t,
                    ell_t,
                    log_red_t,
                    log_stiff_t,
                    *adam_ratios,
                    *m_norms,
                    log_d_rel,
                    log_l_rel,
                    t_feat,
                ]
            else:
                feat_list = [
                    torch.asinh(g_norm),
                    delta_fp_t / 3.0,
                    backup_t,
                    interf_t,
                    ell_t,
                    log_red_t,
                    *adam_ratios,
                    *m_norms,
                    log_d_rel,
                    log_l_rel,
                    t_feat,
                ]
            phi = torch.stack(feat_list, dim=-1)
            phi = torch.where(batch.edge_mask.unsqueeze(-1), phi, torch.zeros_like(phi))

            out = self.rule_mlp(phi)
            d_dir = torch.tanh(out[..., 0])
            d_mag = (0.5 * torch.tanh(out[..., 1])).exp()
            delta = (
                skip_fp * delta_fp_t
                - skip_mom * adam_ratios[0]
                + self.max_step * d_dir * d_mag
            ).clamp(-2.5, 2.5)
            delta = torch.where(batch.edge_mask, delta, torch.zeros_like(delta))

            D = project_budget(
                D * delta.exp(),
                batch.lengths,
                batch.budget,
                gamma,
                edge_mask=batch.edge_mask,
                d_min=self.d_min,
            )
            if return_all_D and states is not None:
                states.append(D)

        return (D if outer_grad else D.detach()), states
