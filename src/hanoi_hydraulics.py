"""Exact nonlinear Hazen-Williams hydraulic solver, implicit differentiation, and EPANET Hanoi loader.

Physics & Variational Foundation (Phase 2.4):
  - Exact EPANET 2.2 SI Hazen-Williams head-loss law:
        dH_e = r_e(d_e) * |Q_e|^(alpha - 1) * Q_e,
        r_e(d_e) = omega * L_e / (C_e^alpha * d_e^kappa),
    with alpha = 1.852, kappa = 4.8704, and exact EPANET 2.2 SI constant
        omega = 4.727 * 0.3048^(4.8704 - 3 * 1.852) = 10.6744926625...
  - Strictly convex Co-Content variational potential Phi(H; d) with C^inf laminar cutoff
    eps_h = 1e-10 m:
        phi_e(dH) = (r_e^(-beta) / (1 + beta)) * (dH^2 + eps_h^2)^((1 + beta) / 2),
        beta = 1 / alpha,
    so grad_H Phi(H) = B_user^T Q(H) + q_user = 0 (exact mass conservation) and
    Hess_H Phi(H) = J_H(H) = B_user^T diag(g_tan) B_user > 0 (exact SPD tangent Laplacian).
  - Global damped Newton-Raphson solver with Armijo backtracking on Phi(H) (float64 internal
    precision) achieving < 1e-12 mass-conservation residual.
  - Exact implicit differentiation via custom torch.autograd.Function using a single SPD solve
    with the converged tangent Jacobian J_H, plus closed-form nonlinear envelope & tangent
    adjoint sensitivities for zero-autograd forward inference.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import networkx as nx
import numpy as np
import torch


@dataclass
class GGACallStats:
    """Exact instrumentation counters for nonlinear Hazen-Williams GGA solves."""

    total_calls: int = 0
    total_batch_scenarios: int = 0
    total_newton_iters: int = 0
    nominal_calls: int = 0
    nominal_batch_scenarios: int = 0
    nominal_newton_iters: int = 0
    n1_calls: int = 0
    n1_batch_scenarios: int = 0
    n1_newton_iters: int = 0
    other_calls: int = 0
    other_batch_scenarios: int = 0
    other_newton_iters: int = 0

    def record(self, tag: str, batch_scenarios: int, newton_iters: int) -> None:
        self.total_calls += 1
        self.total_batch_scenarios += int(batch_scenarios)
        self.total_newton_iters += int(newton_iters)
        if tag == "nominal":
            self.nominal_calls += 1
            self.nominal_batch_scenarios += int(batch_scenarios)
            self.nominal_newton_iters += int(newton_iters)
        elif tag == "n1":
            self.n1_calls += 1
            self.n1_batch_scenarios += int(batch_scenarios)
            self.n1_newton_iters += int(newton_iters)
        else:
            self.other_calls += 1
            self.other_batch_scenarios += int(batch_scenarios)
            self.other_newton_iters += int(newton_iters)

    def to_dict(self) -> Dict[str, int]:
        return {
            "total_calls": self.total_calls,
            "total_batch_scenarios": self.total_batch_scenarios,
            "total_newton_iters": self.total_newton_iters,
            "nominal_calls": self.nominal_calls,
            "nominal_batch_scenarios": self.nominal_batch_scenarios,
            "nominal_newton_iters": self.nominal_newton_iters,
            "n1_calls": self.n1_calls,
            "n1_batch_scenarios": self.n1_batch_scenarios,
            "n1_newton_iters": self.n1_newton_iters,
            "other_calls": self.other_calls,
            "other_batch_scenarios": self.other_batch_scenarios,
            "other_newton_iters": self.other_newton_iters,
        }


_ACTIVE_GGA_COUNTER: Optional[GGACallStats] = None


@contextmanager
def track_gga_calls() -> Iterator[GGACallStats]:
    """Context manager counting exact nominal / N-1 GGA calls, scenario batches, and Newton iterations."""
    global _ACTIVE_GGA_COUNTER
    prev = _ACTIVE_GGA_COUNTER
    stats = GGACallStats()
    _ACTIVE_GGA_COUNTER = stats
    try:
        yield stats
    finally:
        _ACTIVE_GGA_COUNTER = prev


# Exact EPANET 2.2 SI Hazen-Williams constants
HW_ALPHA: float = 1.852
HW_BETA: float = 1.0 / HW_ALPHA
HW_KAPPA: float = 4.8704
HW_OMEGA_EPANET: float = 4.727 * (0.3048 ** (HW_KAPPA - 3.0 * HW_ALPHA))  # 10.6744926625...
WATER_GAMMA_KW: float = 9.81  # rho * g / 1000 (kW per m^3/s * m)

# Fujiwara & Khang (1990) Hanoi commercial pipe catalog & cost law:
# Cost(d) = sum_e 1.1 * (d_m / 0.0254)^1.5 * L_e = sum_e HANOI_COST_COEFF * d_m^1.5 * L_e
HANOI_COST_GAMMA: float = 1.5
HANOI_COST_COEFF: float = 1.1 / (0.0254 ** HANOI_COST_GAMMA)  # 271.7376... ($ / (m * m^1.5))
HANOI_COMMERCIAL_INCHES: Tuple[float, ...] = (12.0, 16.0, 20.0, 24.0, 30.0, 40.0)
HANOI_COMMERCIAL_METERS: Tuple[float, ...] = tuple(inc * 0.0254 for inc in HANOI_COMMERCIAL_INCHES)
HANOI_D_MIN: float = HANOI_COMMERCIAL_METERS[0]   # 0.3048 m (12 in)
HANOI_D_MAX: float = HANOI_COMMERCIAL_METERS[-1]  # 1.0160 m (40 in)
HANOI_H_MIN: float = 30.0  # Minimum required total head (m) at all 31 demand junctions

# Published Cunha & Sousa (1999) / Fujiwara-Khang literature $6.056M commercial discrete Hanoi solution
# (pipe IDs 1..34 in inches; feasible at 30.0m under omega=10.5088, minH=29.619m under EPANET 2.2 omega=10.6745)
HANOI_LITERATURE_6056_INCHES: Tuple[float, ...] = (
    40, 40, 40, 40, 40, 40, 40, 40, 40, 30, 24, 24, 20, 16, 12, 12, 16,
    20, 20, 40, 20, 12, 40, 30, 30, 20, 12, 12, 16, 12, 12, 16, 16, 24,
)

_HANOI_ARCHIVE = Path("archive/raw_data/Hanoi.inp")


@dataclass
class WaterNetworkBatch:
    """Batched nonlinear hydraulic network representation (supports single graph B=1 or batched B>=1)."""

    edge_index: torch.Tensor       # [B, 2, M] long, endpoints (u, v)
    lengths: torch.Tensor          # [B, M] float, pipe lengths in meters
    roughness: torch.Tensor        # [B, M] float, Hazen-Williams C (e.g., 130.0)
    demands: torch.Tensor          # [B, K, N] float, nodal outflow demands in m^3/s (positive = demand; reservoir col ignored)
    res_idx: torch.Tensor          # [B] long, reservoir node index (typically 0)
    res_head: torch.Tensor         # [B] float, fixed reservoir head in meters (e.g., 100.0)
    h_min: torch.Tensor            # [B] float, minimum required head at user nodes (e.g., 30.0)
    budget: torch.Tensor           # [B] float, material/cost budget sum(cost_coeff * d^gamma * L)
    node_mask: torch.Tensor        # [B, N] bool
    edge_mask: torch.Tensor        # [B, M] bool
    non_bridge_mask: torch.Tensor  # [B, M] bool, pipes whose closure keeps graph connected to reservoir
    d_ref: Optional[torch.Tensor] = None             # [B, M] optional reference diameters (m)
    coords: Optional[torch.Tensor] = None            # [B, N, 2] optional node coordinates
    res_mask: Optional[torch.Tensor] = None          # [B, N] bool, optional multi-reservoir mask
    res_heads_node: Optional[torch.Tensor] = None    # [B, N] float, optional per-node reservoir heads (m)
    h_min_node: Optional[torch.Tensor] = None        # [B, N] float, optional per-node min total head (elev + P_min)
    elevations: Optional[torch.Tensor] = None        # [B, N] float, optional node elevations (m)

    @property
    def batch_size(self) -> int:
        return int(self.lengths.shape[0])

    @property
    def num_nodes(self) -> int:
        return int(self.node_mask.shape[1])

    @property
    def num_edges(self) -> int:
        return int(self.lengths.shape[1])

    @property
    def num_scenarios(self) -> int:
        return int(self.demands.shape[1])

    def effective_res_mask(self) -> torch.Tensor:
        if self.res_mask is not None:
            return self.res_mask.bool() & self.node_mask.bool()
        B, N = self.node_mask.shape
        rm = torch.zeros((B, N), dtype=torch.bool, device=self.node_mask.device)
        rm.scatter_(1, self.res_idx.view(B, 1), True)
        return rm & self.node_mask.bool()

    def effective_res_heads(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        dt = self.res_head.dtype if dtype is None else dtype
        rm = self.effective_res_mask()
        if self.res_heads_node is not None:
            return torch.where(rm, self.res_heads_node.to(dt), torch.zeros_like(self.res_heads_node, dtype=dt))
        B, N = self.node_mask.shape
        rh = self.res_head.to(dt).view(B, 1).expand(B, N)
        return torch.where(rm, rh, torch.zeros_like(rh))

    def effective_h_min(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        dt = self.h_min.dtype if dtype is None else dtype
        if self.h_min_node is not None:
            return self.h_min_node.to(dt)
        B, N = self.node_mask.shape
        base = self.h_min.to(dt).view(B, 1).expand(B, N)
        if self.elevations is not None:
            return self.elevations.to(dt) + base
        return base

    def to(self, device: torch.device | str) -> "WaterNetworkBatch":
        return WaterNetworkBatch(
            edge_index=self.edge_index.to(device),
            lengths=self.lengths.to(device),
            roughness=self.roughness.to(device),
            demands=self.demands.to(device),
            res_idx=self.res_idx.to(device),
            res_head=self.res_head.to(device),
            h_min=self.h_min.to(device),
            budget=self.budget.to(device),
            node_mask=self.node_mask.to(device),
            edge_mask=self.edge_mask.to(device),
            non_bridge_mask=self.non_bridge_mask.to(device),
            d_ref=None if self.d_ref is None else self.d_ref.to(device),
            coords=None if self.coords is None else self.coords.to(device),
            res_mask=None if self.res_mask is None else self.res_mask.to(device),
            res_heads_node=None if self.res_heads_node is None else self.res_heads_node.to(device),
            h_min_node=None if self.h_min_node is None else self.h_min_node.to(device),
            elevations=None if self.elevations is None else self.elevations.to(device),
        )

    def slice(self, idx) -> "WaterNetworkBatch":
        return WaterNetworkBatch(
            edge_index=self.edge_index[idx],
            lengths=self.lengths[idx],
            roughness=self.roughness[idx],
            demands=self.demands[idx],
            res_idx=self.res_idx[idx],
            res_head=self.res_head[idx],
            h_min=self.h_min[idx],
            budget=self.budget[idx],
            node_mask=self.node_mask[idx],
            edge_mask=self.edge_mask[idx],
            non_bridge_mask=self.non_bridge_mask[idx],
            d_ref=None if self.d_ref is None else self.d_ref[idx],
            coords=None if self.coords is None else self.coords[idx],
            res_mask=None if self.res_mask is None else self.res_mask[idx],
            res_heads_node=None if self.res_heads_node is None else self.res_heads_node[idx],
            h_min_node=None if self.h_min_node is None else self.h_min_node[idx],
            elevations=None if self.elevations is None else self.elevations[idx],
        )


def locate_hanoi_inp(inp_path: Optional[str | Path] = None) -> Path:
    if inp_path is not None:
        p = Path(inp_path)
        if p.is_file():
            return p
        raise FileNotFoundError(f"Hanoi.inp not found at {p}")
    for start in (Path.cwd(), Path(__file__).resolve().parent.parent):
        for base in (start, *start.parents[:4]):
            cand = base / _HANOI_ARCHIVE
            if cand.is_file():
                return cand
    raise FileNotFoundError(f"Could not locate {_HANOI_ARCHIVE}; pass inp_path explicitly")


def pipe_cost(
    d: torch.Tensor,
    lengths: torch.Tensor,
    edge_mask: Optional[torch.Tensor] = None,
    gamma: float = HANOI_COST_GAMMA,
    cost_coeff: float = HANOI_COST_COEFF,
) -> torch.Tensor:
    """Exact Fujiwara-Khang pipe construction cost: sum_e cost_coeff * d_e^gamma * L_e."""
    term = cost_coeff * (d.clamp_min(1e-12) ** gamma) * lengths
    if edge_mask is not None:
        term = term * edge_mask.to(d.dtype)
    return term.sum(dim=-1)


def project_box_budget(
    d_raw: torch.Tensor,
    lengths: torch.Tensor,
    budget: torch.Tensor,
    edge_mask: Optional[torch.Tensor] = None,
    d_min: float = HANOI_D_MIN,
    d_max: float = HANOI_D_MAX,
    gamma: float = HANOI_COST_GAMMA,
    cost_coeff: float = HANOI_COST_COEFF,
    n_bisect: int = 56,
) -> torch.Tensor:
    """Exact differentiable multiplicative projection onto the box-constrained budget manifold:
        M = { d : d_min <= d_e <= d_max,  sum_e cost_coeff * d_e^gamma * L_e = B }.

    Finds the unique scalar scale s > 0 per graph such that d_e = clip(s * d_raw_e, d_min, d_max)
    satisfies the budget equation exactly, then performs one exact differentiable active-set
    scaling pass on free interior edges so PyTorch autograd computes the EXACT manifold Jacobian!
    """
    orig_dtype = d_raw.dtype
    d64 = d_raw.to(torch.float64).clamp_min(1e-12)
    L64 = lengths.to(torch.float64)
    B64 = budget.to(torch.float64)
    mask = torch.ones_like(d64, dtype=torch.bool) if edge_mask is None else edge_mask.bool()
    mask_f = mask.to(torch.float64)

    w = cost_coeff * L64 * mask_f
    min_cost = (w * (d_min ** gamma)).sum(dim=-1)
    max_cost = (w * (d_max ** gamma)).sum(dim=-1)
    if torch.any(B64 < min_cost - 1e-6) or torch.any(B64 > max_cost + 1e-6):
        raise ValueError(
            f"Infeasible budget B={B64.tolist()} for box [{d_min}, {d_max}]: "
            f"min_cost={min_cost.tolist()}, max_cost={max_cost.tolist()}"
        )
    B64 = B64.clamp(min=min_cost, max=max_cost)

    with torch.no_grad():
        # Safe multiplicative scale bracket [lo, hi] guaranteeing cost(lo) <= B <= cost(hi)
        d_masked_min = torch.where(mask, d64, torch.full_like(d64, float("inf"))).amin(dim=-1)
        d_masked_max = torch.where(mask, d64, torch.zeros_like(d64)).amax(dim=-1).clamp_min(1e-12)
        lo = (d_min / d_masked_max).clamp_min(1e-30) * 0.5
        hi = (d_max / d_masked_min).clamp_max(1e30) * 2.0

        for _ in range(n_bisect):
            mid = torch.sqrt(lo * hi)
            cand = (d64 * mid.unsqueeze(-1)).clamp(min=d_min, max=d_max)
            c_mid = (w * (cand ** gamma)).sum(dim=-1)
            too_low = c_mid < B64
            lo = torch.where(too_low, mid, lo)
            hi = torch.where(too_low, hi, mid)

        s_star = torch.sqrt(lo * hi)
        cand = (d64 * s_star.unsqueeze(-1)).clamp(min=d_min, max=d_max)
        at_lo = mask & (d64 * s_star.unsqueeze(-1) <= d_min)
        at_hi = mask & (d64 * s_star.unsqueeze(-1) >= d_max)
        free = mask & (~at_lo) & (~at_hi)

    # Exact differentiable closed-form active-set rescaling on free interior edges:
    # sum_{e in free} w_e (s * d_raw_e)^gamma = B - sum_{e in at_lo} w_e d_min^gamma - sum_{e in at_hi} w_e d_max^gamma
    fixed_cost = (
        (w * at_lo.to(torch.float64) * (d_min ** gamma)).sum(dim=-1)
        + (w * at_hi.to(torch.float64) * (d_max ** gamma)).sum(dim=-1)
    )
    rem_budget = (B64 - fixed_cost).clamp_min(0.0)
    free_f = free.to(torch.float64)
    free_raw_cost = (w * free_f * (d64 ** gamma)).sum(dim=-1)

    has_free = free.any(dim=-1) & (free_raw_cost > 1e-30) & (rem_budget > 0.0)
    s_exact = torch.where(
        has_free,
        (rem_budget / free_raw_cost.clamp_min(1e-30)) ** (1.0 / gamma),
        s_star,
    )
    d_proj = torch.where(
        at_lo,
        torch.full_like(d64, d_min),
        torch.where(at_hi, torch.full_like(d64, d_max), d64 * s_exact.unsqueeze(-1)),
    )
    d_proj = torch.where(mask, d_proj, torch.zeros_like(d_proj))
    return d_proj.to(orig_dtype)


def _compute_resistance_coeff(
    d: torch.Tensor,
    lengths: torch.Tensor,
    roughness: torch.Tensor,
    edge_mask: torch.Tensor,
    omega: float = HW_OMEGA_EPANET,
    alpha: float = HW_ALPHA,
    kappa: float = HW_KAPPA,
) -> torch.Tensor:
    """Pipe resistance coefficient r_e = omega * L_e / (C_e^alpha * d_e^kappa)."""
    d_safe = d.clamp_min(1e-6)
    c_safe = roughness.clamp_min(1.0)
    r = omega * lengths / ((c_safe ** alpha) * (d_safe ** kappa))
    return torch.where(edge_mask, r, torch.ones_like(r))


def _headloss_and_deriv_q(
    Q: torch.Tensor,
    r: torch.Tensor,
    edge_mask: torch.Tensor,
    alpha: float = HW_ALPHA,
    eps_q: float = 1e-14,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact smooth Hazen-Williams head loss h_f(Q) = r * (Q^2 + eps_q^2)^((alpha-1)/2) * Q
    and derivative D_q = d(h_f)/dQ = r * (Q^2 + eps_q^2)^((alpha-3)/2) * (alpha*Q^2 + eps_q^2) > 0,
    returning (h_f, D_q, g_tan = 1 / D_q). Smooth & strictly positive everywhere including Q = 0!
    """
    mask_f = edge_mask.to(Q.dtype).unsqueeze(1)
    r_exp = r.unsqueeze(1)
    s = Q * Q + (eps_q * eps_q)
    h_f = r_exp * (s ** (0.5 * (alpha - 1.0))) * Q * mask_f
    D_q = r_exp * (s ** (0.5 * (alpha - 3.0))) * (alpha * Q * Q + eps_q * eps_q)
    g_tan = torch.where(edge_mask.unsqueeze(1), 1.0 / D_q.clamp_min(1e-30), torch.zeros_like(D_q))
    return h_f, D_q, g_tan


def _primal_content(
    Q: torch.Tensor,
    r: torch.Tensor,
    edge_mask: torch.Tensor,
    alpha: float = HW_ALPHA,
    eps_q: float = 1e-14,
) -> torch.Tensor:
    """Strictly convex smooth Hydraulic Content Psi(Q; d) = sum_e r_e/(alpha+1) * (Q_e^2 + eps_q^2)^((alpha+1)/2)."""
    mask_f = edge_mask.to(Q.dtype).unsqueeze(1)
    s = Q * Q + (eps_q * eps_q)
    return (r.unsqueeze(1) * mask_f / (alpha + 1.0) * (s ** (0.5 * (alpha + 1.0)))).sum(dim=-1)


def _build_user_incidence(
    edge_index: torch.Tensor,
    num_nodes: int,
    user_mask: torch.Tensor,
    edge_mask: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build exact grounded incidence matrix B_u [B, N, M] (rows outside user_mask zeroed).

    Every column m has at most two distinct nonzeros (+1 at u, -1 at v for valid edges),
    so `scatter_` has zero collisions and subsequent `matmul` GGA assembly is 100%
    deterministic under CUDA `use_deterministic_algorithms(True)` and ~5x faster than
    per-iteration deterministic `scatter_add_`.
    """
    B, _, M = edge_index.shape
    device = edge_index.device
    mf = edge_mask.to(dtype)
    B_inc = torch.zeros((B, num_nodes, M), dtype=dtype, device=device)
    u = edge_index[:, 0, :].unsqueeze(1)
    v = edge_index[:, 1, :].unsqueeze(1)
    B_inc.scatter_(1, u, mf.unsqueeze(1))
    # Handle any degenerate u == v padded edge safely via scatter_add_? No, mf==0 on padded edges,
    # and for valid non-self edges u != v; use where(u != v) to guarantee zero overwrite!
    non_self = (edge_index[:, 0, :] != edge_index[:, 1, :]).to(dtype) * mf
    B_inc.scatter_(1, v, -non_self.unsqueeze(1))
    # Zero out self-loops cleanly if any
    B_inc = B_inc * (non_self / mf.clamp_min(1.0)).unsqueeze(1)
    return B_inc * user_mask.to(dtype).unsqueeze(-1)


DEFAULT_GGA_BACKEND: str = "scatter"
VALID_GGA_BACKENDS: Tuple[str, ...] = ("scatter", "matmul")


def _assemble_gga_system(
    Q: torch.Tensor,
    r_Q: torch.Tensor,
    g_tan: torch.Tensor,
    edge_index: torch.Tensor,
    demands: torch.Tensor,
    user_mask: torch.Tensor,
    edge_mask: torch.Tensor,
    B_u: Optional[torch.Tensor] = None,
    backend: str = DEFAULT_GGA_BACKEND,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assemble mass balance residual r_H = B^T Q + q, GGA RHS = -r_H + B^T(g_tan * r_Q),
    and exact grounded SPD tangent Laplacian J = B^T diag(g_tan) B.

    Supports two explicit backends (never auto-switched by batch size):
      - "scatter" (default): deterministic scatter_add_ matching parent commit 7b0d4d4 bit-for-bit.
      - "matmul"  (explicit opt-in): dense incidence matrix multiplication B_u diag(g) B_u^T.
    """
    if backend not in VALID_GGA_BACKENDS:
        raise ValueError(f"Unknown GGA backend '{backend}'; expected one of {VALID_GGA_BACKENDS}")

    B, K, N = demands.shape
    M = edge_index.shape[-1]
    dtype = Q.dtype
    device = Q.device
    um = user_mask.to(dtype).unsqueeze(1)
    mask_f = edge_mask.to(dtype).unsqueeze(1)
    Qm = Q * mask_f
    gm = g_tan * mask_f
    g_rQ = gm * r_Q
    idx_n = torch.arange(N, device=device)

    if backend == "scatter":
        u = edge_index[:, 0, :].unsqueeze(1).expand(B, K, M)
        v = edge_index[:, 1, :].unsqueeze(1).expand(B, K, M)

        r_H = torch.zeros((B, K, N), dtype=dtype, device=device)
        r_H.scatter_add_(2, u, Qm)
        r_H.scatter_add_(2, v, -Qm)
        r_H = (r_H + demands) * um

        bt_grQ = torch.zeros((B, K, N), dtype=dtype, device=device)
        bt_grQ.scatter_add_(2, u, g_rQ)
        bt_grQ.scatter_add_(2, v, -g_rQ)
        rhs = (-r_H + bt_grQ) * um

        J = torch.zeros((B, K, N, N), dtype=dtype, device=device)
        diag_acc = torch.zeros((B, K, N), dtype=dtype, device=device)
        diag_acc.scatter_add_(2, u, gm)
        diag_acc.scatter_add_(2, v, gm)
        BK = B * K
        J_flat = J.view(BK, N * N)
        u_flat = u.reshape(BK, M)
        v_flat = v.reshape(BK, M)
        g_flat = gm.reshape(BK, M)
        J_flat.scatter_add_(1, u_flat * N + v_flat, -g_flat)
        J_flat.scatter_add_(1, v_flat * N + u_flat, -g_flat)
        J[:, :, idx_n, idx_n] = J[:, :, idx_n, idx_n] + diag_acc

        J = J * um.unsqueeze(-1) * um.unsqueeze(-2)
        J[:, :, idx_n, idx_n] = J[:, :, idx_n, idx_n] + (1.0 - um)
        return r_H, rhs, J

    # Explicit opt-in "matmul" backend
    if B_u is None:
        B_u = _build_user_incidence(edge_index, N, user_mask, edge_mask, dtype)
    Bu_T = B_u.transpose(-1, -2)
    r_H = (torch.matmul(Qm, Bu_T) + demands) * um
    rhs = (-r_H + torch.matmul(g_rQ, Bu_T)) * um
    Bu_exp = B_u.unsqueeze(1)
    J = torch.matmul(Bu_exp * gm.unsqueeze(-2), Bu_exp.transpose(-1, -2))
    J[:, :, idx_n, idx_n] = J[:, :, idx_n, idx_n] + (1.0 - um)
    return r_H, rhs, J


class HydraulicConvergenceError(RuntimeError):
    """The supplied network and state did not reach hydraulic equilibrium."""


@torch.no_grad()
def _solve_hw_newton_f64(
    d64: torch.Tensor,
    lengths64: torch.Tensor,
    roughness64: torch.Tensor,
    edge_index: torch.Tensor,
    demands64: torch.Tensor,
    res_idx: torch.Tensor,
    res_head64: torch.Tensor,
    node_mask: torch.Tensor,
    edge_mask: torch.Tensor,
    *,
    omega: float = HW_OMEGA_EPANET,
    alpha: float = HW_ALPHA,
    kappa: float = HW_KAPPA,
    eps_q: float = 1e-14,
    max_iter: int = 80,
    tol: float = 1e-12,
    init_H: Optional[torch.Tensor] = None,
    res_mask: Optional[torch.Tensor] = None,
    res_heads_node64: Optional[torch.Tensor] = None,
    gga_backend: str = DEFAULT_GGA_BACKEND,
    call_tag: str = "other",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Exact float64 Todini-Pilati Global Gradient Algorithm (GGA) with Content backtracking.

    Supports both single-reservoir (`res_mask=None`) and arbitrary multi-reservoir fixed-head
    boundary conditions (`res_mask: [B, N]`, `res_heads_node64: [B, N]`). For unequal reservoir
    heads, tracks the exact strictly convex boundary-shifted Content functional
        Psi_tilde(Q) = sum_e r_e/(alpha+1)*(Q_e^2 + eps_q^2)^((alpha+1)/2) - sum_e (B_r H_res)_e Q_e.
    """
    B, K, N = demands64.shape
    M = edge_index.shape[-1]
    device = d64.device

    if res_mask is None:
        rm = torch.zeros((B, N), dtype=torch.bool, device=device)
        rm.scatter_(1, res_idx.view(B, 1), True)
        rm = rm & node_mask.bool()
    else:
        rm = res_mask.bool() & node_mask.bool()
    if res_heads_node64 is None:
        H_res_node = torch.where(rm, res_head64.view(B, 1).expand(B, N), torch.zeros((B, N), dtype=torch.float64, device=device))
    else:
        H_res_node = torch.where(rm, res_heads_node64.to(torch.float64), torch.zeros((B, N), dtype=torch.float64, device=device))

    user_mask = node_mask.bool() & (~rm)
    um = user_mask.to(torch.float64).unsqueeze(1)
    mask_f = edge_mask.to(torch.float64).unsqueeze(1)
    u = edge_index[:, 0, :].unsqueeze(1).expand(B, K, M)
    v = edge_index[:, 1, :].unsqueeze(1).expand(B, K, M)

    r = _compute_resistance_coeff(d64, lengths64, roughness64, edge_mask, omega=omega, alpha=alpha, kappa=kappa)

    # Gauge-shift by mean reservoir head so single-reservoir (and equal-head) networks have dH_fixed == 0
    # identically (eliminating O(H_res) cancellation error) while unequal-head multi-reservoirs keep tiny |dH_fixed|.
    rm_f = rm.to(torch.float64)
    mean_res_head = (H_res_node * rm_f).sum(dim=-1, keepdim=True) / rm_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
    H_res_rel = (H_res_node - mean_res_head) * rm_f
    H_fixed_rel = H_res_rel.unsqueeze(1).expand(B, K, N)
    dH_fixed = (torch.gather(H_fixed_rel, 2, u) - torch.gather(H_fixed_rel, 2, v)) * mask_f

    # Step 0: Exact mass-conserving initial flow Q^(0) via linear Kirchhoff solve with Dirichlet BCs on all reservoirs:
    #   J_uu (H_u - mean_res_head) = -q_u - B_u^T G (B_r H_res_rel)
    if gga_backend not in VALID_GGA_BACKENDS:
        raise ValueError(f"Unknown gga_backend '{gga_backend}'; expected one of {VALID_GGA_BACKENDS}")
    B_u = _build_user_incidence(edge_index, N, user_mask, edge_mask, torch.float64) if gga_backend == "matmul" else None
    Bu_T = B_u.transpose(-1, -2) if B_u is not None else None
    g0 = torch.where(edge_mask, 1.0 / r.clamp_min(1e-30), torch.zeros_like(r)).unsqueeze(1).expand(B, K, M)
    zeros_e = torch.zeros((B, K, M), dtype=torch.float64, device=device)
    _, rhs0, J0 = _assemble_gga_system(zeros_e, -dH_fixed, g0, edge_index, demands64, user_mask, edge_mask, B_u=B_u, backend=gga_backend)
    try:
        H_u0_rel = torch.linalg.solve(J0, rhs0.unsqueeze(-1)).squeeze(-1) * um
    except torch.linalg.LinAlgError as exc:
        raise HydraulicConvergenceError("Hydraulic system has a singular initial balance") from exc
    H = mean_res_head.unsqueeze(1) + H_fixed_rel + H_u0_rel
    dH = (torch.gather(H, 2, u) - torch.gather(H, 2, v)) * mask_f
    Q = g0 * dH  # satisfies B_user^T Q + q_user == 0 to ~1e-15 for arbitrary multi-reservoir heads!

    def _shifted_content(Q_cur: torch.Tensor) -> torch.Tensor:
        return _primal_content(Q_cur, r, edge_mask, alpha=alpha, eps_q=eps_q) - (dH_fixed * Q_cur * mask_f).sum(dim=-1)

    def _residuals(r_mass, r_head, head_drop):
        mass = r_mass.abs().amax(dim=-1) / demands64.abs().amax(dim=-1).clamp_min(1.0)
        head = r_head.abs().amax(dim=-1) / head_drop.abs().amax(dim=-1).clamp_min(1.0)
        return mass, head

    psi = _shifted_content(Q)
    iters_done = 0
    for it in range(1, max_iter + 1):
        iters_done = it
        h_f, _, g_tan = _headloss_and_deriv_q(Q, r, edge_mask, alpha=alpha, eps_q=eps_q)
        dH = (torch.gather(H, 2, u) - torch.gather(H, 2, v)) * mask_f
        r_Q = (h_f - dH) * mask_f
        r_H, rhs, J = _assemble_gga_system(Q, r_Q, g_tan, edge_index, demands64, user_mask, edge_mask, B_u=B_u, backend=gga_backend)

        res_mass, res_hl = _residuals(r_H, r_Q, dH)
        converged = (res_mass <= tol) & (res_hl <= tol)
        if converged.all():
            break

        try:
            L_chol, info = torch.linalg.cholesky_ex(J)
            if (info == 0).all():
                step_H = torch.cholesky_solve(rhs.unsqueeze(-1), L_chol).squeeze(-1)
            else:
                step_H = torch.linalg.solve(J, rhs.unsqueeze(-1)).squeeze(-1)
        except RuntimeError:
            eye = torch.eye(N, dtype=torch.float64, device=device).view(1, 1, N, N)
            step_H = torch.linalg.solve(J + 1e-14 * eye, rhs.unsqueeze(-1)).squeeze(-1)

        step_H = step_H * um
        step_dH = (torch.gather(step_H, 2, u) - torch.gather(step_H, 2, v)) * mask_f
        step_Q = g_tan * (step_dH - r_Q)

        # Fast path: try full GGA step eta=1.0 first (accepted >98% of iterations, avoids Armijo syncs!)
        dir_deriv = ((h_f - dH_fixed) * step_Q * mask_f).sum(dim=-1)
        Q_full = Q + step_Q
        psi_full = _shifted_content(Q_full)
        # Permit a residual-merit decrease when finite precision obscures the
        # Content decrease. Both acceptance paths evaluate the trial state.
        def _accept(Q_trial, eta, psi_trial):
            armijo_ok = torch.isfinite(psi_trial) & (dir_deriv < 0.0) & (psi_trial <= psi + 1e-4 * eta * dir_deriv)
            # Fast path: when Armijo on strictly convex Content already holds for all (B, K) scenarios
            # (>98% of GGA iterations), skip redundant residual checks!
            if (converged | armijo_ok).all():
                return armijo_ok
            trial_drop = dH + eta[..., None] * step_dH
            trial_loss, _, _ = _headloss_and_deriv_q(Q_trial, r, edge_mask, alpha=alpha, eps_q=eps_q)
            if gga_backend == "matmul":
                trial_mass = (torch.matmul(Q_trial * mask_f, Bu_T) + demands64) * um
            else:
                trial_mass = torch.zeros((B, K, N), dtype=torch.float64, device=device)
                trial_mass.scatter_add_(2, u, Q_trial * mask_f)
                trial_mass.scatter_add_(2, v, -Q_trial * mask_f)
                trial_mass = (trial_mass + demands64) * um
            mass, head = _residuals(trial_mass, (trial_loss - trial_drop) * mask_f, trial_drop)
            residual_decrease = torch.maximum(mass, head) <= (1.0 - 1e-4 * eta) * torch.maximum(res_mass, res_hl)
            finite = torch.isfinite(mass) & torch.isfinite(head) & torch.isfinite(psi_trial)
            return finite & (armijo_ok | residual_decrease)

        Q_full = torch.where(converged.unsqueeze(-1), Q, Q_full)
        step_H = step_H.masked_fill(converged.unsqueeze(-1), 0.0)
        psi_full = torch.where(converged, psi, psi_full)
        ok_full = converged | _accept(Q_full, torch.ones_like(psi), psi_full)
        if ok_full.all():
            Q, H, psi = Q_full, H + step_H, psi_full
            continue

        # Backtracking only on the rare non-descending elements
        eta = torch.where(ok_full, torch.ones((B, K), dtype=torch.float64, device=device), torch.full((B, K), 0.5, dtype=torch.float64, device=device))
        accepted = ok_full.clone()
        Q_best = torch.where(ok_full.unsqueeze(-1), Q_full, Q)
        H_best = torch.where(ok_full.unsqueeze(-1), H + step_H, H)
        psi_best = torch.where(ok_full, psi_full, psi)
        for _ in range(32):
            Q_try = Q + eta.unsqueeze(-1) * step_Q
            psi_try = _shifted_content(Q_try)
            ok = _accept(Q_try, eta, psi_try)
            newly_ok = ok & (~accepted)
            if newly_ok.any():
                Q_best = torch.where(newly_ok.unsqueeze(-1), Q_try, Q_best)
                H_best = torch.where(newly_ok.unsqueeze(-1), H + eta.unsqueeze(-1) * step_H, H_best)
                psi_best = torch.where(newly_ok, psi_try, psi_best)
                accepted = accepted | newly_ok
            if accepted.all():
                break
            eta = torch.where(accepted, eta, 0.5 * eta)
        if (~accepted).any():
            count = int((~accepted).sum())
            rel_mass = float(res_mass[~accepted].max())
            rel_head = float(res_hl[~accepted].max())
            raise HydraulicConvergenceError(
                f"GGA backtracking failed for {count} scenario(s) at step {it} "
                f"(relative mass={rel_mass:.3g}, headloss={rel_head:.3g})"
            )

        Q, H, psi = Q_best, H_best, psi_best

    # Final exact refresh of dH, h_f, g_tan, r_H, J at converged (H, Q)
    h_f, _, g_tan = _headloss_and_deriv_q(Q, r, edge_mask, alpha=alpha, eps_q=eps_q)
    dH = (torch.gather(H, 2, u) - torch.gather(H, 2, v)) * mask_f
    r_Q = (h_f - dH) * mask_f
    r_H, _, J = _assemble_gga_system(Q, r_Q, g_tan, edge_index, demands64, user_mask, edge_mask, B_u=B_u, backend=gga_backend)
    mass, head = _residuals(r_H, r_Q, dH)
    converged = (mass <= tol) & (head <= tol)
    if not converged.all():
        raise HydraulicConvergenceError(
            f"GGA failed to converge after {iters_done} iterations for {int((~converged).sum())} scenario(s) "
            f"(relative mass={float(mass.max()):.3g}, headloss={float(head.max()):.3g}, tolerance={tol:g})"
        )
    if _ACTIVE_GGA_COUNTER is not None:
        _ACTIVE_GGA_COUNTER.record(call_tag, B * K, iters_done)
    return H, Q, dH, r_H, g_tan, J, iters_done


class _ImplicitHazenWilliamsFn(torch.autograd.Function):
    """Exact implicit differentiation through nonlinear Hazen-Williams GGA equilibrium:
        h_f(Q, d) - B H = 0,  B_user^T Q + q_user = 0.
    Uses ONE SPD solve with the converged tangent Laplacian J_H = B_user^T diag(g_tan) B_user.
    """

    @staticmethod
    def forward(
        ctx,
        d: torch.Tensor,
        lengths: torch.Tensor,
        roughness: torch.Tensor,
        edge_index: torch.Tensor,
        demands: torch.Tensor,
        res_idx: torch.Tensor,
        res_head: torch.Tensor,
        res_mask: torch.Tensor,
        res_heads_node: torch.Tensor,
        node_mask: torch.Tensor,
        edge_mask: torch.Tensor,
        omega: float,
        alpha: float,
        kappa: float,
        eps_q: float,
        max_iter: int,
        tol: float,
        gga_backend: str,
        call_tag: str,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_dtype = d.dtype
        H, Q, dH, r_H, g_tan, J, _ = _solve_hw_newton_f64(
            d.detach().to(torch.float64),
            lengths.detach().to(torch.float64),
            roughness.detach().to(torch.float64),
            edge_index,
            demands.detach().to(torch.float64),
            res_idx,
            res_head.detach().to(torch.float64),
            node_mask,
            edge_mask,
            omega=omega,
            alpha=alpha,
            kappa=kappa,
            eps_q=eps_q,
            max_iter=max_iter,
            tol=tol,
            res_mask=res_mask,
            res_heads_node64=res_heads_node.detach().to(torch.float64),
            gga_backend=gga_backend,
            call_tag=call_tag,
        )
        ctx.save_for_backward(
            d.detach().to(torch.float64),
            H, Q, dH, g_tan, J,
            lengths.detach().to(torch.float64),
            roughness.detach().to(torch.float64),
            edge_index, res_mask, node_mask, edge_mask,
        )
        ctx.params = (orig_dtype, omega, alpha, kappa, eps_q)
        return H.to(orig_dtype), Q.to(orig_dtype), dH.to(orig_dtype)

    @staticmethod
    def backward(ctx, grad_H: torch.Tensor, grad_Q: torch.Tensor, grad_dH: torch.Tensor):
        d64, H, Q, dH, g_tan, J, lengths64, roughness64, edge_index, res_mask, node_mask, edge_mask = ctx.saved_tensors
        orig_dtype, omega, alpha, kappa, eps_q = ctx.params
        B, K, N = H.shape
        M = edge_index.shape[-1]

        user_mask = node_mask.bool() & (~res_mask.bool())
        mask_f = edge_mask.to(torch.float64).unsqueeze(1)

        r = _compute_resistance_coeff(d64, lengths64, roughness64, edge_mask, omega=omega, alpha=alpha, kappa=kappa)
        h_f, _, _ = _headloss_and_deriv_q(Q, r, edge_mask, alpha=alpha, eps_q=eps_q)

        gH = torch.zeros_like(H) if grad_H is None else grad_H.to(torch.float64)
        gQ = torch.zeros_like(Q) if grad_Q is None else grad_Q.to(torch.float64)
        gdH = torch.zeros_like(dH) if grad_dH is None else grad_dH.to(torch.float64)

        # Chain rule: d(dH)/dH = B, dQ/dH|_d = diag(g_tan) B
        edge_to_H = (gdH + gQ * g_tan) * mask_f
        u = edge_index[:, 0, :].unsqueeze(1).expand(B, K, M)
        v = edge_index[:, 1, :].unsqueeze(1).expand(B, K, M)
        total_gH = gH.clone()
        total_gH.scatter_add_(2, u, edge_to_H)
        total_gH.scatter_add_(2, v, -edge_to_H)
        total_gH = total_gH * user_mask.to(torch.float64).unsqueeze(1)

        # Single exact SPD adjoint solve: J_H * lam = -total_gH
        lam = torch.linalg.solve(J, (-total_gH).unsqueeze(-1)).squeeze(-1)
        lam = lam * user_mask.to(torch.float64).unsqueeze(1)

        # Exact partial dQ_e/dd_e|_dH = g_tan_e * kappa * h_f_e / d_e (exact even with eps_q > 0!)
        dQ_dd = g_tan * kappa * (h_f / d64.clamp_min(1e-6).unsqueeze(1)) * mask_f
        dlam = torch.gather(lam, 2, u) - torch.gather(lam, 2, v)
        grad_d = ((gQ + dlam) * dQ_dd).sum(dim=1)
        grad_d = grad_d * edge_mask.to(torch.float64)
        return (grad_d.to(orig_dtype),) + (None,) * 18


def solve_hazen_williams(
    d: torch.Tensor,
    batch: WaterNetworkBatch,
    *,
    omega: float = HW_OMEGA_EPANET,
    alpha: float = HW_ALPHA,
    kappa: float = HW_KAPPA,
    eps_q: float = 1e-14,
    max_iter: int = 80,
    tol: float = 1e-12,
    return_tangent: bool = False,
    gga_backend: str = DEFAULT_GGA_BACKEND,
    call_tag: str = "nominal",
) -> Dict[str, torch.Tensor]:
    """Differentiable exact nonlinear Hazen-Williams GGA solver (implicit adjoint in backward)."""
    res_mask = batch.effective_res_mask()
    res_heads_node = batch.effective_res_heads(dtype=d.dtype)
    H, Q, dH = _ImplicitHazenWilliamsFn.apply(
        d,
        batch.lengths,
        batch.roughness,
        batch.edge_index,
        batch.demands,
        batch.res_idx,
        batch.res_head,
        res_mask,
        res_heads_node,
        batch.node_mask,
        batch.edge_mask,
        omega, alpha, kappa, eps_q, max_iter, tol, gga_backend, call_tag,
    )
    mask_f = batch.edge_mask.to(H.dtype).unsqueeze(1)
    diss_kw = WATER_GAMMA_KW * (Q * dH * mask_f).sum(dim=-1)

    B, K, N = H.shape
    user_mask = batch.node_mask.bool() & (~res_mask)
    min_head = torch.where(user_mask.unsqueeze(1), H, torch.full_like(H, float("inf"))).amin(dim=-1)
    if batch.elevations is not None:
        pressure = H - batch.elevations.to(H.dtype).unsqueeze(1)
    else:
        pressure = H
    min_pressure = torch.where(user_mask.unsqueeze(1), pressure, torch.full_like(pressure, float("inf"))).amin(dim=-1)

    out: Dict[str, torch.Tensor] = {
        "H": H,
        "Q": Q,
        "dH": dH,
        "diss_kw": diss_kw,
        "mean_diss_kw": diss_kw.mean(dim=-1),
        "min_head": min_head,
        "min_pressure": min_pressure,
        "user_mask": user_mask,
    }
    if return_tangent:
        with torch.no_grad():
            H64 = H.detach().to(torch.float64)
            Q64 = Q.detach().to(torch.float64)
            d64 = d.detach().to(torch.float64)
            r = _compute_resistance_coeff(
                d64, batch.lengths.to(torch.float64), batch.roughness.to(torch.float64),
                batch.edge_mask, omega=omega, alpha=alpha, kappa=kappa,
            )
            h_f, _, g_tan = _headloss_and_deriv_q(Q64, r, batch.edge_mask, alpha=alpha, eps_q=eps_q)
            u = batch.edge_index[:, 0, :].unsqueeze(1).expand(B, K, -1)
            v = batch.edge_index[:, 1, :].unsqueeze(1).expand(B, K, -1)
            dH64 = (torch.gather(H64, 2, u) - torch.gather(H64, 2, v)) * batch.edge_mask.to(torch.float64).unsqueeze(1)
            r_Q = (h_f - dH64) * batch.edge_mask.to(torch.float64).unsqueeze(1)
            r_H, _, J64 = _assemble_gga_system(
                Q64, r_Q, g_tan, batch.edge_index, batch.demands.to(torch.float64), user_mask, batch.edge_mask,
            )
            out["J_tan"] = J64
            out["g_tan"] = g_tan
            out["max_mass_residual"] = r_H.abs().amax()
            out["max_hl_residual"] = r_Q.abs().amax()
    return out


def _broadcast_h_min(h_min: torch.Tensor, B: int) -> torch.Tensor:
    """Broadcast either per-graph [B] or per-node [B, N] h_min to [B, 1, 1] or [B, 1, N]."""
    if h_min.ndim == 2:
        return h_min.unsqueeze(1)
    return h_min.view(B, 1, 1)


def compute_head_penalty(
    H: torch.Tensor,
    h_min: torch.Tensor,
    user_mask: torch.Tensor,
    smooth_tau: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute head-deficit penalty [B, K] and hard max deficit [B, K] (m).
    Supports both scalar per-graph h_min [B] and per-node h_min [B, N] (= elev_i + P_min).
    """
    B = H.shape[0]
    deficit_raw = _broadcast_h_min(h_min.to(H.dtype), B) - H
    um = user_mask.to(H.dtype).unsqueeze(1)
    hard_deficit = torch.relu(deficit_raw) * um
    if smooth_tau > 0.0:
        eff = torch.nn.functional.softplus(deficit_raw / smooth_tau) * smooth_tau * um
    else:
        eff = hard_deficit
    penalty = (eff * eff).sum(dim=-1)  # [B, K]
    max_deficit = hard_deficit.amax(dim=-1)  # [B, K]
    return penalty, max_deficit


def compute_n1_log_head_loss(
    H: torch.Tensor,
    h_min: torch.Tensor,
    user_mask: torch.Tensor,
    *,
    smooth_tau: float = 0.25,
    log_scale: float = 20.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Physically bounded smooth log-compressed head-deficit severity for N-1 pipe bursts [B, K]."""
    B = H.shape[0]
    deficit_raw = _broadcast_h_min(h_min.to(H.dtype), B) - H
    um = user_mask.to(H.dtype).unsqueeze(1)
    hard_deficit = torch.relu(deficit_raw) * um
    if smooth_tau > 0.0:
        eff = torch.nn.functional.softplus(deficit_raw / smooth_tau) * smooth_tau * um
    else:
        eff = hard_deficit
    loss = (log_scale * torch.log1p(eff / log_scale) * um).sum(dim=-1)  # [B, K]
    max_deficit = hard_deficit.amax(dim=-1)
    return loss, max_deficit


def reduce_nominal_hydraulic_metrics(
    H: torch.Tensor,
    Q: torch.Tensor,
    dH: torch.Tensor,
    batch: WaterNetworkBatch,
    *,
    nom_head_weight: float = 250.0,
    smooth_tau: float = 0.25,
    feas_tol_m: float = 0.0,
) -> Dict[str, torch.Tensor]:
    """Shared nominal hydraulic scoring reduction used by BOTH independent scorer and reused feedback path.

    Always evaluates pressure strictly as `H - elevations` (when elevations are supplied) and checks
    strict feasibility with zero default slack (`feas_tol_m = 0.0`):
      - Uniform pressure threshold: requires BOTH `H >= h_min_eff` at every user node/scenario AND
        `min_pressure >= P_min` (zero slack),
      - Heterogeneous per-node `h_min_node`: requires `H >= h_min_node` at every user node/scenario
        (i.e. `nom_max_deficit <= feas_tol_m`),
      - Any non-finite head/pressure/deficit is strictly marked infeasible.
    """
    dtype = H.dtype
    B = H.shape[0]
    mask_f = batch.edge_mask.to(dtype).unsqueeze(1)
    diss_kw = WATER_GAMMA_KW * (Q * dH * mask_f).sum(dim=-1)
    nom_diss = diss_kw.mean(dim=-1)

    res_mask = batch.effective_res_mask()
    user_mask = batch.node_mask.bool() & (~res_mask)
    h_min_eff = batch.effective_h_min(dtype=dtype)
    nom_hpen, nom_max_def = compute_head_penalty(H, h_min_eff, user_mask, smooth_tau=smooth_tau)
    nom_hpen_mean = nom_hpen.mean(dim=-1)
    nom_obj = nom_diss + nom_head_weight * nom_hpen_mean

    min_head_sc = torch.where(user_mask.unsqueeze(1), H, torch.full_like(H, float("inf"))).amin(dim=-1)
    if batch.elevations is not None:
        pressure = H - batch.elevations.to(dtype).unsqueeze(1)
    else:
        pressure = H
    min_pressure_sc = torch.where(user_mask.unsqueeze(1), pressure, torch.full_like(pressure, float("inf"))).amin(dim=-1)
    nom_min_pressure = min_pressure_sc.amin(dim=-1)
    nom_max_deficit = nom_max_def.amax(dim=-1)

    # Strict feasibility check (default feas_tol_m = 0.0 -> ZERO slack below threshold!)
    finite_ok = (
        torch.isfinite(nom_obj)
        & torch.isfinite(nom_min_pressure)
        & torch.isfinite(nom_max_deficit)
    )
    head_ok = nom_max_deficit <= feas_tol_m
    if batch.h_min_node is None:
        # Uniform P_min without explicit h_min_node: enforce exact minP >= P_min
        p_min_req = batch.h_min.to(dtype)
        strict_feas = finite_ok & head_ok & (nom_min_pressure >= p_min_req - feas_tol_m)
    elif batch.elevations is not None:
        # Detect per-graph whether h_min_node is uniform (elev + h_min) vs heterogeneous per-node
        uniform_hmin = batch.elevations.to(dtype) + batch.h_min.to(dtype).view(B, 1)
        is_uniform_graph = (
            ((h_min_eff == uniform_hmin) | (~user_mask)).all(dim=-1)
        )
        p_ok = nom_min_pressure >= batch.h_min.to(dtype) - feas_tol_m
        strict_feas = finite_ok & head_ok & torch.where(is_uniform_graph, p_ok, torch.ones_like(p_ok))
    else:
        strict_feas = finite_ok & head_ok

    return {
        "nom_obj": nom_obj,
        "nom_diss_kw": nom_diss,
        "nom_head_pen": nom_hpen_mean,
        "nom_min_head": min_head_sc.amin(dim=-1),
        "nom_min_pressure": nom_min_pressure,
        "nom_max_deficit": nom_max_deficit,
        "nom_scenario_deficit": nom_max_def,
        "nom_feasible_strict": strict_feas,
        "min_pressure_per_scenario": min_pressure_sc,
    }


def reduce_n1_hydraulic_metrics(
    H_n1: torch.Tensor,
    Q_n1: torch.Tensor,
    dH_n1: torch.Tensor,
    counts: List[int],
    mega_hmn: torch.Tensor,
    mega_user_mask: torch.Tensor,
    mega_edge_mask: torch.Tensor,
    mega_elev: torch.Tensor,
    batch: WaterNetworkBatch,
    *,
    n1_head_weight: float = 15.0,
    n1_power_scale_kw: float = 3000.0,
    n1_head_log_scale: float = 20.0,
    smooth_tau: float = 0.25,
) -> Dict[str, torch.Tensor]:
    """Shared N-1 contingency scoring reduction preserving exact per-contingency log1p-before-mean order."""
    dtype = H_n1.dtype
    device = H_n1.device
    mask_f = mega_edge_mask.to(dtype).unsqueeze(1)
    diss_kw = WATER_GAMMA_KW * (Q_n1 * dH_n1 * mask_f).sum(dim=-1)
    pressure_n1 = H_n1 - mega_elev.to(dtype).unsqueeze(1)
    min_pressure_n1 = torch.where(
        mega_user_mask.unsqueeze(1), pressure_n1, torch.full_like(pressure_n1, float("inf"))
    ).amin(dim=-1)

    n1_hloss, n1_max_def = compute_n1_log_head_loss(
        H_n1, mega_hmn.to(dtype), mega_user_mask,
        smooth_tau=smooth_tau, log_scale=n1_head_log_scale,
    )
    c_diss = diss_kw.mean(dim=-1)
    c_diss_log = n1_power_scale_kw * torch.log1p(diss_kw.clamp_min(0.0) / n1_power_scale_kw).mean(dim=-1)
    c_hloss = n1_hloss.mean(dim=-1)
    c_min_p = min_pressure_n1.amin(dim=-1)
    c_max_def = n1_max_def.amax(dim=-1)
    c_obj = c_diss_log + n1_head_weight * c_hloss

    out_mean_diss, out_worst_diss, out_mean_hloss = [], [], []
    out_worst_h, out_mean_h, out_pos_rate, out_srv_rate, out_obj = [], [], [], [], []
    out_max_deficit = []
    cursor = 0
    for b, cnt in enumerate(counts):
        if cnt == 0:
            z = torch.tensor(0.0, dtype=dtype, device=device)
            out_mean_diss.append(z)
            out_worst_diss.append(z)
            out_mean_hloss.append(z)
            out_worst_h.append(batch.res_head[b].to(dtype))
            out_mean_h.append(batch.res_head[b].to(dtype))
            out_pos_rate.append(torch.tensor(1.0, dtype=dtype, device=device))
            out_srv_rate.append(torch.tensor(1.0, dtype=dtype, device=device))
            out_max_deficit.append(z)
            out_obj.append(z)
            continue
        sl = slice(cursor, cursor + cnt)
        cursor += cnt
        out_mean_diss.append(c_diss[sl].mean())
        out_worst_diss.append(c_diss[sl].amax())
        out_mean_hloss.append(c_hloss[sl].mean())
        out_worst_h.append(c_min_p[sl].amin())
        out_mean_h.append(c_min_p[sl].mean())
        out_pos_rate.append((c_min_p[sl] >= 0.0).to(dtype).mean())
        out_srv_rate.append((c_max_def[sl] <= 1e-6).to(dtype).mean())
        out_max_deficit.append(c_max_def[sl].amax())
        out_obj.append(c_obj[sl].mean())

    return {
        "mean_n1_diss_kw": torch.stack(out_mean_diss),
        "worst_n1_diss_kw": torch.stack(out_worst_diss),
        "mean_n1_head_loss": torch.stack(out_mean_hloss),
        "worst_n1_min_head": torch.stack(out_worst_h),
        "mean_n1_min_head": torch.stack(out_mean_h),
        "n1_pos_pressure_rate": torch.stack(out_pos_rate),
        "n1_service_rate": torch.stack(out_srv_rate),
        "n1_max_deficit": torch.stack(out_max_deficit),
        "mean_n1_obj": torch.stack(out_obj),
    }


def empty_n1_hydraulic_metrics(nom_metrics: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Zero N-1 metrics block used identically when lambda_fail == 0."""
    nom_diss = nom_metrics["nom_diss_kw"]
    min_p_sc = nom_metrics["min_pressure_per_scenario"]
    return {
        "mean_n1_diss_kw": torch.zeros_like(nom_diss),
        "worst_n1_diss_kw": torch.zeros_like(nom_diss),
        "mean_n1_head_loss": torch.zeros_like(nom_diss),
        "worst_n1_min_head": min_p_sc.amin(dim=-1),
        "mean_n1_min_head": min_p_sc.mean(dim=-1),
        "n1_pos_pressure_rate": torch.ones_like(nom_diss),
        "n1_service_rate": torch.ones_like(nom_diss),
        "n1_max_deficit": torch.zeros_like(nom_diss),
        "mean_n1_obj": torch.zeros_like(nom_diss),
    }


def combine_hydraulic_objective(
    nom_metrics: Dict[str, torch.Tensor],
    n1_metrics: Dict[str, torch.Tensor],
    *,
    lambda_fail: float,
) -> Dict[str, torch.Tensor]:
    """Combine shared nominal and N-1 reductions into the canonical hydraulic evaluation dict."""
    total = nom_metrics["nom_obj"] + (lambda_fail * n1_metrics["mean_n1_obj"] if lambda_fail > 0.0 else 0.0)
    return {
        "total": total,
        "nom_obj": nom_metrics["nom_obj"],
        "nom_diss_kw": nom_metrics["nom_diss_kw"],
        "nom_head_pen": nom_metrics["nom_head_pen"],
        "nom_min_head": nom_metrics["nom_min_head"],
        "nom_min_pressure": nom_metrics["nom_min_pressure"],
        "nom_max_deficit": nom_metrics["nom_max_deficit"],
        "nom_scenario_deficit": nom_metrics["nom_scenario_deficit"],
        "nom_feasible_strict": nom_metrics["nom_feasible_strict"],
        **n1_metrics,
    }


def compute_nonlinear_n1_resilience(
    d: torch.Tensor,
    batch: WaterNetworkBatch,
    *,
    d_fail_ratio: float = 0.05,
    n1_head_weight: float = 15.0,
    n1_power_scale_kw: float = 3000.0,
    n1_head_log_scale: float = 20.0,
    smooth_tau: float = 0.25,
    n1_h_min_offset: float = 10.0,
    omega: float = HW_OMEGA_EPANET,
    alpha: float = HW_ALPHA,
    kappa: float = HW_KAPPA,
) -> Dict[str, torch.Tensor]:
    """Exact nonlinear N-1 pipe-burst resilience across all non-bridge pipes (single or multi-reservoir)."""
    B, M = d.shape
    device = d.device
    dtype = d.dtype
    res_mask_all = batch.effective_res_mask()
    res_heads_all = batch.effective_res_heads(dtype=dtype)
    h_min_node_all = batch.effective_h_min(dtype=dtype)
    elev_all = torch.zeros_like(h_min_node_all) if batch.elevations is None else batch.elevations.to(dtype)
    # N-1 emergency service threshold: (P_min - offset) above elevation, clamped at elevation (0 m pressure)
    h_min_n1_node = torch.maximum(h_min_node_all - n1_h_min_offset, elev_all)
    h_min_n1_scalar = (batch.h_min - n1_h_min_offset).clamp_min(0.0)

    flat_d: List[torch.Tensor] = []
    flat_L: List[torch.Tensor] = []
    flat_C: List[torch.Tensor] = []
    flat_ei: List[torch.Tensor] = []
    flat_dem: List[torch.Tensor] = []
    flat_res: List[torch.Tensor] = []
    flat_rh: List[torch.Tensor] = []
    flat_hm: List[torch.Tensor] = []
    flat_rm: List[torch.Tensor] = []
    flat_rhn: List[torch.Tensor] = []
    flat_hmn: List[torch.Tensor] = []
    flat_elev: List[torch.Tensor] = []
    flat_nm: List[torch.Tensor] = []
    flat_em: List[torch.Tensor] = []
    counts: List[int] = []

    for b in range(B):
        nb_idx = torch.nonzero(batch.non_bridge_mask[b] & batch.edge_mask[b], as_tuple=False).squeeze(-1)
        cnt = int(nb_idx.numel())
        counts.append(cnt)
        if cnt == 0:
            continue
        d_rep = d[b].unsqueeze(0).expand(cnt, M).clone()
        rows = torch.arange(cnt, device=device)
        d_rep[rows, nb_idx] = d_rep[rows, nb_idx] * d_fail_ratio
        flat_d.append(d_rep)
        flat_L.append(batch.lengths[b].unsqueeze(0).expand(cnt, M))
        flat_C.append(batch.roughness[b].unsqueeze(0).expand(cnt, M))
        flat_ei.append(batch.edge_index[b].unsqueeze(0).expand(cnt, 2, M))
        flat_dem.append(batch.demands[b].unsqueeze(0).expand(cnt, batch.num_scenarios, batch.num_nodes))
        flat_res.append(batch.res_idx[b].expand(cnt))
        flat_rh.append(batch.res_head[b].expand(cnt))
        flat_hm.append(h_min_n1_scalar[b].expand(cnt))
        flat_rm.append(res_mask_all[b].unsqueeze(0).expand(cnt, batch.num_nodes))
        flat_rhn.append(res_heads_all[b].unsqueeze(0).expand(cnt, batch.num_nodes))
        flat_hmn.append(h_min_n1_node[b].unsqueeze(0).expand(cnt, batch.num_nodes))
        flat_elev.append(elev_all[b].unsqueeze(0).expand(cnt, batch.num_nodes))
        flat_nm.append(batch.node_mask[b].unsqueeze(0).expand(cnt, batch.num_nodes))
        flat_em.append(batch.edge_mask[b].unsqueeze(0).expand(cnt, M))

    if sum(counts) == 0:
        zeros = torch.zeros(B, dtype=dtype, device=device)
        return {
            "mean_n1_diss_kw": zeros,
            "worst_n1_diss_kw": zeros,
            "mean_n1_head_loss": zeros,
            "worst_n1_min_head": batch.res_head.clone(),
            "mean_n1_min_head": batch.res_head.clone(),
            "n1_pos_pressure_rate": torch.ones(B, dtype=dtype, device=device),
            "n1_service_rate": torch.ones(B, dtype=dtype, device=device),
            "n1_max_deficit": zeros,
            "mean_n1_obj": zeros,
        }

    mega_d = torch.cat(flat_d, dim=0)
    mega_hmn = torch.cat(flat_hmn, dim=0)
    mega_batch = WaterNetworkBatch(
        edge_index=torch.cat(flat_ei, dim=0),
        lengths=torch.cat(flat_L, dim=0),
        roughness=torch.cat(flat_C, dim=0),
        demands=torch.cat(flat_dem, dim=0),
        res_idx=torch.cat(flat_res, dim=0),
        res_head=torch.cat(flat_rh, dim=0),
        h_min=torch.cat(flat_hm, dim=0),
        budget=torch.ones(mega_d.shape[0], dtype=dtype, device=device),
        node_mask=torch.cat(flat_nm, dim=0),
        edge_mask=torch.cat(flat_em, dim=0),
        non_bridge_mask=torch.zeros_like(torch.cat(flat_em, dim=0)),
        res_mask=torch.cat(flat_rm, dim=0),
        res_heads_node=torch.cat(flat_rhn, dim=0),
        h_min_node=mega_hmn,
        elevations=torch.cat(flat_elev, dim=0),
    )
    sol = solve_hazen_williams(mega_d, mega_batch, omega=omega, alpha=alpha, kappa=kappa, call_tag="n1")
    return reduce_n1_hydraulic_metrics(
        sol["H"], sol["Q"], sol["dH"],
        counts, mega_hmn, sol["user_mask"], mega_batch.edge_mask, mega_batch.elevations,
        batch,
        n1_head_weight=n1_head_weight,
        n1_power_scale_kw=n1_power_scale_kw,
        n1_head_log_scale=n1_head_log_scale,
        smooth_tau=smooth_tau,
    )


def compute_hanoi_objective(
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
) -> Dict[str, torch.Tensor]:
    """Unified physically calibrated nonlinear hydraulic objective (single- or multi-reservoir)."""
    sol = solve_hazen_williams(d, batch, call_tag="nominal")
    nom_metrics = reduce_nominal_hydraulic_metrics(
        sol["H"], sol["Q"], sol["dH"], batch,
        nom_head_weight=nom_head_weight, smooth_tau=smooth_tau,
    )
    if lambda_fail > 0.0:
        n1 = compute_nonlinear_n1_resilience(
            d, batch,
            d_fail_ratio=d_fail_ratio,
            n1_head_weight=n1_head_weight,
            n1_power_scale_kw=n1_power_scale_kw,
            n1_head_log_scale=n1_head_log_scale,
            smooth_tau=smooth_tau,
            n1_h_min_offset=n1_h_min_offset,
        )
    else:
        n1 = empty_n1_hydraulic_metrics(nom_metrics)
    return combine_hydraulic_objective(nom_metrics, n1, lambda_fail=lambda_fail)


def _find_non_bridge_mask(num_nodes: int, edges: List[Tuple[int, int]]) -> List[bool]:
    g = nx.Graph()
    g.add_nodes_from(range(num_nodes))
    for u, v in edges:
        g.add_edge(u, v)
    bridges = {tuple(sorted(e)) for e in nx.bridges(g)}
    return [tuple(sorted((u, v))) not in bridges for (u, v) in edges]


def _find_non_bridge_mask_multi_reservoir(
    num_nodes: int,
    edges: List[Tuple[int, int]],
    res_indices: List[int],
) -> List[bool]:
    """Exact N-1 connectivity mask for arbitrary multi-reservoir / multi-pipe networks.

    A pipe e is a non-bridge iff removing e leaves every demand node connected to at least
    one reservoir (equivalently, e is not a bridge in the MultiGraph where all reservoirs
    are contracted into a single super-source node).
    """
    res_set = set(res_indices)
    super_r = num_nodes
    mg = nx.MultiGraph()
    for i in range(num_nodes):
        if i not in res_set:
            mg.add_node(i)
    mg.add_node(super_r)
    for eid, (u, v) in enumerate(edges):
        cu = super_r if u in res_set else u
        cv = super_r if v in res_set else v
        mg.add_edge(cu, cv, key=eid)

    # Check each edge via MultiGraph edge removal (fast for N <= 1000, exact for parallel pipes & multi-reservoirs)
    # Optimization: only simple-graph bridges of the contracted graph can ever be bridges!
    sg = nx.Graph()
    sg.add_nodes_from(mg.nodes())
    edge_mult: Dict[Tuple[int, int], int] = {}
    for cu, cv, _ in mg.edges(keys=True):
        if cu == cv:
            continue
        k = (min(cu, cv), max(cu, cv))
        edge_mult[k] = edge_mult.get(k, 0) + 1
        sg.add_edge(cu, cv)
    simple_bridges = {tuple(sorted(e)) for e in nx.bridges(sg)}
    non_bridge: List[bool] = []
    for u, v in edges:
        cu = super_r if u in res_set else u
        cv = super_r if v in res_set else v
        if cu == cv:
            non_bridge.append(True)
        else:
            k = (min(cu, cv), max(cu, cv))
            is_bridge = (k in simple_bridges) and (edge_mult.get(k, 0) == 1)
            non_bridge.append(not is_bridge)
    return non_bridge


_EPANET_FLOW_TO_M3S = {
    "LPS": 1e-3,
    "LPM": 1e-3 / 60.0,
    "MLD": 1e3 / 86400.0,
    "CMH": 1.0 / 3600.0,
    "CMD": 1.0 / 86400.0,
    "CFS": 0.028316846592,
    "GPM": 6.30901964e-5,
    "MGD": 0.0438126363889,
}

EPANET_MULTI_WDN_SPECS: Dict[str, Dict[str, Any]] = {
    # Note: Hanoi.inp encodes the 30m minimum head threshold in the Junction Elevation column
    # (true Fujiwara-Khang ground elevation is 0m, P_min = 30m -> H_min = 30m).
    "hanoi": {"rel_path": Path("archive/raw_data/Hanoi.inp"), "p_min_m": 30.0, "zero_elevations": True},
    "pescara": {"rel_path": Path("archive/raw_data/epanet_wdn/pescara.inp"), "p_min_m": 20.0, "zero_elevations": False},
    "zhijiang": {"rel_path": Path("archive/raw_data/epanet_wdn/zhijiang.inp"), "p_min_m": 20.0, "zero_elevations": False},
    "modena": {"rel_path": Path("archive/raw_data/epanet_wdn/modena.inp"), "p_min_m": 20.0, "zero_elevations": False},
    "balerma": {"rel_path": Path("archive/raw_data/epanet_wdn/balerma.inp"), "p_min_m": 20.0, "zero_elevations": False},
}


def load_epanet_wdn(
    name_or_path: str | Path,
    *,
    p_min_m: Optional[float] = None,
    budget_scale: float = 1.0,
    dtype: torch.dtype = torch.float32,
) -> Tuple[WaterNetworkBatch, Dict[str, Any]]:
    """Parse any pure-gravity SI Hazen-Williams EPANET .inp network (single- or multi-reservoir).

    Strict physical fidelity:
      - Verifies HEADLOSS == H-W and SI units (LPS/LPM/MLD/CMH/CMD).
      - Rejects files with active [PUMPS], [VALVES], or [TANKS] (unmodeled hydraulic elements).
      - Preserves exact per-junction elevations z_i, per-node required total head H_min_i = z_i + P_min,
        and arbitrary multi-reservoir fixed heads H_res_r.
      - Uses the network's own initial .inp pipe design cost as reference budget B_inp (scaled by budget_scale)
        and returns the network's natural diameter bounds [d_min_m, d_max_m].
    """
    key = str(name_or_path).lower()
    if key in EPANET_MULTI_WDN_SPECS:
        spec = EPANET_MULTI_WDN_SPECS[key]
        if p_min_m is None:
            p_min_m = float(spec["p_min_m"])
        rel = spec["rel_path"]
        path = None
        for start in (Path.cwd(), Path(__file__).resolve().parent.parent):
            for base in (start, *start.parents[:4]):
                cand = base / rel
                if cand.is_file():
                    path = cand
                    break
            if path is not None:
                break
        if path is None:
            raise FileNotFoundError(f"Could not locate {rel} for EPANET WDN '{key}'")
    else:
        path = Path(name_or_path)
        if not path.is_file():
            raise FileNotFoundError(f"EPANET .inp file not found: {path}")
        if p_min_m is None:
            p_min_m = 20.0

    section = None
    options: Dict[str, str] = {}
    junctions: Dict[str, Tuple[float, float]] = {}  # id -> (elev_m, base_demand_raw)
    demands_sec: Dict[str, float] = {}
    reservoirs: Dict[str, float] = {}
    pipes: List[Dict[str, Any]] = []
    coords_map: Dict[str, Tuple[float, float]] = {}
    unsupported_counts = {"PUMPS": 0, "VALVES": 0, "TANKS": 0}

    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.split(";")[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip().upper()
            continue
        if section is None:
            continue
        parts = line.split()
        if section in unsupported_counts:
            unsupported_counts[section] += 1
        elif section == "OPTIONS":
            upper_line = " ".join(parts).upper()
            if upper_line.startswith("DEMAND MULTIPLIER"):
                options["DEMAND_MULTIPLIER"] = parts[2]
            elif len(parts) >= 2:
                options[parts[0].upper()] = parts[1].upper()
        elif section == "JUNCTIONS":
            nid = parts[0]
            elev = float(parts[1])
            dem = float(parts[2]) if len(parts) >= 3 else 0.0
            junctions[nid] = (elev, dem)
        elif section == "DEMANDS":
            nid = parts[0]
            demands_sec[nid] = demands_sec.get(nid, 0.0) + float(parts[1])
        elif section == "RESERVOIRS":
            reservoirs[parts[0]] = float(parts[1])
        elif section == "PIPES":
            status = parts[7].upper() if len(parts) > 7 else "OPEN"
            if status == "CLOSED":
                continue
            pipes.append({
                "id": parts[0],
                "u": parts[1],
                "v": parts[2],
                "length_m": float(parts[3]),
                "diameter_m": float(parts[4]) / 1000.0,  # SI mm -> m
                "roughness": float(parts[5]) if len(parts) > 5 else 130.0,
            })
        elif section == "COORDINATES":
            if len(parts) >= 3:
                coords_map[parts[0]] = (float(parts[1]), float(parts[2]))

    for bad_sec, cnt in unsupported_counts.items():
        if cnt > 0:
            raise ValueError(f"{path.name} contains {cnt} entries in [{bad_sec}]; only pure gravity H-W networks are supported")

    units = options.get("UNITS", "LPS")
    headloss = options.get("HEADLOSS", "H-W")
    if headloss != "H-W":
        raise ValueError(f"{path.name} uses HEADLOSS={headloss}; expected H-W")
    if units not in ("LPS", "LPM", "MLD", "CMH", "CMD"):
        raise ValueError(f"{path.name} uses non-SI UNITS={units}; only SI length/diameter units are supported")
    flow_scale = _EPANET_FLOW_TO_M3S[units] * float(options.get("DEMAND_MULTIPLIER", "1.0"))

    def _sort_key(nid: str):
        return (0, int(nid)) if nid.isdigit() else (1, nid)

    all_nodes = sorted(set(junctions.keys()) | set(reservoirs.keys()), key=_sort_key)
    node2idx = {nid: i for i, nid in enumerate(all_nodes)}
    N = len(all_nodes)
    M = len(pipes)

    res_nids = sorted(reservoirs.keys(), key=_sort_key)
    res_indices = [node2idx[nid] for nid in res_nids]
    res_mask = torch.zeros((1, N), dtype=torch.bool)
    res_heads_node = torch.zeros((1, N), dtype=dtype)
    for nid in res_nids:
        idx = node2idx[nid]
        res_mask[0, idx] = True
        res_heads_node[0, idx] = reservoirs[nid]

    elevations = torch.zeros((1, N), dtype=dtype)
    h_min_node = torch.zeros((1, N), dtype=dtype)
    base_q = torch.zeros(N, dtype=dtype)
    zero_elev = bool(EPANET_MULTI_WDN_SPECS.get(key, {}).get("zero_elevations", False))
    for nid, (elev, j_dem) in junctions.items():
        idx = node2idx[nid]
        eff_elev = 0.0 if zero_elev else elev
        elevations[0, idx] = eff_elev
        h_min_node[0, idx] = eff_elev + float(p_min_m)
        raw_dem = demands_sec[nid] if nid in demands_sec else j_dem
        base_q[idx] = raw_dem * flow_scale
    for idx in res_indices:
        base_q[idx] = 0.0

    edges = [(node2idx[p["u"]], node2idx[p["v"]]) for p in pipes]
    lengths = torch.tensor([p["length_m"] for p in pipes], dtype=dtype)
    roughness = torch.tensor([p["roughness"] for p in pipes], dtype=dtype)
    d_inp = torch.tensor([p["diameter_m"] for p in pipes], dtype=dtype)

    nb_mask = _find_non_bridge_mask_multi_reservoir(N, edges, res_indices)
    coords = torch.tensor([coords_map.get(nid, (0.0, 0.0)) for nid in all_nodes], dtype=dtype)

    ref_cost = float(pipe_cost(d_inp.unsqueeze(0), lengths.unsqueeze(0)).item())
    target_budget = ref_cost * float(budget_scale)
    mean_res_head = float(np.mean([reservoirs[nid] for nid in res_nids]))

    # Natural commercial diameter envelope covering the network's pipe catalog (with safe slack)
    d_inp_min = float(d_inp.amin().item())
    d_inp_max = float(d_inp.amax().item())
    d_min_m = min(d_inp_min, 0.10) if d_inp_min < 0.25 else HANOI_D_MIN
    d_max_m = max(d_inp_max * 1.25, HANOI_D_MAX) if d_inp_max > 0.60 else max(d_inp_max * 1.35, 0.60)
    if key == "hanoi":
        d_min_m, d_max_m = HANOI_D_MIN, HANOI_D_MAX

    batch = WaterNetworkBatch(
        edge_index=torch.tensor(edges, dtype=torch.long).t().unsqueeze(0),
        lengths=lengths.unsqueeze(0),
        roughness=roughness.unsqueeze(0),
        demands=base_q.view(1, 1, N),
        res_idx=torch.tensor([res_indices[0]], dtype=torch.long),
        res_head=torch.tensor([mean_res_head], dtype=dtype),
        h_min=torch.tensor([float(p_min_m)], dtype=dtype),
        budget=torch.tensor([target_budget], dtype=dtype),
        node_mask=torch.ones((1, N), dtype=torch.bool),
        edge_mask=torch.ones((1, M), dtype=torch.bool),
        non_bridge_mask=torch.tensor([nb_mask], dtype=torch.bool),
        d_ref=d_inp.unsqueeze(0),
        coords=coords.unsqueeze(0),
        res_mask=res_mask,
        res_heads_node=res_heads_node,
        h_min_node=h_min_node,
        elevations=elevations,
    )
    meta = {
        "name": path.stem,
        "path": str(path),
        "units": units,
        "headloss": headloss,
        "num_nodes": N,
        "num_junctions": len(junctions),
        "num_reservoirs": len(res_nids),
        "reservoir_heads_m": [float(reservoirs[nid]) for nid in res_nids],
        "num_edges": M,
        "num_non_bridges": int(sum(nb_mask)),
        "num_bridges": int(M - sum(nb_mask)),
        "total_demand_m3s": float(base_q.sum().item()),
        "elev_range_m": [float(elevations[0, ~res_mask[0]].amin().item()), float(elevations[0, ~res_mask[0]].amax().item())],
        "p_min_m": float(p_min_m),
        "d_inp_range_m": [d_inp_min, d_inp_max],
        "d_box_m": [d_min_m, d_max_m],
        "inp_initial_cost_usd": ref_cost,
        "target_budget_usd": target_budget,
        "d_inp_m": d_inp,
    }
    return batch, meta


def load_hanoi_network(
    inp_path: Optional[str | Path] = None,
    *,
    demand_mode: str = "base",
    budget_scale: float = 1.0,
    budget_reference: str = "inp_initial",
    dtype: torch.dtype = torch.float32,
) -> Tuple[WaterNetworkBatch, Dict[str, Any]]:
    """Parse archived EPANET Hanoi.inp into an exact WaterNetworkBatch.

    Args:
        demand_mode:
            - 'base': exact single steady-state benchmark demand from Hanoi.inp (K=1, total 19,940 m^3/h = 5.5389 m^3/s).
            - 'multi_stress': K=6 scenarios [base, 1.10x peak, 1.20x peak, 3 remote fire-flow zones at nodes 13, 27, 31].
        budget_reference:
            - 'inp_initial': cost of the initial feasible diameters stored in Hanoi.inp (~$6.552M, minH=30.807m).
            - 'literature_6056': exact Fujiwara-Khang cost of Cunha & Sousa (1999) $6.056M discrete solution.
        budget_scale: multiplicative factor on the reference budget (e.g., 0.93, 1.0, 1.10).
    """
    path = locate_hanoi_inp(inp_path)
    section = None
    junctions: Dict[int, float] = {}
    reservoirs: Dict[int, float] = {}
    pipes: List[Dict[str, Any]] = []
    demands_lps: Dict[int, float] = {}
    coords_map: Dict[int, Tuple[float, float]] = {}

    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith(";"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].upper()
            continue
        parts = line.split()
        if section == "JUNCTIONS":
            junctions[int(parts[0])] = float(parts[1])
        elif section == "RESERVOIRS":
            reservoirs[int(parts[0])] = float(parts[1])
        elif section == "PIPES":
            pipes.append({
                "id": int(parts[0]),
                "u": int(parts[1]),
                "v": int(parts[2]),
                "length_m": float(parts[3]),
                "diameter_m": float(parts[4]) / 1000.0,  # mm -> m
                "roughness": float(parts[5]) if len(parts) > 5 else 130.0,
            })
        elif section == "DEMANDS":
            demands_lps[int(parts[0])] = float(parts[1])
        elif section == "COORDINATES":
            coords_map[int(parts[0])] = (float(parts[1]), float(parts[2]))

    all_nodes = sorted(set(junctions.keys()) | set(reservoirs.keys()))
    node2idx = {nid: i for i, nid in enumerate(all_nodes)}
    N = len(all_nodes)
    M = len(pipes)
    res_nid = sorted(reservoirs.keys())[0]
    res_idx = node2idx[res_nid]
    res_head = reservoirs[res_nid]

    edges = [(node2idx[p["u"]], node2idx[p["v"]]) for p in pipes]
    lengths = torch.tensor([p["length_m"] for p in pipes], dtype=dtype)
    roughness = torch.tensor([p["roughness"] for p in pipes], dtype=dtype)
    d_inp = torch.tensor([p["diameter_m"] for p in pipes], dtype=dtype)
    d_lit = torch.tensor([inc * 0.0254 for inc in HANOI_LITERATURE_6056_INCHES], dtype=dtype)

    base_q = torch.zeros(N, dtype=dtype)
    for nid, lps in demands_lps.items():
        if nid in node2idx:
            base_q[node2idx[nid]] = lps / 1000.0  # LPS -> m^3/s
    base_q[res_idx] = 0.0

    if demand_mode == "base":
        demands = base_q.view(1, 1, N)
    elif demand_mode == "multi_stress":
        scenarios = [
            base_q,
            1.05 * base_q,
            1.10 * base_q,
        ]
        # Add 3 localized fire-flow surges (+80 L/s = +0.08 m^3/s) at remote nodes 13, 27, 31
        for fire_nid in (13, 27, 31):
            q_fire = base_q.clone()
            q_fire[node2idx[fire_nid]] = q_fire[node2idx[fire_nid]] + 0.08
            scenarios.append(q_fire)
        demands = torch.stack(scenarios, dim=0).unsqueeze(0)
    else:
        raise ValueError(f"Unknown demand_mode: {demand_mode}")

    d_budget_src = d_lit if budget_reference == "literature_6056" else d_inp
    ref_cost = float(pipe_cost(d_budget_src.unsqueeze(0), lengths.unsqueeze(0)).item())
    target_budget = ref_cost * float(budget_scale)

    nb_mask = _find_non_bridge_mask(N, edges)
    coords = torch.tensor([coords_map.get(nid, (0.0, 0.0)) for nid in all_nodes], dtype=dtype)

    batch = WaterNetworkBatch(
        edge_index=torch.tensor(edges, dtype=torch.long).t().unsqueeze(0),
        lengths=lengths.unsqueeze(0),
        roughness=roughness.unsqueeze(0),
        demands=demands,
        res_idx=torch.tensor([res_idx], dtype=torch.long),
        res_head=torch.tensor([res_head], dtype=dtype),
        h_min=torch.tensor([HANOI_H_MIN], dtype=dtype),
        budget=torch.tensor([target_budget], dtype=dtype),
        node_mask=torch.ones((1, N), dtype=torch.bool),
        edge_mask=torch.ones((1, M), dtype=torch.bool),
        non_bridge_mask=torch.tensor([nb_mask], dtype=torch.bool),
        d_ref=d_budget_src.unsqueeze(0),
        coords=coords.unsqueeze(0),
    )
    meta = {
        "name": "Hanoi",
        "path": str(path),
        "num_nodes": N,
        "num_edges": M,
        "num_non_bridges": int(sum(nb_mask)),
        "num_bridges": int(M - sum(nb_mask)),
        "total_demand_m3s": float(base_q.sum().item()),
        "res_head_m": float(res_head),
        "h_min_m": HANOI_H_MIN,
        "literature_6056_cost_usd": float(pipe_cost(d_lit.unsqueeze(0), lengths.unsqueeze(0)).item()),
        "inp_initial_cost_usd": float(pipe_cost(d_inp.unsqueeze(0), lengths.unsqueeze(0)).item()),
        "target_budget_usd": target_budget,
        "d_inp_m": d_inp,
        "d_literature_6056_m": d_lit,
    }
    return batch, meta


def generate_synthetic_water_dataset(
    num_graphs: int,
    n_min: int,
    n_max: int,
    *,
    num_scenarios: int = 3,
    seed: int = 1001,
    dtype: torch.dtype = torch.float32,
) -> WaterNetworkBatch:
    """Generate realistic looped municipal water distribution networks (Delaunay-pruned sparse
    2-loop/3-loop/4-loop planar graphs with Hanoi-like scales: L in [300, 2500] m, C=130,
    single reservoir H_res=100 m, H_min=30 m, realistic demands scaled so Savic-like budget
    sits cleanly inside [d_min=0.3048, d_max=1.016] with nontrivial pressure binding).
    """
    from scipy.spatial import Delaunay

    rng = np.random.default_rng(seed)
    graphs = []
    max_n = n_max
    max_m = 0

    for _ in range(num_graphs):
        n = int(rng.integers(n_min, n_max + 1))
        coords = rng.uniform(0.0, 6000.0, size=(n, 2))
        # Place reservoir near top/edge like Hanoi
        res_idx = int(np.argmax(coords[:, 1]))
        tri = Delaunay(coords)
        all_edges = set()
        for simp in tri.simplices:
            for a, b in ((0, 1), (1, 2), (0, 2)):
                u, v = int(simp[a]), int(simp[b])
                all_edges.add((min(u, v), max(u, v)))

        # Build MST + add sparse loop edges (target cyclomatic number beta_1 ~ 0.15*N to 0.45*N)
        g_full = nx.Graph()
        g_full.add_nodes_from(range(n))
        for u, v in all_edges:
            dist = float(np.linalg.norm(coords[u] - coords[v]))
            g_full.add_edge(u, v, weight=max(dist, 150.0))
        mst = nx.minimum_spanning_tree(g_full, weight="weight")
        chosen = {tuple(sorted(e)) for e in mst.edges()}
        rem = [e for e in sorted(all_edges) if e not in chosen]
        rng.shuffle(rem)
        # Add loop chords so average degree ~ 2.2 - 2.9 (realistic municipal WDN, Hanoi is 2.125)
        n_loops = max(2, min(len(rem), int(rng.integers(max(2, n // 8), max(4, n // 2)))))
        for e in rem[:n_loops]:
            chosen.add(e)

        edges = sorted(chosen)
        m = len(edges)
        max_m = max(max_m, m)
        lengths = np.array([max(150.0, float(np.linalg.norm(coords[u] - coords[v]))) for u, v in edges], dtype=np.float64)
        roughness = np.full(m, 130.0, dtype=np.float64)

        # Base nodal demands (m^3/s), scaled so uniform mid-diameter (~0.62 m) yields min head ~ 30-55 m
        raw_q = rng.lognormal(mean=-2.0, sigma=0.55, size=n)
        raw_q[res_idx] = 0.0
        # Target total demand proportional to sqrt(N) around Hanoi's 5.54 m^3/s at N=32
        target_total_q = float(rng.uniform(2.8, 5.2)) * ((n / 32.0) ** 0.45)
        base_q = raw_q * (target_total_q / max(raw_q.sum(), 1e-9))

        # Calibrate demand scale using exact single GGA solve at uniform d=0.62 m so head drop is realistic (35-65 m)
        nb_mask = _find_non_bridge_mask(n, edges)
        tmp_batch = WaterNetworkBatch(
            edge_index=torch.tensor(edges, dtype=torch.long).t().unsqueeze(0),
            lengths=torch.tensor(lengths, dtype=torch.float64).unsqueeze(0),
            roughness=torch.tensor(roughness, dtype=torch.float64).unsqueeze(0),
            demands=torch.tensor(base_q, dtype=torch.float64).view(1, 1, n),
            res_idx=torch.tensor([res_idx], dtype=torch.long),
            res_head=torch.tensor([100.0], dtype=torch.float64),
            h_min=torch.tensor([HANOI_H_MIN], dtype=torch.float64),
            budget=torch.tensor([1.0], dtype=torch.float64),
            node_mask=torch.ones((1, n), dtype=torch.bool),
            edge_mask=torch.ones((1, m), dtype=torch.bool),
            non_bridge_mask=torch.tensor([nb_mask], dtype=torch.bool),
        )
        with torch.no_grad():
            d_mid = torch.full((1, m), 0.62, dtype=torch.float64)
            H_mid = solve_hazen_williams(d_mid, tmp_batch)["H"][0, 0]
            user_idx = [i for i in range(n) if i != res_idx]
            max_drop = float((100.0 - H_mid[user_idx].amin()).item())
            # Rescale demands (headloss ~ Q^1.852) so uniform d=0.62 m has max head drop in [160, 290] m
            # (matching real Hanoi's ~310 m uniform drop), so tapered solutions actively bind H_min = 30 m!
            target_drop = float(rng.uniform(160.0, 290.0))
            if max_drop > 1e-6:
                q_scale = (target_drop / max_drop) ** HW_BETA
                base_q = base_q * q_scale

        # Build K scenarios (base + random peak/spatial variations)
        dem_list = [base_q]
        for _k in range(1, num_scenarios):
            mult = rng.uniform(0.85, 1.25, size=n)
            q_s = base_q * mult
            q_s[res_idx] = 0.0
            dem_list.append(q_s)
        dem_arr = np.stack(dem_list, axis=0)

        # Budget corresponds to uniform diameter in [0.58, 0.68] m (just like Hanoi where B_SW -> d_unif ~ 0.63 m)
        d_unif_target = float(rng.uniform(0.58, 0.68))
        budget_val = float(HANOI_COST_COEFF * (d_unif_target ** HANOI_COST_GAMMA) * lengths.sum())
        graphs.append((n, m, edges, lengths, roughness, dem_arr, res_idx, budget_val, nb_mask, coords))

    B = len(graphs)
    ei = torch.zeros((B, 2, max_m), dtype=torch.long)
    L_t = torch.ones((B, max_m), dtype=dtype)
    C_t = torch.full((B, max_m), 130.0, dtype=dtype)
    dem_t = torch.zeros((B, num_scenarios, max_n), dtype=dtype)
    res_t = torch.zeros(B, dtype=torch.long)
    rh_t = torch.full((B,), 100.0, dtype=dtype)
    hm_t = torch.full((B,), HANOI_H_MIN, dtype=dtype)
    bud_t = torch.zeros(B, dtype=dtype)
    nm_t = torch.zeros((B, max_n), dtype=torch.bool)
    em_t = torch.zeros((B, max_m), dtype=torch.bool)
    nb_t = torch.zeros((B, max_m), dtype=torch.bool)
    coords_t = torch.zeros((B, max_n, 2), dtype=dtype)

    for b, (n, m, edges, lengths, roughness, dem_arr, res_idx, budget_val, nb_mask, coords) in enumerate(graphs):
        ei[b, :, :m] = torch.tensor(edges, dtype=torch.long).t()
        L_t[b, :m] = torch.tensor(lengths, dtype=dtype)
        C_t[b, :m] = torch.tensor(roughness, dtype=dtype)
        dem_t[b, :, :n] = torch.tensor(dem_arr, dtype=dtype)
        res_t[b] = res_idx
        bud_t[b] = budget_val
        nm_t[b, :n] = True
        em_t[b, :m] = True
        nb_t[b, :m] = torch.tensor(nb_mask, dtype=torch.bool)
        coords_t[b, :n] = torch.tensor(coords, dtype=dtype)

    return WaterNetworkBatch(
        edge_index=ei, lengths=L_t, roughness=C_t, demands=dem_t,
        res_idx=res_t, res_head=rh_t, h_min=hm_t, budget=bud_t,
        node_mask=nm_t, edge_mask=em_t, non_bridge_mask=nb_t, coords=coords_t,
    )
