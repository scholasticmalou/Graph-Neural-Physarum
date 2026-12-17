"""Exchange-Law GenFP: symmetric edge-to-edge exchange GNN and variational discrete operator.

Derived directly from the conservation-preserving pairwise exchange ODE:
    dx_i / dt = sum_j w_{ij}(x, g) * (g_i - g_j),    w_{ij} = w_{ji} > 0,

with two-channel scale-consistent exchange strength:
    w_{ij} = alpha_0 * x_i * x_j * exp(1[(i, j) in E_LG] * beta_{ij} * tanh(z_{ij})),
where:
  - alpha_0 > 0 is the global reference pool strength (recovers analytical Unit/Fixed §4.1
    identically when z_{ij} == 0);
  - E_LG is the line-graph adjacency of edges sharing a valid node;
  - beta_{ij} = log(1 + kappa * M / sqrt(deg_LG(i) * deg_LG(j))) preserves O(1) local-to-global
    exchange balance across arbitrary graph sizes M;
  - z_{ij} = MLP_pair(0.5*(h_i + h_j), |h_i - h_j|) is symmetric, orientation-invariant,
    permutation-invariant, and zero-initialized.

Discrete candidate solves the exact strictly-convex box-and-budget variational pairwise-flux QP:
    y* = argmin_{y in X_k} { -eta <g, y - x> + 0.5 (y - x)^T L_W^+ (y - x) }
       <=> y* = x + eta * L_W (g - phi*),   l <= y* <= u,   phi* in N_{[l, u]}(y*),
with exact budget conservation (1^T y* == 1), exact box feasibility, exact boundary release,
strict first-order descent whenever the exchange residual > 0, zero false equilibria across
disconnected local components, and exact fixed-active-set implicit VJP for end-to-end training.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn

from .genfp_factorized import _universal_dynamics_features
from .genfp_rollout import (
    Backtracking,
    GenFPRollout,
    StepTrace,
    VerifiedDesign,
    _passes_service,
    compute_initial_step_scale,
)
from .hanoi_hydraulics import HydraulicConvergenceError
from .material_coordinates import MaterialCoordinates
from .material_update import MaterialUpdateNumericsError
from .physics import InfeasibleFlowError


_BUDGET_ATOL = 1e-12
_KKT_ATOL = 1e-11
PARTICIPATION_NORM_MODES = ("unweighted", "x_lse_conserved")


@dataclass(frozen=True)
class ExchangeCandidate:
    shares: torch.Tensor
    phi: torch.Tensor
    free_mask: torch.Tensor
    box_active_mask: torch.Tensor
    kink_active_mask: torch.Tensor
    budget_residual: torch.Tensor
    box_violation: torch.Tensor


class LineGraphAdjacency:
    """Symmetric line-graph edge pairs (i < j) sharing at least one valid node."""

    def __init__(self, graph):
        edges, nodes, mask = graph.edge_index, graph.node_mask, graph.edge_mask
        if mask.shape[0] != 1:
            raise ValueError("LineGraphAdjacency operates on single graphs (batch_size == 1)")
        self.mask = mask
        device = mask.device
        valid_idx = torch.nonzero(mask[0], as_tuple=False).flatten()
        M = int(valid_idx.numel())
        self.num_valid = M
        if M == 0:
            raise ValueError("Graph must have at least one valid edge")
        ep = edges[0, :, valid_idx].T  # [M, 2]
        if ((ep < 0) | (ep >= nodes.shape[1])).any() or (ep[:, 0] == ep[:, 1]).any():
            raise ValueError("Invalid edge endpoints for line graph")
        if not nodes[0, ep].all():
            raise ValueError("Valid edge references invalid node")

        # Build deduplicated undirected line-graph pairs (i < j) in valid-edge local indices 0..M-1
        adj = torch.zeros((M, M), dtype=torch.bool, device=device)
        u, v = ep[:, 0], ep[:, 1]
        shared = (
            (u[:, None] == u[None, :])
            | (u[:, None] == v[None, :])
            | (v[:, None] == u[None, :])
            | (v[:, None] == v[None, :])
        )
        shared.fill_diagonal_(False)
        adj = shared
        pair_i, pair_j = torch.nonzero(torch.triu(adj, diagonal=1), as_tuple=True)
        self.pair_i = pair_i  # [P]
        self.pair_j = pair_j  # [P]
        self.adj_matrix = adj  # [M, M] bool
        deg = adj.sum(dim=-1).double()  # [M]
        self.deg_lg = deg
        if len(pair_i) > 0:
            c_ij = float(M) / (deg[pair_i].clamp_min(1.0) * deg[pair_j].clamp_min(1.0)).sqrt()
            self.scale_factor = c_ij.clamp_min(1.0)
        else:
            self.scale_factor = torch.empty(0, dtype=torch.float64, device=device)


def build_exchange_laplacian(W: torch.Tensor) -> torch.Tensor:
    """Build symmetric PSD graph Laplacian L_W = diag(W 1) - W with zero diagonal in W."""
    W_sym = 0.5 * (W + W.T)
    W_off = W_sym.clone()
    W_off.fill_diagonal_(0.0)
    return torch.diag(W_off.sum(dim=-1)) - W_off


def _prox_support_box(z: torch.Tensor, a: torch.Tensor, b: torch.Tensor, tau: float) -> torch.Tensor:
    """Exact proximal operator of tau * max(a * phi, b * phi) for a <= 0 <= b."""
    return (z - tau * b).clamp_min(0.0) + (z - tau * a).clamp_max(0.0)


@torch.no_grad()
def _solve_exchange_qp_1d(
    x: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    g: torch.Tensor,
    L_W: torch.Tensor,
    eta: float,
    *,
    allow_disconnected: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Solve y = x + eta L_W (g - phi), lo <= y <= hi, phi in N_{[lo, hi]}(y) in FP64."""
    M = x.shape[0]
    device = x.device
    g_c = g - g.mean()
    fixed = (hi - lo) <= 1e-15
    a = (lo - x).clamp_max(0.0)
    b = (hi - x).clamp_min(0.0)

    # Initial unconstrained step
    y0 = x + eta * (L_W @ g_c)
    in_L = (y0 <= lo) | fixed
    in_U = (y0 >= hi) & ~in_L

    def _check_kkt(y_c: torch.Tensor, phi_c: torch.Tensor, L_set: torch.Tensor, U_set: torch.Tensor) -> bool:
        F_set = ~(L_set | U_set)
        if F_set.any():
            if (y_c[F_set] < lo[F_set] - _KKT_ATOL).any() or (y_c[F_set] > hi[F_set] + _KKT_ATOL).any():
                return False
        L_mov = L_set & ~fixed
        U_mov = U_set & ~fixed
        if L_mov.any() and (phi_c[L_mov] > _KKT_ATOL).any():
            return False
        if U_mov.any() and (phi_c[U_mov] < -_KKT_ATOL).any():
            return False
        if abs(float(y_c.sum().item()) - 1.0) > _BUDGET_ATOL:
            return False
        return True

    def _solve_active_system(L_set: torch.Tensor, U_set: torch.Tensor):
        A_set = L_set | U_set
        F_set = ~A_set
        phi_c = torch.zeros(M, dtype=torch.float64, device=device)
        if not A_set.any():
            y_c = x + eta * (L_W @ g_c)
            return y_c, phi_c, True

        y_bound = torch.where(L_set, lo, hi)
        rhs_full = (x - y_bound) / eta + (L_W @ g_c)

        if F_set.any():
            idx_A = torch.nonzero(A_set, as_tuple=False).flatten()
            L_AA = L_W[idx_A][:, idx_A]
            rhs_A = rhs_full[idx_A]
            if allow_disconnected:
                # Use pseudo-inverse if L_W may have disconnected components
                phi_A = torch.linalg.pinv(L_AA, rcond=1e-12) @ rhs_A
            else:
                try:
                    phi_A = torch.linalg.solve(L_AA, rhs_A)
                except RuntimeError:
                    phi_A = torch.linalg.lstsq(L_AA, rhs_A.unsqueeze(-1)).solution.squeeze(-1)
            phi_c[idx_A] = phi_A
            y_c = x + eta * (L_W @ (g_c - phi_c))
            return y_c, phi_c, True

        # All edges active (F_set empty): solve grounded (M-1)x(M-1) system and find valid shift
        if M == 1:
            return y_bound.clone(), phi_c, True
        if abs(float(y_bound.sum().item()) - 1.0) > 1e-11:
            # All-bound assignment cannot satisfy budget; signal caller to release an edge
            return y_bound.clone(), phi_c, False
        L_sub = L_W[1:, 1:]
        rhs_sub = rhs_full[1:]
        if allow_disconnected:
            phi_sub = torch.linalg.pinv(L_sub, rcond=1e-12) @ rhs_sub
        else:
            try:
                phi_sub = torch.linalg.solve(L_sub, rhs_sub)
            except RuntimeError:
                phi_sub = torch.linalg.lstsq(L_sub, rhs_sub.unsqueeze(-1)).solution.squeeze(-1)
        phi_c[1:] = phi_sub
        L_mov = L_set & ~fixed
        U_mov = U_set & ~fixed
        max_L = float(phi_c[L_mov].max().item()) if L_mov.any() else -float("inf")
        min_U = float(phi_c[U_mov].min().item()) if U_mov.any() else float("inf")
        if math.isfinite(max_L) and math.isfinite(min_U):
            shift = -0.5 * (max_L + min_U)
        elif math.isfinite(max_L):
            shift = -max_L
        elif math.isfinite(min_U):
            shift = -min_U
        else:
            shift = 0.0
        phi_c = phi_c + shift
        y_c = x + eta * (L_W @ (g_c - phi_c))
        return y_c, phi_c, True

    visited = set()
    for _ in range(48):
        key = (tuple(in_L.tolist()), tuple(in_U.tolist()))
        if key in visited:
            break
        visited.add(key)

        y_c, phi_c, ok = _solve_active_system(in_L, in_U)
        if ok and _check_kkt(y_c, phi_c, in_L, in_U):
            y_out = y_c.clamp(min=lo, max=hi)
            box_out = in_L | in_U
            kink_out = torch.zeros_like(box_out)
            return y_out, phi_c, ~box_out, box_out, kink_out

        if not ok:
            # Release one movable edge in the direction that fixes budget sum
            diff_sum = float(torch.where(in_L, lo, hi).sum().item()) - 1.0
            if diff_sum > 0.0 and (in_U & ~fixed).any():
                idx = torch.nonzero(in_U & ~fixed, as_tuple=False).flatten()
                drop = idx[torch.argmin(g_c[idx])]
                in_U[drop] = False
            elif diff_sum < 0.0 and (in_L & ~fixed).any():
                idx = torch.nonzero(in_L & ~fixed, as_tuple=False).flatten()
                drop = idx[torch.argmax(g_c[idx])]
                in_L[drop] = False
            else:
                break
            continue

        F_set = ~(in_L | in_U)
        new_L = (in_L & ~(phi_c > 1e-13)) | (F_set & (y_c < lo - 1e-13)) | fixed
        new_U = ((in_U & ~(phi_c < -1e-13)) | (F_set & (y_c > hi + 1e-13))) & ~new_L
        if torch.equal(new_L, in_L) and torch.equal(new_U, in_U):
            break
        in_L, in_U = new_L, new_U

    # Guaranteed convex fallback: Accelerated Dual Proximal Gradient (FISTA) on phi
    # Minimize D(phi) = 0.5 * eta * (g - phi)^T L_W (g - phi) + sum_i max(a_i phi_i, b_i phi_i)
    eigs = torch.linalg.eigvalsh(L_W)
    lip = max(float(eta * eigs[-1].item()), 1e-12)
    tau = 1.0 / lip
    phi = torch.zeros(M, dtype=torch.float64, device=device)
    psi = phi.clone()
    t_fista = 1.0
    for it in range(1500):
        grad = -eta * (L_W @ (g_c - psi))
        phi_next = _prox_support_box(psi - tau * grad, a, b, tau)
        # Adaptive restart if momentum fights descent
        if float(((psi - phi_next) * (phi_next - phi)).sum().item()) > 0.0:
            t_next = 1.0
            psi = phi_next
        else:
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_fista * t_fista))
            psi = phi_next + ((t_fista - 1.0) / t_next) * (phi_next - phi)
        diff_phi = float((phi_next - phi).abs().max().item())
        phi = phi_next
        t_fista = t_next
        if it >= 20 and diff_phi <= 1e-14:
            break

    # Polish active set from FISTA dual solution
    y_f = x + eta * (L_W @ (g_c - phi))
    pol_L = ((phi < -1e-11) | (y_f <= lo + 1e-11)) | fixed
    pol_U = ((phi > 1e-11) | (y_f >= hi - 1e-11)) & ~pol_L
    y_p, phi_p, ok_p = _solve_active_system(pol_L, pol_U)
    if ok_p and _check_kkt(y_p, phi_p, pol_L, pol_U):
        box_p = pol_L | pol_U
        kink_p = torch.zeros_like(box_p)
        return y_p.clamp(min=lo, max=hi), phi_p, ~box_p, box_p, kink_p

    # Explicit KKT certification on FISTA fallback (never accept uncertified exhaustion)
    y_clamped = y_f.clamp(min=lo, max=hi)
    f_L = (y_clamped <= lo + 1e-11) | fixed
    f_U = (y_clamped >= hi - 1e-11) & ~f_L
    if not _check_kkt(y_clamped, phi, f_L, f_U):
        raise MaterialUpdateNumericsError(
            "Smooth exchange QP dual solver exhausted iterations without certifying KKT optimality"
        )
    box_f = f_L | f_U
    kink_f = torch.zeros_like(box_f)
    return y_clamped, phi, ~box_f, box_f, kink_f


def _prox_directional_box(
    z: torch.Tensor, g_r: torch.Tensor, g_l: torch.Tensor, a: torch.Tensor, b: torch.Tensor, tau: float,
) -> torch.Tensor:
    """Exact prox of tau * h*(-q) where h*( -q ) = sup_{a<=d<=b} (-q d + min(g_r d, g_l d)), a<=0<=b, g_l>=g_r."""
    clamped = torch.minimum(torch.maximum(z, g_r), g_l)
    return clamped + (z + tau * b - g_r).clamp_max(0.0) + (z + tau * a - g_l).clamp_min(0.0)


@torch.no_grad()
def _solve_exchange_qp_kink_1d(
    x: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    g_r: torch.Tensor,
    g_l: torch.Tensor,
    L_W: torch.Tensor,
    eta: float,
    *,
    allow_disconnected: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact directional pairwise-flux QP with one-sided benefits g_l >= g_r.

    Solves:
        min_{lo<=y<=hi, 1^T y = 1}  0.5/eta (y-x)^T L_W^+ (y-x) - sum_i min(g_r[i](y_i-x_i), g_l[i](y_i-x_i))
    via exact Fenchel dual:
        min_q  0.5*eta * q^T L_W q + sum_i h_i^*(-q_i),    y* = x + eta * L_W q*.
    Returns (y*, phi* = g_mid - q*, free_mask) where free_mask marks strictly interior non-kink-pinned edges.
    """
    M = x.shape[0]
    device = x.device
    fixed = (hi - lo) <= 1e-15
    a = (lo - x).clamp_max(0.0)
    b = (hi - x).clamp_min(0.0)
    g_mid = 0.5 * (g_r + g_l)
    has_kink = (g_l - g_r) > 1e-15

    def _check_directional_kkt(y_c: torch.Tensor, q_c: torch.Tensor) -> bool:
        if (y_c < lo - _KKT_ATOL).any() or (y_c > hi + _KKT_ATOL).any():
            return False
        if abs(float(y_c.sum().item()) - 1.0) > _BUDGET_ATOL:
            return False
        d = y_c - x
        mov = ~fixed
        inc = mov & (d > 1e-11)
        dec = mov & (d < -1e-11)
        pin_k = mov & ~inc & ~dec
        at_hi = mov & (y_c >= hi - 1e-11)
        at_lo = mov & (y_c <= lo + 1e-11)
        free_inc = inc & ~at_hi
        free_dec = dec & ~at_lo
        if free_inc.any() and (q_c[free_inc] - g_r[free_inc]).abs().max().item() > 1e-9:
            return False
        if free_dec.any() and (q_c[free_dec] - g_l[free_dec]).abs().max().item() > 1e-9:
            return False
        if at_hi.any() and (q_c[at_hi] > g_r[at_hi] + 1e-9).any():
            return False
        if at_lo.any() and (q_c[at_lo] < g_l[at_lo] - 1e-9).any():
            return False
        if pin_k.any():
            # At y_c == x_c (not at bounds), q_c must lie in [g_r, g_l]
            pin_int = pin_k & ~at_hi & ~at_lo
            if pin_int.any():
                if (q_c[pin_int] < g_r[pin_int] - 1e-9).any() or (q_c[pin_int] > g_l[pin_int] + 1e-9).any():
                    return False
        return True

    def _polish_regime(q_init: torch.Tensor):
        y_init = x + eta * (L_W @ q_init)
        d_init = y_init - x
        at_lo = fixed | (y_init <= lo + 1e-10) | (q_init > g_l + 1e-10)
        at_hi = (~at_lo) & ((y_init >= hi - 1e-10) | (q_init < g_r - 1e-10))
        at_kink = (~at_lo) & (~at_hi) & has_kink & (d_init.abs() <= 1e-10)
        A_set = at_lo | at_hi | at_kink
        F_set = ~A_set
        if not F_set.any():
            # All edges pinned at bounds/kinks -> verify if y_target == x + eta L_W q_init is valid
            y_t = torch.where(at_lo, lo, torch.where(at_hi, hi, x))
            if abs(float(y_t.sum().item()) - 1.0) > 1e-11:
                return y_init, q_init, False
            if M == 1:
                return y_t, q_init, True
            rhs = (y_t - x) / eta
            L_sub = L_W[1:, 1:]
            try:
                q_sub = torch.linalg.pinv(L_sub, rcond=1e-12) @ rhs[1:] if allow_disconnected else torch.linalg.solve(L_sub, rhs[1:])
            except RuntimeError:
                q_sub = torch.linalg.lstsq(L_sub, rhs[1:].unsqueeze(-1)).solution.squeeze(-1)
            q_p = torch.zeros(M, dtype=torch.float64, device=device)
            q_p[1:] = q_sub
            # Find constant shift c so q_p + c satisfies all interval/inequality constraints
            lo_c = -float("inf")
            hi_c = float("inf")
            if (at_lo & ~fixed).any():
                lo_c = max(lo_c, float((g_l[at_lo & ~fixed] - q_p[at_lo & ~fixed]).max().item()))
            if (at_hi & ~fixed).any():
                hi_c = min(hi_c, float((g_r[at_hi & ~fixed] - q_p[at_hi & ~fixed]).min().item()))
            if (at_kink & ~fixed).any():
                lo_c = max(lo_c, float((g_r[at_kink & ~fixed] - q_p[at_kink & ~fixed]).max().item()))
                hi_c = min(hi_c, float((g_l[at_kink & ~fixed] - q_p[at_kink & ~fixed]).min().item()))
            if lo_c <= hi_c + 1e-10:
                if math.isfinite(lo_c) and math.isfinite(hi_c):
                    shift = 0.5 * (lo_c + hi_c)
                elif math.isfinite(lo_c):
                    shift = lo_c
                elif math.isfinite(hi_c):
                    shift = hi_c
                else:
                    shift = 0.0
                q_p = q_p + shift
                y_p = x + eta * (L_W @ q_p)
                return y_p, q_p, _check_directional_kkt(y_p, q_p)
            return y_init, q_init, False

        q_F = torch.where(d_init[F_set] >= 0.0, g_r[F_set], g_l[F_set])
        q_p = torch.zeros(M, dtype=torch.float64, device=device)
        q_p[F_set] = q_F
        if A_set.any():
            y_A = torch.where(at_lo[A_set], lo[A_set], torch.where(at_hi[A_set], hi[A_set], x[A_set]))
            idx_A = torch.nonzero(A_set, as_tuple=False).flatten()
            idx_F = torch.nonzero(F_set, as_tuple=False).flatten()
            L_AA = L_W[idx_A][:, idx_A]
            L_AF = L_W[idx_A][:, idx_F]
            rhs_A = (y_A - x[A_set]) / eta - (L_AF @ q_F)
            try:
                q_A = torch.linalg.pinv(L_AA, rcond=1e-12) @ rhs_A if allow_disconnected else torch.linalg.solve(L_AA, rhs_A)
            except RuntimeError:
                q_A = torch.linalg.lstsq(L_AA, rhs_A.unsqueeze(-1)).solution.squeeze(-1)
            q_p[idx_A] = q_A
        y_p = x + eta * (L_W @ q_p)
        return y_p, q_p, _check_directional_kkt(y_p, q_p)

    # Accelerated Dual Proximal Gradient (FISTA with adaptive restart) on q
    eigs = torch.linalg.eigvalsh(L_W)
    lip = max(float(eta * eigs[-1].item()), 1e-12)
    tau = 1.0 / lip
    q = g_mid.clone()
    psi = q.clone()
    t_fista = 1.0
    for it in range(2500):
        grad = eta * (L_W @ psi)
        q_next = _prox_directional_box(psi - tau * grad, g_r, g_l, a, b, tau)
        if float(((psi - q_next) * (q_next - q)).sum().item()) > 0.0:
            t_next = 1.0
            psi = q_next
        else:
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_fista * t_fista))
            psi = q_next + ((t_fista - 1.0) / t_next) * (q_next - q)
        diff_q = float((q_next - q).abs().max().item())
        q = q_next
        t_fista = t_next
        if it >= 25 and diff_q <= 1e-14:
            break

    y_p, q_p, ok_p = _polish_regime(q)
    if ok_p:
        y_out = y_p.clamp(min=lo, max=hi)
        d_out = y_out - x
        box_out = fixed | (y_out <= lo + 1e-11) | (y_out >= hi - 1e-11)
        kink_out = (~box_out) & has_kink & (d_out.abs() <= 1e-11)
        free_out = ~(box_out | kink_out)
        return y_out, g_mid - q_p, free_out, box_out, kink_out

    y_f = (x + eta * (L_W @ q)).clamp(min=lo, max=hi)
    if not _check_directional_kkt(y_f, q):
        raise MaterialUpdateNumericsError(
            "Directional kink exchange QP dual solver exhausted iterations without certifying KKT optimality"
        )
    d_f = y_f - x
    box_f = fixed | (y_f <= lo + 1e-11) | (y_f >= hi - 1e-11)
    kink_f = (~box_f) & has_kink & (d_f.abs() <= 1e-11)
    free_f = ~(box_f | kink_f)
    return y_f, g_mid - q, free_f, box_f, kink_f


@torch.no_grad()
def material_exchange_step(
    chart: MaterialCoordinates,
    shares: torch.Tensor,
    share_benefit: torch.Tensor,
    W: torch.Tensor,
    *,
    eta: float,
    left_share_benefit: torch.Tensor | None = None,
    input_atol: float = 1e-10,
    allow_disconnected: bool = False,
) -> ExchangeCandidate:
    """Exact box-and-budget-preserving discrete pairwise-exchange candidate in FP64."""
    if not isinstance(eta, (int, float)) or isinstance(eta, bool) or not math.isfinite(eta) or eta <= 0.0:
        raise ValueError("Exchange step eta must be positive and finite")
    if chart.edge_mask.shape[0] != 1:
        raise ValueError("material_exchange_step operates on single graphs (batch_size == 1)")
    chart.require_feasible(shares, atol=input_atol)
    mask = chart.edge_mask[0]
    valid_idx = torch.nonzero(mask, as_tuple=False).flatten()
    M = int(valid_idx.numel())
    if W.shape != (M, M) or not torch.isfinite(W).all():
        raise ValueError(f"Expected finite ({M}, {M}) symmetric non-negative exchange matrix")
    if (W < -1e-15).any():
        raise ValueError("Exchange weights w_{ij} must be non-negative")

    x_v = shares[0].double()[valid_idx]
    lo_v = chart.lower[0].double()[valid_idx]
    hi_v = chart.upper.clamp_max(1.0)[0].double()[valid_idx]
    g_v = share_benefit[0].double()[valid_idx]
    g_l = None
    if left_share_benefit is not None:
        g_l = left_share_benefit[0].double()[valid_idx]
        if (g_l < g_v - 1e-12).any():
            raise ValueError("Left share benefit must be >= right share benefit")
        g_l = torch.maximum(g_l, g_v)

    L_W = build_exchange_laplacian(W.double().clamp_min(0.0))
    if g_l is not None and (g_l - g_v > 1e-15).any():
        y_v, phi_v, free_v, box_v, kink_v = _solve_exchange_qp_kink_1d(
            x_v, lo_v, hi_v, g_v, g_l, L_W, float(eta), allow_disconnected=allow_disconnected,
        )
    else:
        y_v, phi_v, free_v, box_v, kink_v = _solve_exchange_qp_1d(
            x_v, lo_v, hi_v, g_v, L_W, float(eta), allow_disconnected=allow_disconnected,
        )

    y_full = torch.zeros_like(shares.double())
    y_full[0, valid_idx] = y_v
    phi_full = torch.zeros_like(shares.double())
    phi_full[0, valid_idx] = phi_v
    free_full = torch.zeros_like(chart.edge_mask)
    free_full[0, valid_idx] = free_v
    box_full = torch.zeros_like(chart.edge_mask)
    box_full[0, valid_idx] = box_v
    kink_full = torch.zeros_like(chart.edge_mask)
    kink_full[0, valid_idx] = kink_v

    budget_res = y_full.sum(-1) - 1.0
    box_viol = torch.maximum(chart.lower - y_full, y_full - chart.upper.clamp_max(1.0)).clamp_min(0.0).amax(-1)
    if (
        not torch.isfinite(y_full).all()
        or (y_full[chart.edge_mask] <= 0.0).any()
        or (budget_res.abs() > _BUDGET_ATOL).any()
        or (box_viol > 1e-12).any()
    ):
        raise MaterialUpdateNumericsError(
            f"Exchange candidate failed verification (budget_res={budget_res.abs().max().item():.2e}, box_viol={box_viol.max().item():.2e})"
        )
    return ExchangeCandidate(y_full, phi_full, free_full, box_full, kink_full, budget_res, box_viol)


class _AcceptedExchangeGradient(torch.autograd.Function):
    """Exact fixed-active-set implicit VJP for y* = x + eta L_W (g - phi*), distinguishing F / B / K.

    On a stable active branch with A = B U K:
      - Box-active B:  y_B = bound_B (independent of x_B)
      - Kink-active K: y_K = x_K     (moves with x_K, cancelling dx_K from the A-block RHS)
    With u_tilde_F = u_F and u_tilde_A = -L_{AA}^{-1} L_{AF} u_F:
      - grad_W uses u_tilde on all edges,
      - grad_x is u_F on F, u_tilde_B on B, and u_K on K.
    """

    @staticmethod
    def forward(ctx, x_v, W, g_v, phi_v, y_v, free_v, box_v, kink_v, eta_scalar):
        ctx.save_for_backward(W, g_v, phi_v, free_v, box_v, kink_v)
        ctx.eta = float(eta_scalar)
        return y_v

    @staticmethod
    def backward(ctx, upstream):
        W, g_v, phi_v, free_v, box_v, kink_v = ctx.saved_tensors
        eta = ctx.eta
        M = W.shape[0]
        u = upstream.double()
        if not free_v.any():
            # All-kink-pinned (no box bounds): y == x locally (identity on budget tangent).
            # All-box-pinned: y == bound (zero state gradient).
            grad_x = torch.where(kink_v, u, torch.zeros_like(u))
            return grad_x.to(upstream.dtype), torch.zeros_like(W), None, None, None, None, None, None, None

        L_W = build_exchange_laplacian(W.detach().double())
        active_v = box_v | kink_v
        u_tilde = torch.zeros(M, dtype=torch.float64, device=W.device)
        u_F = u[free_v]
        u_tilde[free_v] = u_F
        if active_v.any():
            idx_A = torch.nonzero(active_v, as_tuple=False).flatten()
            idx_F = torch.nonzero(free_v, as_tuple=False).flatten()
            L_AA = L_W[idx_A][:, idx_A]
            L_AF = L_W[idx_A][:, idx_F]
            try:
                u_A = -torch.linalg.solve(L_AA, L_AF @ u_F)
            except RuntimeError:
                u_A = -torch.linalg.lstsq(L_AA, (L_AF @ u_F).unsqueeze(-1)).solution.squeeze(-1)
            u_tilde[idx_A] = u_A

        grad_x = u_tilde.clone()
        if kink_v.any():
            grad_x[kink_v] = u[kink_v]

        # dL/dW_{ij}: since L_W(h)_i = sum_j W_{ij} (h_i - h_j) with W symmetric,
        # u_tilde^T dL h = 0.5 * sum_{i,j} dW_{ij} (u_tilde_i - u_tilde_j)(h_i - h_j)
        h = g_v.double() - phi_v.double()
        du = u_tilde[:, None] - u_tilde[None, :]
        dh = h[:, None] - h[None, :]
        grad_W = 0.5 * eta * (du * dh)
        grad_W.fill_diagonal_(0.0)
        return grad_x.to(upstream.dtype), grad_W.to(W.dtype), None, None, None, None, None, None, None


def attach_exchange_gradient(
    chart: MaterialCoordinates,
    shares: torch.Tensor,
    W: torch.Tensor,
    candidate: ExchangeCandidate,
    share_benefit: torch.Tensor,
    *,
    eta: float,
    left_share_benefit: torch.Tensor | None = None,
) -> torch.Tensor:
    """Attach exact fixed-active-set implicit VJP to a verified exchange candidate."""
    mask = chart.edge_mask[0]
    valid_idx = torch.nonzero(mask, as_tuple=False).flatten()
    x_v = shares[0].double()[valid_idx]
    g_v = share_benefit[0].double()[valid_idx]
    if left_share_benefit is not None:
        g_v = 0.5 * (g_v + left_share_benefit[0].double()[valid_idx])
    phi_v = candidate.phi[0].double()[valid_idx]
    y_v = candidate.shares[0].double()[valid_idx]
    free_v = candidate.free_mask[0][valid_idx]
    box_v = candidate.box_active_mask[0][valid_idx]
    kink_v = candidate.kink_active_mask[0][valid_idx]
    y_grad_v = _AcceptedExchangeGradient.apply(
        x_v, W.double(), g_v, phi_v, y_v, free_v, box_v, kink_v, float(eta),
    )
    out = torch.zeros_like(shares.double())
    out[0, valid_idx] = y_grad_v
    return out


class ExchangeStrengthGNN(nn.Module):
    """Symmetric edge-to-edge exchange GNN: global reference pool + learned local line-graph exchange.

    Zero-initialized pair readout guarantees exact analytical global-pool exchange recovery:
        w_{ij} == alpha_0 * x_i * x_j   =>   dx_i/dt == alpha_0 * x_i * (g_i - nu_x).
    """

    def __init__(
        self,
        width: int = 32,
        *,
        alpha_0: float = 1.0,
        kappa: float = 2.0,
        use_node_participation: bool = False,
        node_log_bound: float = 0.5,
        max_local_log: float | None = None,
        participation_norm: str = "unweighted",
    ):
        super().__init__()
        if not math.isfinite(alpha_0) or alpha_0 <= 0.0:
            raise ValueError("Global reference strength alpha_0 must be positive")
        if not math.isfinite(kappa) or kappa <= 0.0:
            raise ValueError("Local exchange scale kappa must be positive")
        if participation_norm not in PARTICIPATION_NORM_MODES:
            raise ValueError(f"Unsupported participation_norm '{participation_norm}'; expected one of {PARTICIPATION_NORM_MODES}")
        self.width = int(width)
        self.alpha_0 = float(alpha_0)
        self.kappa = float(kappa)
        self.use_node_participation = bool(use_node_participation)
        self.node_log_bound = float(node_log_bound)
        self.max_local_log = None if max_local_log is None else float(max_local_log)
        self.participation_norm = str(participation_norm)
        self.edge_encoder = nn.Sequential(
            nn.Linear(7, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
        )
        if self.use_node_participation:
            self.part_head = nn.Linear(width, 1)
            nn.init.zeros_(self.part_head.weight)
            nn.init.zeros_(self.part_head.bias)
        else:
            self.part_head = None
        # Symmetric pair readout on [0.5*(h_i + h_j), |h_i - h_j|]
        self.pair_head = nn.Sequential(
            nn.Linear(2 * width, width),
            nn.SiLU(),
            nn.Linear(width, 1),
        )
        nn.init.zeros_(self.pair_head[-1].weight)
        nn.init.zeros_(self.pair_head[-1].bias)

    def forward(self, *args, **kwargs):
        raise RuntimeError("Bind ExchangeStrengthGNN to a graph before rollout")

    def exchange_matrix(
        self,
        chart: MaterialCoordinates,
        shares: torch.Tensor,
        feats: torch.Tensor,
        line_graph: LineGraphAdjacency,
        *,
        log_var_sink: list | None = None,
    ) -> torch.Tensor:
        mask = chart.edge_mask[0]
        valid_idx = torch.nonzero(mask, as_tuple=False).flatten()
        x_v = shares[0].detach().double()[valid_idx]
        W_ref = self.alpha_0 * (x_v[:, None] * x_v[None, :])
        W_ref.fill_diagonal_(0.0)

        param = self.edge_encoder[0].weight
        obs = feats[0, valid_idx].to(param)
        h = self.edge_encoder(obs)

        if self.part_head is not None:
            raw_s = self.part_head(h).flatten().double()
            s_c = self.node_log_bound * (raw_s - raw_s.mean()).tanh()
            s_c = s_c - s_c.mean()
            if self.participation_norm == "x_lse_conserved":
                # Material-share-weighted participation normalization: sum_i x_i exp(s_i) == 1 identically.
                # Regularization strictly remains on pre-shift centered score s_c (never adding +(log Z)^2).
                log_z = torch.logsumexp(x_v.clamp_min(1e-30).log() + s_c, dim=0)
                s = s_c - log_z
            else:
                s = s_c
            part_mult = (s[:, None] + s[None, :]).exp()
            W_base = W_ref * part_mult
            W_base.fill_diagonal_(0.0)
            if log_var_sink is not None:
                log_var_sink.append(s_c.square().mean())
        else:
            W_base = W_ref

        if len(line_graph.pair_i) == 0:
            return W_base

        hi, hj = h[line_graph.pair_i], h[line_graph.pair_j]
        pair_in = torch.cat((0.5 * (hi + hj), (hi - hj).abs()), dim=-1)
        z_ij = self.pair_head(pair_in).flatten().double()
        beta_ij = (1.0 + self.kappa * line_graph.scale_factor).log()
        if self.max_local_log is not None:
            beta_ij = beta_ij.clamp_max(self.max_local_log)
        log_mult = beta_ij * z_ij.tanh()
        if log_var_sink is not None:
            log_var_sink.append(log_mult.square().mean())
        mult = log_mult.exp()

        W = W_base.clone()
        pi, pj = line_graph.pair_i, line_graph.pair_j
        w_loc = W_base[pi, pj] * mult
        W[pi, pj] = w_loc
        W[pj, pi] = w_loc
        return W

    def bind_rollout(self, graph, *, log_var_sink: list | None = None):
        line_graph = LineGraphAdjacency(graph)
        state = None

        def compute_W(chart, shares, feedback):
            nonlocal state
            if state is None and not torch.equal(chart.edge_mask, line_graph.mask):
                raise ValueError("Line graph and material edge masks differ")
            feats, state = _universal_dynamics_features(chart, shares, feedback, state)
            return self.exchange_matrix(chart, shares, feats, line_graph, log_var_sink=log_var_sink)

        return compute_W


def run_exchange_genfp(
    adapter,
    batch,
    initial: torch.Tensor,
    *,
    steps: int = 15,
    exchange_policy=None,
    alpha_0: float = 1.0,
    backtracking: Backtracking = Backtracking(),
    service_tol_m: float = 0.0,
    warm_start: bool = False,
    step_scale_mode: str = "span",
) -> GenFPRollout:
    """Same-budget verified rollout using the exact variational pairwise-exchange operator."""
    if batch.batch_size != 1:
        raise ValueError("Run each graph with its own line search and budget")
    chart = adapter.coordinates(batch)
    material_atol = 1e-10 if chart.lengths.dtype == torch.float64 else 1e-6
    initial_state = VerifiedDesign(initial, adapter.evaluate_for_update(initial.detach(), batch, material_atol=material_atol))
    current = initial_state
    best = current if _passes_service(current.feedback, service_tol_m) else None
    trace = []
    start_level = 0
    mask = chart.edge_mask[0]
    valid_idx = torch.nonzero(mask, as_tuple=False).flatten()

    for _ in range(steps):
        base = current.feedback
        g, left = base.share_benefit, base.left_share_benefit
        eta0 = compute_initial_step_scale(
            chart, current.shares.detach(), g, left,
            initial_scale=backtracking.initial_scale, mode=step_scale_mode,
        )

        if exchange_policy is None:
            x_v = current.shares.detach()[0].double()[valid_idx]
            W = alpha_0 * (x_v[:, None] * x_v[None, :])
            W.fill_diagonal_(0.0)
        else:
            W = exchange_policy(chart, current.shares.detach(), base)

        failures, status = 0, "exhausted"
        for i in range(start_level, backtracking.max_trials):
            eta = eta0 * backtracking.shrink**i
            try:
                cand = material_exchange_step(
                    chart, current.shares.detach(), g, W.detach(),
                    left_share_benefit=left, eta=eta, input_atol=material_atol,
                )
                y = cand.shares
                if (y - current.shares.detach()).abs().max().item() <= 2e-12:
                    status = "stationary"
                    break
                evaluated = adapter.evaluate_for_update(y, batch, material_atol=material_atol)
            except (InfeasibleFlowError, HydraulicConvergenceError, MaterialUpdateNumericsError):
                failures += 1
                continue
            candidate_design = VerifiedDesign(y, evaluated)
            delta = chart.to_shares(evaluated.native_design) - chart.to_shares(base.native_design)
            gain = base.directional_gain(delta).item()
            old, new = base.objective.item(), evaluated.objective.item()
            accepted = gain > 0.0 and new < old and new <= old - backtracking.armijo * gain
            if accepted and torch.is_grad_enabled() and (W.requires_grad or current.shares.requires_grad):
                y_g = attach_exchange_gradient(
                    chart, current.shares, W, cand, g, eta=eta, left_share_benefit=left,
                )
                candidate_design = VerifiedDesign(y_g, evaluated)
            if _passes_service(evaluated, service_tol_m) and (
                best is None or evaluated.objective.item() < best.feedback.objective.item()
            ):
                best = candidate_design
            if accepted:
                current = candidate_design
                status = "accepted"
                break
        trace.append(StepTrace(status, i + 1 - start_level, failures, eta, current.feedback.objective.item()))
        if status != "accepted":
            break
        if warm_start:
            start_level = max(0, i - 1)
    return GenFPRollout(initial_state, current, best, tuple(trace))
