"""Faithful PyTorch port of PiNet (ICLR 2026 Oral, antonioterpin/pinet) for graph transport design.

Upstream reference:
- Repository: https://github.com/antonioterpin/pinet (Apache 2.0)
- Pinned commit: f258b3d5e1b2f3732eea2d198627693b5c2ca22b
- Core forward algorithm: Douglas-Rachford / ADMM operator splitting from
  `src/pinet/solver/admm.py` with author defaults `sigma = 1.0`, `omega = 1.7`.
- Core backward algorithm: Implicit Function Theorem (IFT) custom VJP from
  `src/pinet/project.py::_project_general_bwd` solving `(I - J_F^T) w = J_{P_eq}^T g`
  via BiCGSTAB (or fixed-point iteration).

Constraint geometry:
  X(G) = { x in R^E : sum_{e in mask} x_e = 1, lower_e <= x_e <= upper_e, x_{~mask} = 0 }.
For linear networks this is the exact full feasible set.
For water networks, X(G) is the exact convex material polytope; nonconvex Hazen-Williams
pressure inequalities H_i(x) >= H_i^min cannot be orthogonally projected by convex PiNet
and are supervised end-to-end through the differentiable hydraulic objective.
"""

from __future__ import annotations

import torch
from torch import nn

from src.material_coordinates import MaterialCoordinates
from src.neural_physarum_v2 import _EdgeNodeLayer, _mlp, uniform_native_shares
from src.physical_observables import (
    NODE_DIM, PERTURB_DIM, PRESSURE_DIM, STATE_DIM, hydraulic_batch, observe, prepare_topology,
)

PINET_UPSTREAM_REPO = "https://github.com/antonioterpin/pinet"
PINET_UPSTREAM_COMMIT = "f258b3d5e1b2f3732eea2d198627693b5c2ca22b"
PINET_DEFAULT_SIGMA = 1.0
PINET_DEFAULT_OMEGA = 1.7
PINET_DEFAULT_MAX_ITER = 400
PINET_DEFAULT_TOL = 1e-12
PINET_DEFAULT_BWD_ITERS = 60


def _proj_eq_hyperplane(s: torch.Tensor, mask: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    """Orthogonal projection onto {x : sum_{e in mask} x_e = 1, x_{~mask} = 0}."""
    s_masked = torch.where(mask, s, 0.0)
    excess = (s_masked.sum(dim=-1, keepdim=True) - 1.0) / count
    return torch.where(mask, s_masked - excess, 0.0)


def _proj_eq_linear(u: torch.Tensor, mask: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    """Linearized orthogonal projection onto {v : sum_{e in mask} v_e = 0, v_{~mask} = 0}."""
    u_masked = torch.where(mask, u, 0.0)
    mean = u_masked.sum(dim=-1, keepdim=True) / count
    return torch.where(mask, u_masked - mean, 0.0)


def _proj_box(v: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Orthogonal projection onto [lower, upper] on active edges."""
    return torch.where(mask, v.clamp(min=lower, max=upper), 0.0)


def _constraint_violation(x: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    eq_err = (torch.where(mask, x, 0.0).sum(dim=-1) - 1.0).abs()
    lo_err = torch.where(mask, (lower - x).clamp_min(0.0), 0.0).amax(dim=-1)
    hi_err = torch.where(mask, (x - upper).clamp_min(0.0), 0.0).amax(dim=-1)
    return torch.maximum(eq_err, torch.maximum(lo_err, hi_err))


def _batched_bicgstab(matvec, rhs: torch.Tensor, mask: torch.Tensor, max_iter: int = 60, tol: float = 1e-12) -> torch.Tensor:
    """Batched BiCGSTAB matching `jax.scipy.sparse.linalg.bicgstab` in PiNet's IFT backward."""
    b = torch.where(mask, rhs, 0.0)
    x = torch.zeros_like(b)
    r = b.clone()
    r_hat = r.clone()
    b_norm = b.norm(dim=-1, keepdim=True).clamp_min(1e-30)
    if (r.norm(dim=-1, keepdim=True) <= tol * b_norm).all():
        return x

    rho_prev = torch.ones((b.size(0), 1), dtype=b.dtype, device=b.device)
    alpha = torch.ones_like(rho_prev)
    omega = torch.ones_like(rho_prev)
    v = torch.zeros_like(b)
    p = torch.zeros_like(b)

    for _ in range(max_iter):
        rho = (r_hat * r).sum(dim=-1, keepdim=True)
        active = (r.norm(dim=-1, keepdim=True) > tol * b_norm) & (rho.abs() > 1e-30)
        if not active.any():
            break
        safe_denom = torch.where((rho_prev * omega).abs() > 1e-30, rho_prev * omega, torch.ones_like(rho_prev))
        beta = (rho / safe_denom) * alpha
        p = torch.where(active, r + beta * (p - omega * v), p)
        v = torch.where(active, matvec(p), v)
        rv = (r_hat * v).sum(dim=-1, keepdim=True)
        safe_rv = torch.where(rv.abs() > 1e-30, rv, torch.ones_like(rv))
        alpha_new = torch.where(active & (rv.abs() > 1e-30), rho / safe_rv, torch.zeros_like(alpha))
        s = r - alpha_new * v
        s_done = s.norm(dim=-1, keepdim=True) <= tol * b_norm
        x = torch.where(active & s_done, x + alpha_new * p, x)
        cont = active & ~s_done
        if not cont.any():
            break
        t = matvec(s)
        tt = (t * t).sum(dim=-1, keepdim=True)
        ts = (t * s).sum(dim=-1, keepdim=True)
        safe_tt = torch.where(tt > 1e-30, tt, torch.ones_like(tt))
        omega_new = torch.where(cont & (tt > 1e-30), ts / safe_tt, torch.zeros_like(omega))
        x = torch.where(cont, x + alpha_new * p + omega_new * s, x)
        r = torch.where(cont, s - omega_new * t, torch.where(active & s_done, s, r))
        rho_prev = torch.where(cont, rho, rho_prev)
        alpha = torch.where(cont, alpha_new, alpha)
        omega = torch.where(cont, omega_new, omega)
    return torch.where(mask, x, 0.0)


class _PiNetADMMFunction(torch.autograd.Function):
    """Douglas-Rachford / ADMM projection with exact PiNet IFT custom backward."""

    @staticmethod
    def forward(
        ctx,
        y_raw: torch.Tensor,
        lower: torch.Tensor,
        upper: torch.Tensor,
        mask: torch.Tensor,
        sigma: float,
        omega: float,
        max_iter: int,
        tol: float,
        bwd_iters: int,
        stats_box: list | None,
        require_fixed_point: bool,
    ) -> torch.Tensor:
        y = torch.where(mask, y_raw.double(), 0.0)
        lo = torch.where(mask, lower.double(), 0.0)
        hi = torch.where(mask, upper.double().clamp_max(1.0), 0.0)
        count = mask.sum(dim=-1, keepdim=True).to(y.dtype).clamp_min(1.0)

        # Initialize s_0 = 0 (exact match to pinet.solver.admm.initialize)
        s = torch.zeros_like(y)
        denom = 1.0 + 2.0 * sigma
        iters_done = 0
        for it in range(1, max_iter + 1):
            z = _proj_eq_hyperplane(s, mask, count)
            reflect = 2.0 * z - s
            tobox = (2.0 * sigma * y + reflect) / denom
            t = _proj_box(tobox, lo, hi, mask)
            s = s + omega * (t - z)
            iters_done = it
            if it % 5 == 0 or it == max_iter:
                x_cand = _proj_eq_hyperplane(s, mask, count)
                # A feasible equality iterate need not yet be the nearest point.
                feasible = (_constraint_violation(x_cand, lo, hi, mask) <= tol).all()
                if feasible and (not require_fixed_point or (t - z).abs().max() <= tol):
                    break

        z_final = _proj_eq_hyperplane(s, mask, count)
        # Final KKT guard if max_iter was tight on extreme inputs: continue up to 2000 steps
        if (_constraint_violation(z_final, lo, hi, mask) > tol).any() or (
            require_fixed_point and (t - z).abs().max() > tol
        ):
            for it in range(iters_done + 1, max(max_iter, 2000) + 1):
                z = _proj_eq_hyperplane(s, mask, count)
                reflect = 2.0 * z - s
                tobox = (2.0 * sigma * y + reflect) / denom
                t = _proj_box(tobox, lo, hi, mask)
                s = s + omega * (t - z)
                iters_done = it
                if it % 10 == 0:
                    z_final = _proj_eq_hyperplane(s, mask, count)
                    feasible = (_constraint_violation(z_final, lo, hi, mask) <= tol).all()
                    if feasible and (not require_fixed_point or (t - z).abs().max() <= tol):
                        break
            z_final = _proj_eq_hyperplane(s, mask, count)

        if stats_box is not None:
            stats_box.append(iters_done)

        # Active interior indicator at converged state s_k for exact IFT backward
        reflect_star = 2.0 * z_final - s
        v_star = (2.0 * sigma * y + reflect_star) / denom
        free = mask & (v_star > lo) & (v_star < hi)

        ctx.save_for_backward(mask, free, count)
        ctx.sigma = sigma
        ctx.omega = omega
        ctx.bwd_iters = bwd_iters
        return z_final.to(y_raw.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        mask, free, count = ctx.saved_tensors
        sigma = ctx.sigma
        omega = ctx.omega
        bwd_iters = ctx.bwd_iters
        g = torch.where(mask, grad_output.double(), 0.0)

        # RHS: J_{P_eq}^T g (eq. 6 in PiNet)
        rhs = _proj_eq_linear(g, mask, count)
        free_f = free.to(g.dtype)
        inv_denom = 1.0 / (1.0 + 2.0 * sigma)

        # Linear operator A(w) = (I - J_F(s*)^T) w matching pinet/src/pinet/project.py::_project_general_bwd
        def matvec(w: torch.Tensor) -> torch.Tensor:
            aw = free_f * w
            p_w = _proj_eq_linear(w, mask, count)
            p_aw = _proj_eq_linear(aw, mask, count)
            return omega * (p_w - inv_denom * (2.0 * p_aw - aw))

        w = _batched_bicgstab(matvec, rhs, mask, max_iter=bwd_iters, tol=1e-12)
        # J_{F, y_raw}^T w = (2 * sigma * omega / (1 + 2 * sigma)) * (free * w)
        grad_y = (2.0 * sigma * omega * inv_denom) * (free_f * w)
        return (grad_y.to(grad_output.dtype),) + (None,) * (len(ctx.needs_input_grad) - 1)


def pinet_project(
    y_raw: torch.Tensor,
    chart: MaterialCoordinates,
    *,
    sigma: float = PINET_DEFAULT_SIGMA,
    omega: float = PINET_DEFAULT_OMEGA,
    max_iter: int = PINET_DEFAULT_MAX_ITER,
    tol: float = PINET_DEFAULT_TOL,
    bwd_iters: int = PINET_DEFAULT_BWD_ITERS,
    stats_box: list | None = None,
    require_fixed_point: bool = False,
) -> torch.Tensor:
    """Project unconstrained predictions onto the convex material polytope X(G) via PiNet ADMM."""
    return _PiNetADMMFunction.apply(
        y_raw, chart.lower, chart.upper, chart.edge_mask, sigma, omega, max_iter, tol, bwd_iters,
        stats_box, require_fixed_point
    )


class GraphPiNet(nn.Module):
    """One-shot variable-size GNN + PiNet convex orthogonal projection layer.

    Uses the exact same width-32 2-hop masked GNN backbone and initial public bounded
    physical observations as FSNet (graph-adapted) for strictly matched parameter and
    information comparisons.
    """

    def __init__(self, *, water: bool, width: int = 32):
        super().__init__()
        self.water = water
        node_in = NODE_DIM + (PRESSURE_DIM if water else 0)
        self.edge = _mlp(STATE_DIM + PERTURB_DIM, width, width)
        self.node = _mlp(node_in, width, width)
        self.layers = nn.ModuleList(_EdgeNodeLayer(width) for _ in range(2))
        self.output = nn.Linear(width, 1)
        nn.init.normal_(self.output.weight, std=1e-3)
        nn.init.zeros_(self.output.bias)

    def predict_raw(
        self,
        graph,
        chart: MaterialCoordinates,
        *,
        emergency_offset: float = 10.0,
        topology=None,
        clean=None,
        uncapped: bool = False,
    ) -> torch.Tensor:
        if topology is None:
            topology = prepare_topology(graph)
        batch_obs = graph
        if self.water:
            if clean is None:
                clean = hydraulic_batch(graph, topology)
            batch_obs = clean
        initial = uniform_native_shares(chart)
        with torch.no_grad():
            if self.water:
                obs = observe(
                    initial, chart, batch_obs, topology, perturb=True,
                    encoding="bounded", pressure="tangent", emergency_offset=emergency_offset,
                )
            else:
                obs = observe(
                    initial, chart, batch_obs, topology, perturb=True,
                    encoding="bounded", pressure="legacy",
                )
        edge = torch.where(topology.edge_mask[..., None], self.edge(obs.edge), 0.0)
        node = torch.where(topology.node_mask[..., None], self.node(obs.node), 0.0)
        for layer in self.layers:
            edge, node = layer(edge, node, topology)
        # Scale raw offset relative to characteristic share 1/|E| so variable-size graphs
        # stay well-conditioned in Euclidean projection coordinates.
        active_count = topology.edge_mask.sum(dim=-1, keepdim=True).to(initial.dtype).clamp_min(1.0)
        score = self.output(edge).squeeze(-1)
        delta = (2.0 / active_count) * (score if uncapped else score.tanh())
        return torch.where(topology.edge_mask, initial + delta, 0.0)

    def forward(
        self,
        graph,
        chart: MaterialCoordinates,
        *,
        emergency_offset: float = 10.0,
        topology=None,
        clean=None,
        stats_box: list | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        y_raw = self.predict_raw(
            graph, chart, emergency_offset=emergency_offset, topology=topology, clean=clean
        )
        shares = pinet_project(y_raw, chart, stats_box=stats_box)
        return y_raw, shares
