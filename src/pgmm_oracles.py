"""Same-task physical objectives in PGMM material-share coordinates."""

from collections.abc import Callable
from dataclasses import dataclass
import math

import torch
from torch import Tensor

from .datasets import GraphBatch
from .generalized_physarum import compute_transfer_impedance_quantities
from .hanoi_hydraulics import HANOI_COST_COEFF, HANOI_COST_GAMMA, WaterNetworkBatch, compute_hanoi_objective
from .hanoi_models import compute_nonlinear_forward_sensitivities
from .pgmm import ShareProjection
from .physics import compute_n_minus_1_dissipation, solve_kirchhoff


@dataclass(frozen=True)
class PGMMProblem:
    initial: Tensor
    project: ShareProjection
    value: Callable[[Tensor], float]
    gradient: Callable[[Tensor], Tensor]
    design: Callable[[Tensor], Tensor]
    work: dict[str, int]


def _coordinates(batch, cost_coeff, gamma):
    if batch.edge_mask.shape[0] != 1 or not math.isfinite(gamma) or gamma <= 0:
        raise ValueError("PGMM takes one graph with positive cost exponent")
    if not (torch.isfinite(batch.budget) & (batch.budget > 0)).all():
        raise ValueError("Material budget must be finite and positive")
    mask = batch.edge_mask[0]
    lengths = batch.lengths[0, mask].double()
    if not lengths.numel() or not (torch.isfinite(lengths) & (lengths > 0)).all():
        raise ValueError("Valid edges require positive lengths")
    weights = (cost_coeff * lengths) / batch.budget.double().reshape(-1)[0]

    def design(shares):
        d = (shares / weights).pow(1 / gamma)
        return torch.zeros_like(batch.lengths, dtype=torch.float64).masked_scatter(mask.unsqueeze(0), d)

    return mask, weights, design


def linear_pgmm_problem(
    batch: GraphBatch,
    *,
    gamma: float,
    lambda_fail: float,
    d_min: float,
    d_fail_ratio: float,
) -> PGMMProblem:
    if not 0 <= lambda_fail <= 1 or not d_min > 0 or not 0 < d_fail_ratio <= 1:
        raise ValueError("Invalid linear PGMM physical parameters")
    mask, weights, decode = _coordinates(batch, 1.0, gamma)
    m = mask.count_nonzero().item()
    lower = weights * d_min**gamma
    uniform = weights / weights.sum()
    cap = uniform * d_fail_ratio**gamma if lambda_fail else None
    project = ShareProjection(lower, failure_cap=cap)
    x0 = ShareProjection(lower)(uniform)
    initial = torch.cat((x0, torch.minimum(x0, cap))) if cap is not None else x0
    work = {"kirchhoff_rhs_solves": 0}
    graph = dict(lengths=batch.lengths, edge_index=batch.edge_index, demands=batch.demands,
                 node_mask=batch.node_mask, edge_mask=batch.edge_mask)

    def design(z):
        return decode(z[:m])

    def check(z):
        if not project.feasible(z):
            raise ValueError("PGMM submitted an infeasible linear objective point")

    @torch.no_grad()
    def value(z):
        check(z)
        d = design(z)
        sol = solve_kirchhoff(d, compute_resistance=cap is not None, **graph)
        work["kirchhoff_rhs_solves"] += 1
        nominal = sol["total_dissipation64"]
        if cap is None:
            return float(nominal[0])
        result = compute_n_minus_1_dissipation(
            d, sol=sol, budget=batch.budget, gamma=gamma, d_fail_ratio=d_fail_ratio,
            failed_conductance=decode(z[m:]), **graph,
        )
        work["kirchhoff_rhs_solves"] += result["fallback_count"]
        return float(((1 - lambda_fail) * nominal + lambda_fail * result["mean_n1"])[0])

    @torch.no_grad()
    def gradient(z):
        check(z)
        d = design(z)
        at = z[:m]
        if cap is None:
            sol = solve_kirchhoff(d, **graph)
            work["kirchhoff_rhs_solves"] += 1
            grad_d = -sol["dp64"][0, mask].square().mean(dim=-1) / batch.lengths[0, mask]
            return grad_d * d[0, mask] / (gamma * at)
        fd = decode(z[m:])
        info = compute_transfer_impedance_quantities(
            d, budget=batch.budget, gamma=gamma, lambda_fail=lambda_fail,
            d_fail_ratio=d_fail_ratio, failed_conductance=fd, compute_second_order=False, **graph,
        )
        work["kirchhoff_rhs_solves"] += 1 + int(info["direct_failure_solves"])
        gx = info["grad_D"][0, mask] * d[0, mask] / (gamma * at)
        gy = info["grad_failed_D"][0, mask] * fd[0, mask] / (gamma * z[m:])
        return torch.cat((gx, gy))

    return PGMMProblem(initial, project, value, gradient, design, work)


def hydraulic_pgmm_problem(
    batch: WaterNetworkBatch,
    *,
    d_min: float,
    d_max: float,
    lambda_fail: float,
    nom_head_weight: float,
    n1_head_weight: float,
    smooth_tau: float,
    d_fail_ratio: float,
    n1_h_min_offset: float,
) -> PGMMProblem:
    if not (0 <= lambda_fail <= 1 and d_max >= d_min > 1e-6 and smooth_tau > 0 and 0 < d_fail_ratio <= 1):
        raise ValueError("Invalid smooth hydraulic PGMM parameters")
    g = HANOI_COST_GAMMA
    mask, weights, decode = _coordinates(batch, HANOI_COST_COEFF, g)
    project = ShareProjection(weights * d_min**g, upper=weights * d_max**g)
    initial = project(weights / weights.sum())
    opts = dict(lambda_fail=lambda_fail, nom_head_weight=nom_head_weight, n1_head_weight=n1_head_weight,
                smooth_tau=smooth_tau, d_fail_ratio=d_fail_ratio, n1_h_min_offset=n1_h_min_offset)
    hydraulic_states = batch.num_scenarios * (
        1 + int((batch.non_bridge_mask & batch.edge_mask).sum()) if lambda_fail else 1
    )
    work = {"hydraulic_states": 0}

    def decode_checked(z):
        if not project.feasible(z):
            raise ValueError("PGMM submitted an infeasible hydraulic objective point")
        return decode(z)

    @torch.no_grad()
    def value(z):
        d = decode_checked(z)
        work["hydraulic_states"] += hydraulic_states
        return float(compute_hanoi_objective(d, batch, **opts)["total"][0])

    @torch.no_grad()
    def gradient(z):
        d = decode_checked(z)
        work["hydraulic_states"] += hydraulic_states
        info = compute_nonlinear_forward_sensitivities(d, batch, d_min=d_min, d_max=d_max, **opts)
        return info["grad_total_d"][0, mask] * d[0, mask] / (g * z)

    return PGMMProblem(initial, project, value, gradient, decode, work)
