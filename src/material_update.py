"""Shared forward solve for the box-constrained entropic GenFP candidate."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real

import torch

from .material_coordinates import MaterialCoordinates


_BUDGET_ATOL = 1e-13
_MAX_INPUT_ATOL = 1e-6
_SUM_ROUNDOFF = 8 * torch.finfo(torch.float64).eps


class MaterialUpdateNumericsError(ArithmeticError):
    """The candidate could not be certified at the requested numeric scale."""


@dataclass(frozen=True)
class MaterialCandidate:
    shares: torch.Tensor
    budget_residual: torch.Tensor
    box_violation: torch.Tensor


def _edge_field(chart: MaterialCoordinates, field: torch.Tensor, name: str, *, positive: bool = False) -> torch.Tensor:
    mask = chart.edge_mask
    if field.shape != mask.shape or field.device != mask.device or not field.is_floating_point():
        raise ValueError(f"Expected a floating {name} for each edge on the chart device")
    valid = field[mask]
    if not torch.isfinite(valid).all() or (positive and (valid <= 0).any()):
        raise ValueError(f"Expected finite {'positive ' if positive else ''}{name} on each valid edge")
    return torch.where(mask, field.double(), 1.0 if positive else 0.0)


@torch.no_grad()
def material_mirror_step(
    chart: MaterialCoordinates,
    shares: torch.Tensor,
    share_benefit: torch.Tensor,
    *,
    eta: float,
    response: torch.Tensor | None = None,
    left_share_benefit: torch.Tensor | None = None,
    input_atol: float = 1e-10,
) -> MaterialCandidate:
    """Minimize weighted KL minus eta times the linearized material benefit.

    Unit response is the default; supplied positive responses use the same
    subproblem. This FP64 forward solve produces a candidate, not an accepted
    physical design, and rejects autograd inputs until a backward rule exists.
    """
    if not isinstance(eta, Real) or isinstance(eta, bool) or not math.isfinite(eta) or eta <= 0:
        raise ValueError("Material step eta must be positive and finite")
    if not math.isfinite(input_atol) or not 0 <= input_atol <= _MAX_INPUT_ATOL:
        raise ValueError(f"Material input tolerance must be in [0, {_MAX_INPUT_ATOL:g}]")
    if any(t is not None and t.requires_grad for t in (
        shares, share_benefit, response, left_share_benefit, chart.lower, chart.upper,
    )):
        raise ValueError("Material step is forward only")
    chart.require_feasible(shares, atol=input_atol)
    g = _edge_field(chart, share_benefit, "share benefit")
    g_left = g if left_share_benefit is None else _edge_field(chart, left_share_benefit, "left share benefit")
    if (g_left < g).any():
        raise ValueError("Left benefit must be at least the right benefit for a convex directional model")
    s = torch.ones_like(g) if response is None else _edge_field(chart, response, "response", positive=True)
    mask = chart.edge_mask
    lower, upper = chart.lower, chart.upper.clamp_max(1.0)
    min_mass, max_mass = lower.sum(-1, keepdim=True), upper.sum(-1, keepdim=True)
    if (
        not torch.isfinite(lower).all() or not torch.isfinite(upper).all()
        or (lower > upper + _SUM_ROUNDOFF).any()
        or (min_mass > 1 + _SUM_ROUNDOFF).any() or (max_mass < 1 - _SUM_ROUNDOFF).any()
    ):
        raise ValueError("Material box is empty at the required budget precision")

    # For singleton feasible sets the multiplier need not be unique.
    at_lower, at_upper = min_mass >= 1.0, max_mass <= 1.0
    candidate = torch.where(at_upper & ~at_lower, upper, lower)
    pending = ~(at_lower | at_upper)
    if pending.any():
        active = mask & pending & (upper > lower)
        g_min = g.masked_fill(~active, torch.inf).amin(-1, keepdim=True)
        g_max = g_left.masked_fill(~active, -torch.inf).amax(-1, keepdim=True)
        reference = torch.where(pending, g_min * 0.5 + g_max * 0.5, 0.0)
        scaled = torch.where(active, (g - reference) * eta, 0.0)
        scaled_left = torch.where(active, (g_left - reference) * eta, 0.0)
        log_x = torch.where(active, shares.double(), 1.0).log()
        log_lo = torch.where(active, lower, 1.0).log()
        log_hi = torch.where(active, upper, 1.0).log()
        lo_gap, hi_gap = (log_lo - log_x) / s, (log_hi - log_x) / s

        # Solve for t = eta * (nu - reference). These endpoints saturate
        # every movable edge high/low respectively, even for large drives.
        left = (scaled - hi_gap).masked_fill(~active, torch.inf).amin(-1, keepdim=True)
        right = (scaled_left - lo_gap).masked_fill(~active, -torch.inf).amax(-1, keepdim=True)
        if (
            not torch.isfinite(left[pending]).all() or not torch.isfinite(right[pending]).all()
            or not torch.isfinite(lo_gap[active]).all() or not torch.isfinite(hi_gap[active]).all()
            or (lo_gap[active] >= hi_gap[active]).any() or (left[pending] > right[pending]).any()
        ):
            raise MaterialUpdateNumericsError("Budget multiplier bracket exceeds FP64 resolution")
        left, right = torch.where(pending, left, 0.0), torch.where(pending, right, 0.0)
        for _ in range(128):
            mid = 0.5 * left + 0.5 * right
            gap = (scaled - mid).clamp_min(0.0) + (scaled_left - mid).clamp_max(0.0)
            log_y = log_x + s * gap.clamp(min=lo_gap, max=hi_gap)
            trial = log_y.clamp(min=log_lo, max=log_hi).exp().clamp(min=lower, max=upper)
            trial = torch.where(gap >= hi_gap, upper, trial)
            trial = torch.where(gap <= lo_gap, lower, trial)
            pinned = (g_left > g) & (gap == 0.0)
            trial = torch.where(pinned, shares.double().clamp(min=lower, max=upper), trial)
            trial = torch.where(active, trial, lower)
            residual = trial.sum(-1, keepdim=True) - 1.0
            candidate = torch.where(pending, trial, candidate)
            pending = pending & (residual.abs() > _BUDGET_ATOL)
            if not pending.any():
                break
            left = torch.where(pending & (residual > 0.0), mid, left)
            right = torch.where(pending & (residual < 0.0), mid, right)
        if pending.any():
            raise MaterialUpdateNumericsError("Budget multiplier did not converge in FP64")

    budget_residual = candidate.sum(-1) - 1.0
    box_violation = torch.maximum(lower - candidate, candidate - chart.upper).clamp_min(0.0).amax(-1)
    if (
        not torch.isfinite(candidate).all() or (candidate[mask] <= 0.0).any()
        or (budget_residual.abs() > _BUDGET_ATOL).any() or (box_violation > 0.0).any()
    ):
        raise MaterialUpdateNumericsError("Material candidate failed budget or box verification")
    return MaterialCandidate(candidate, budget_residual, box_violation)


class _AcceptedMaterialGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, s, y, free):
        ctx.save_for_backward(x, s, y, free)
        return y

    @staticmethod
    def backward(ctx, upstream):
        x, s, y, free = ctx.saved_tensors
        mass = torch.where(free, y * s, 0.0)
        total = mass.sum(-1, keepdim=True)
        centered = upstream - (upstream * mass).sum(-1, keepdim=True) / torch.where(total > 0, total, 1.0)
        ratio = torch.where(free, y, 1.0) / torch.where(free, x, 1.0)
        # The weighted centering is the implicit derivative of the budget root.
        return (
            torch.where(free, centered * ratio, 0.0),
            torch.where(free, centered * y * ratio.log() / s, 0.0),
            None,
            None,
        )


def attach_material_gradient(chart, x, response, y, *, share_benefit=None, left_share_benefit=None):
    """Attach the fixed-branch VJP to an already verified mirror candidate."""
    if x.dtype != torch.float64 or y.dtype != torch.float64 or response.dtype != torch.float64:
        raise ValueError("Training the material update requires FP64")
    free = chart.edge_mask & (y > chart.lower) & (y < chart.upper.clamp_max(1.0))
    if left_share_benefit is not None:
        free = free & ~((left_share_benefit > share_benefit) & (y == x.detach()))
    return _AcceptedMaterialGradient.apply(x, response, y, free)
