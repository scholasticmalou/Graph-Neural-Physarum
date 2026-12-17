"""Common line search and verified delivery for a single transport graph."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from .hanoi_hydraulics import HydraulicConvergenceError
from .material_update import MaterialUpdateNumericsError, attach_material_gradient, material_mirror_step
from .physics import InfeasibleFlowError
from .transport_feedback import TransportFeedback


@dataclass(frozen=True)
class Backtracking:
    initial_scale: float = 1.0
    shrink: float = 0.5
    armijo: float = 1e-4
    max_trials: int = 12

    def __post_init__(self):
        if (
            not math.isfinite(self.initial_scale) or self.initial_scale <= 0
            or not 0 < self.shrink < 1 or not 0 < self.armijo < 1
            or not isinstance(self.max_trials, int) or self.max_trials < 1
        ):
            raise ValueError("Invalid backtracking policy")


@dataclass(frozen=True)
class VerifiedDesign:
    shares: torch.Tensor
    feedback: TransportFeedback


@dataclass(frozen=True)
class StepTrace:
    status: str
    trials: int
    failures: int
    eta: float
    objective: float


@dataclass(frozen=True)
class GenFPRollout:
    initial: VerifiedDesign
    last: VerifiedDesign
    best_service: VerifiedDesign | None
    trace: tuple[StepTrace, ...]


def _passes_service(feedback, tolerance):
    if tolerance and "nom_max_deficit" in feedback.scores:
        # Same positive-tolerance scoring rule as the existing Phase A replay.
        return feedback.scores["nom_max_deficit"].item() <= tolerance
    return feedback.service_feasible.item()


STEP_SCALE_MODES = ("span", "active_cap4", "active_cap8", "active_cap16")
_STEP_SCALE_BOX_TOL = 1e-10


def compute_initial_step_scale(
    chart,
    shares: torch.Tensor,
    share_benefit: torch.Tensor,
    left_share_benefit: torch.Tensor | None = None,
    *,
    initial_scale: float = 1.0,
    mode: str = "span",
    box_tol: float = _STEP_SCALE_BOX_TOL,
) -> float:
    """Compute common initial step size eta0 from valid-edge marginal benefits.

    Modes:
      - "span":        R = max(g_left) - min(g_right) over all valid edges (legacy default).
      - "active_capC": D = min(R, max(Delta_move, R / C)) where
                       Delta_move = max(0, max_{x_i < u_i - tol} g_right[i] - min_{x_j > l_j + tol} g_left[j])
                       is the exact feasible movable-edge benefit range (KKT exchange residual).
    """
    if mode not in STEP_SCALE_MODES:
        raise ValueError(f"Unsupported step_scale_mode '{mode}'; expected one of {STEP_SCALE_MODES}")
    if not math.isfinite(initial_scale) or initial_scale <= 0.0:
        raise ValueError("initial_scale must be positive and finite")
    mask = chart.edge_mask
    if not mask.any():
        raise ValueError("Expected at least one valid edge")
    g_right = share_benefit[mask].double()
    g_left = g_right if left_share_benefit is None else left_share_benefit[mask].double()
    if not (torch.isfinite(g_right).all() and torch.isfinite(g_left).all()):
        raise MaterialUpdateNumericsError("Nonfinite material benefits")
    full_span = float((g_left.max() - g_right.min()).item())
    if not math.isfinite(full_span):
        raise MaterialUpdateNumericsError("Nonfinite range of material benefits")
    if full_span <= 1e-15:
        return float(initial_scale)
    if mode == "span":
        return float(initial_scale / full_span)

    x_v = shares[mask].double()
    lo_v = chart.lower[mask].double()
    hi_v = chart.upper.clamp_max(1.0)[mask].double()
    inc = x_v < (hi_v - box_tol)
    dec = x_v > (lo_v + box_tol)
    if inc.any() and dec.any():
        delta_move = max(0.0, float((g_right[inc].max() - g_left[dec].min()).item()))
    else:
        delta_move = 0.0
    cap = float(mode.replace("active_cap", ""))
    denom = min(full_span, max(delta_move, full_span / cap))
    return float(initial_scale / denom) if denom > 1e-15 else float(initial_scale)


def run_genfp(
    adapter, batch, initial: torch.Tensor, *, steps: int = 15, response_policy=None,
    backtracking: Backtracking = Backtracking(), service_tol_m: float = 0.0, candidate_solver=None,
    warm_start: bool = False, step_scale_mode: str = "span",
) -> GenFPRollout:
    """Advance only rerated, descending designs; track service separately."""
    if batch.batch_size != 1:
        raise ValueError("Run each graph with its own line search and budget")
    if not isinstance(steps, int) or steps < 0:
        raise ValueError("Step count must be a nonnegative integer")
    if not math.isfinite(service_tol_m) or service_tol_m < 0:
        raise ValueError("Invalid service tolerance")
    if candidate_solver is None:
        candidate_solver = material_mirror_step
    chart = adapter.coordinates(batch)
    material_atol = 1e-10 if chart.lengths.dtype == torch.float64 else 1e-6
    initial_state = VerifiedDesign(initial, adapter.evaluate_for_update(initial.detach(), batch, material_atol=material_atol))
    current = initial_state
    best = current if _passes_service(current.feedback, service_tol_m) else None
    trace = []
    start_level = 0
    for _ in range(steps):
        base = current.feedback
        g, left = base.share_benefit, base.left_share_benefit
        eta0 = compute_initial_step_scale(
            chart, current.shares.detach(), g, left,
            initial_scale=backtracking.initial_scale, mode=step_scale_mode,
        )
        response = None if response_policy is None else response_policy(chart, current.shares.detach(), base)
        failures, status = 0, "exhausted"
        for i in range(start_level, backtracking.max_trials):
            eta = eta0 * backtracking.shrink**i
            try:
                y = candidate_solver(
                    chart, current.shares.detach(), g, response=None if response is None else response.detach(),
                    left_share_benefit=left, eta=eta, input_atol=material_atol,
                ).shares
                if (y - current.shares.detach()).abs().max().item() <= 2e-12:
                    status = "stationary"
                    break
                evaluated = adapter.evaluate_for_update(y, batch, material_atol=material_atol)
            except (InfeasibleFlowError, HydraulicConvergenceError, MaterialUpdateNumericsError):
                failures += 1
                continue
            candidate = VerifiedDesign(y, evaluated)
            if _passes_service(evaluated, service_tol_m) and (
                best is None or evaluated.objective.item() < best.feedback.objective.item()
            ):
                best = candidate
            # Use the actual scored native design, including FP32 rounding.
            delta = chart.to_shares(evaluated.native_design) - chart.to_shares(base.native_design)
            gain = base.directional_gain(delta).item()
            old, new = base.objective.item(), evaluated.objective.item()
            if gain > 0.0 and new < old and new <= old - backtracking.armijo * gain:
                if response is not None and torch.is_grad_enabled() and (response.requires_grad or current.shares.requires_grad):
                    if chart.lengths.dtype != torch.float64:
                        raise ValueError("Training requires FP64 physical feedback")
                    y = attach_material_gradient(chart, current.shares, response, y, share_benefit=g, left_share_benefit=left)
                    candidate = VerifiedDesign(y, evaluated)
                current = candidate
                status = "accepted"
                break
        trace.append(StepTrace(status, i + 1 - start_level, failures, eta, current.feedback.objective.item()))
        if status != "accepted":
            break
        if warm_start:
            start_level = max(0, i - 1)
    return GenFPRollout(initial_state, current, best, tuple(trace))
