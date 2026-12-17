"""First-order transport feedback at a supplied, feasible material design."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from .datasets import GraphBatch
from .generalized_physarum import compute_transfer_impedance_quantities
from .hanoi_hydraulics import HANOI_COST_COEFF, HANOI_COST_GAMMA, HANOI_D_MAX, HANOI_D_MIN, WaterNetworkBatch
from .hanoi_models import compute_nonlinear_forward_sensitivities
from .material_coordinates import MaterialCoordinates
from .physics import InfeasibleFlowError, uniform_conductance


class NonsmoothFeedbackError(ValueError):
    """A one-sided derivative needs a proposed direction, not just a state."""


@dataclass(frozen=True)
class TransportFeedback:
    native_design: torch.Tensor
    unit_benefit: torch.Tensor
    share_benefit: torch.Tensor
    scores: dict[str, torch.Tensor]
    service_feasible: torch.Tensor
    left_share_benefit: torch.Tensor | None = None

    @property
    def objective(self) -> torch.Tensor:
        return self.scores["total"]

    def directional_gain(self, displacement: torch.Tensor) -> torch.Tensor:
        g = self.share_benefit
        if self.left_share_benefit is not None:
            g = torch.where(displacement < 0.0, self.left_share_benefit, g)
        return (g * displacement).sum(-1)


def _checked_feedback(
    chart: MaterialCoordinates,
    native: torch.Tensor,
    native_gradient: torch.Tensor,
    scores: dict[str, torch.Tensor],
    feasible: torch.Tensor,
    left_gradient: torch.Tensor | None = None,
) -> TransportFeedback:
    objective = scores["total"]
    if objective.shape != chart.budget.shape or not torch.isfinite(objective).all():
        raise InfeasibleFlowError("Physical feedback requires a finite objective for every graph")
    if feasible.shape != objective.shape or feasible.dtype != torch.bool:
        raise ValueError("Expected one Boolean service result per graph")
    benefit = chart.to_unit_benefit(native, native_gradient)
    left = None if left_gradient is None else chart.to_share_benefit(chart.to_unit_benefit(native, left_gradient))
    return TransportFeedback(native, benefit, chart.to_share_benefit(benefit), scores, feasible, left)


@dataclass(frozen=True)
class LinearTransportFeedback:
    gamma: float = 0.5
    native_min: float = 1e-4
    lambda_fail: float = 0.5
    d_fail_ratio: float = 1e-3
    failure_mode: str = "absolute_floor"
    weighting: str = "uniform"
    eps_reg: float = 0.0

    def __post_init__(self) -> None:
        if not (0.0 <= self.lambda_fail <= 1.0 and 0.0 <= self.d_fail_ratio <= 1.0):
            raise ValueError("Linear failure weight and residual conductance ratio must be in [0, 1]")
        if self.failure_mode not in ("absolute_floor", "relative_drop") or self.weighting not in ("uniform", "length"):
            raise ValueError("Unsupported linear fault protocol")
        if not math.isfinite(self.eps_reg) or self.eps_reg < 0:
            raise ValueError("Linear regularization must be finite and nonnegative")

    def coordinates(self, batch: GraphBatch) -> MaterialCoordinates:
        return MaterialCoordinates(batch.lengths, batch.budget, batch.edge_mask, self.gamma, self.native_min)

    @torch.no_grad()
    def evaluate(
        self, shares: torch.Tensor, batch: GraphBatch, *, material_atol: float = 1e-10, allow_kinks: bool = False,
    ) -> TransportFeedback:
        chart = self.coordinates(batch)
        chart.require_feasible(shares, atol=material_atol)
        native = chart.to_native(shares)
        lengths, budget = batch.lengths.double(), batch.budget.double()
        explicit_failed = None
        if self.lambda_fail > 0 and self.failure_mode == "absolute_floor":
            floor = self.d_fail_ratio * uniform_conductance(lengths, budget, self.gamma, edge_mask=batch.edge_mask)
            at_kink = batch.edge_mask & torch.isclose(native, floor, rtol=8 * torch.finfo(native.dtype).eps, atol=0)
            if at_kink.any():
                if not allow_kinks:
                    raise NonsmoothFeedbackError("The absolute fault floor requires directional feedback at its kink")
                explicit_failed = torch.minimum(native, floor)
        result = compute_transfer_impedance_quantities(
            native, lengths, batch.edge_index, batch.demands, budget, self.gamma,
            node_mask=batch.node_mask, edge_mask=batch.edge_mask, lambda_fail=self.lambda_fail,
            d_fail_ratio=self.d_fail_ratio, mode=self.failure_mode, weighting=self.weighting,
            eps_reg=self.eps_reg, compute_second_order=False, failed_conductance=explicit_failed,
        )
        scores = dict(total=result["total_obj"], diss=result["total_diss"], n1=result["mean_n1"])
        feasible = torch.ones_like(scores["total"], dtype=torch.bool)
        right, left = result["grad_D"], None
        if explicit_failed is not None:
            fault_grad = result["grad_failed_D"]
            right = right + torch.where((native < floor) & ~at_kink, fault_grad, 0.0)
            left = right + torch.where(at_kink, fault_grad, 0.0)
        return _checked_feedback(chart, native, right, scores, feasible, left)

    def evaluate_for_update(self, shares: torch.Tensor, batch: GraphBatch, *, material_atol: float) -> TransportFeedback:
        return self.evaluate(shares, batch, material_atol=material_atol, allow_kinks=True)


@dataclass(frozen=True)
class HydraulicTransportFeedback:
    gamma: float = HANOI_COST_GAMMA
    coefficient: float = HANOI_COST_COEFF
    native_min: float = HANOI_D_MIN
    native_max: float = HANOI_D_MAX
    lambda_fail: float = 0.5
    nom_head_weight: float = 500.0
    n1_head_weight: float = 15.0
    d_fail_ratio: float = 0.05
    smooth_tau: float = 0.25
    n1_h_min_offset: float = 10.0

    def __post_init__(self) -> None:
        if not (0.0 <= self.lambda_fail <= 1.0 and 0.0 < self.d_fail_ratio <= 1.0):
            raise ValueError("Water failure weight must be in [0, 1] and shrink ratio in (0, 1]")
        if not all(math.isfinite(v) and v >= 0 for v in (self.nom_head_weight, self.n1_head_weight, self.n1_h_min_offset)):
            raise ValueError("Hydraulic weights and pressure offset must be finite and nonnegative")
        if not math.isfinite(self.smooth_tau) or self.smooth_tau <= 0:
            raise ValueError("Hydraulic penalty smoothing must be positive and finite")

    def coordinates(self, batch: WaterNetworkBatch) -> MaterialCoordinates:
        return MaterialCoordinates(
            batch.lengths, batch.budget, batch.edge_mask, self.gamma, self.native_min,
            native_max=self.native_max, coefficient=self.coefficient,
        )

    @torch.no_grad()
    def evaluate(
        self, shares: torch.Tensor, batch: WaterNetworkBatch, *, material_atol: float = 1e-10,
    ) -> TransportFeedback:
        chart = self.coordinates(batch)
        chart.require_feasible(shares, atol=material_atol)
        # Keep the scoring dtype used by the existing water protocol.
        native = chart.to_native(shares).to(batch.lengths.dtype)
        chart.require_feasible(chart.to_shares(native), atol=material_atol)
        result = compute_nonlinear_forward_sensitivities(
            native, batch, lambda_fail=self.lambda_fail, nom_head_weight=self.nom_head_weight,
            n1_head_weight=self.n1_head_weight, d_fail_ratio=self.d_fail_ratio, smooth_tau=self.smooth_tau,
            n1_h_min_offset=self.n1_h_min_offset, d_min=self.native_min, d_max=self.native_max,
            gamma=self.gamma, cost_coeff=self.coefficient, return_objective=True,
        )
        scores = result["objective"]
        if not all(torch.isfinite(scores[key]).all() for key in ("nom_min_pressure", "nom_max_deficit")):
            raise InfeasibleFlowError("Hydraulic feedback requires finite nominal pressure and deficit")
        return _checked_feedback(chart, native, result["grad_total_d"], scores, scores["nom_feasible_strict"])

    evaluate_for_update = evaluate
