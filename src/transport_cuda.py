"""Prepared linear CUDA feedback. Solver and objective are the reference ones."""

from dataclasses import dataclass, field
import math

import torch

from .datasets import GraphBatch
from .material_coordinates import MaterialCoordinates
from .transport_feedback import LinearTransportFeedback


class MaskedCudaCoordinates(MaterialCoordinates):
    def _shape_check(self, values):
        if (
            values.shape != self.edge_mask.shape or values.device != self.edge_mask.device
            or not values.is_floating_point()
        ):
            raise ValueError("Expected a floating value for each edge on the chart device")

    def _checked_values(self, values: torch.Tensor, *, positive: bool) -> torch.Tensor:
        self._shape_check(values)
        values = torch.where(self.edge_mask, values.double(), 1.0 if positive else 0.0)
        bad = ~torch.isfinite(values)
        if positive:
            bad |= values <= 0.0
        if bad.any():
            raise ValueError("Invalid material value on a valid edge")
        return values

    def require_feasible(self, shares: torch.Tensor, *, atol: float = 1e-10) -> None:
        if not math.isfinite(atol) or atol < 0:
            raise ValueError("Material tolerance must be finite and nonnegative")
        self._shape_check(shares)
        x = shares.double()
        outside = (x < self.lower - atol) | (x > self.upper + atol)
        invalid = torch.where(self.edge_mask, ~torch.isfinite(x) | (x <= 0.0) | outside, x != 0.0)
        if (invalid.any(-1) | ((x.sum(-1) - 1.0).abs() > atol)).any():
            raise ValueError("Invalid material value, padding, bounds, or budget")

    def to_unit_benefit(self, native: torch.Tensor, native_gradient: torch.Tensor) -> torch.Tensor:
        self._shape_check(native)
        self._shape_check(native_gradient)
        mask = self.edge_mask
        values = torch.where(mask, native.double(), 1.0)
        gradient = torch.where(mask, native_gradient.double(), 0.0)
        shares = torch.where(mask, self._scale * values.pow(self.exponent), 1.0)
        derivative = self.exponent * self.budget.double()[:, None] * shares / values
        benefit = -gradient / derivative
        invalid = (
            ~torch.isfinite(values) | (values <= 0.0) | ~torch.isfinite(gradient)
            | ~torch.isfinite(shares) | (shares <= 0.0)
            | ~torch.isfinite(derivative) | (derivative <= 0.0) | ~torch.isfinite(benefit)
        )
        if (mask & invalid).any():
            raise ValueError("Invalid material gradient or coordinate derivative")
        return benefit


@dataclass(frozen=True)
class PreparedCudaLinearFeedback(LinearTransportFeedback):
    """Keep one validated chart for one graph throughout backtracking."""

    batch: GraphBatch = field(kw_only=True, repr=False, compare=False)
    _chart: MaterialCoordinates = field(init=False, repr=False, compare=False)
    _versions: tuple[int, int, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        super().__post_init__()
        batch = self.batch
        if not batch.lengths.is_cuda:
            raise ValueError("Prepared CUDA linear feedback requires a CUDA graph")
        chart = MaskedCudaCoordinates(batch.lengths, batch.budget, batch.edge_mask, self.gamma, self.native_min)
        object.__setattr__(self, "_chart", chart)
        object.__setattr__(self, "_versions", (batch.lengths._version, batch.budget._version, batch.edge_mask._version))

    def coordinates(self, batch: GraphBatch) -> MaterialCoordinates:
        lengths, budget, mask = batch.lengths, batch.budget, batch.edge_mask
        if (
            batch is not self.batch or lengths is not self._chart.lengths or budget is not self._chart.budget
            or mask is not self._chart.edge_mask
            or (lengths._version, budget._version, mask._version) != self._versions
        ):
            raise ValueError("Prepared CUDA chart must be rebuilt when the graph's material inputs change")
        return self._chart
