"""Power-law material coordinates shared by continuous transport designs."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import torch


@dataclass(frozen=True)
class MaterialCoordinates:
    """The chart x = coefficient * length * native**exponent / budget.

    Conversion is not projection: only require_feasible checks the design
    constraint. Geometric quantities use float64 and padding is not material.
    """

    lengths: torch.Tensor
    budget: torch.Tensor
    edge_mask: torch.Tensor
    exponent: float
    native_min: float
    native_max: float | None = None
    coefficient: float = 1.0
    lower: torch.Tensor = field(init=False, repr=False)
    upper: torch.Tensor = field(init=False, repr=False)
    _scale: torch.Tensor = field(init=False, repr=False)

    def __post_init__(self) -> None:
        mask = self.edge_mask
        if (
            self.lengths.ndim != 2 or not self.lengths.shape[0]
            or mask.shape != self.lengths.shape or mask.dtype != torch.bool
            or not self.lengths.is_floating_point() or not mask.any(dim=-1).all()
        ):
            raise ValueError("Expected a nonempty batch of floating edge lengths and a Boolean edge mask")
        if (
            self.budget.shape != self.lengths.shape[:1] or not self.budget.is_floating_point()
            or self.budget.device != self.lengths.device or mask.device != self.lengths.device
            or not torch.isfinite(self.budget).all() or (self.budget <= 0).any()
        ):
            raise ValueError("Expected one positive finite material budget per graph on the same device")
        valid_lengths = self.lengths[mask]
        if not torch.isfinite(valid_lengths).all() or (valid_lengths <= 0).any():
            raise ValueError("Valid edges must have positive finite lengths")
        if not all(math.isfinite(v) and v > 0 for v in (self.exponent, self.coefficient, self.native_min)):
            raise ValueError("Material coefficient, exponent and native minimum must be positive and finite")
        if self.native_max is not None and (
            not math.isfinite(self.native_max) or self.native_max < self.native_min
        ):
            raise ValueError("Native maximum must be finite and no smaller than the minimum")

        scale = self.coefficient * torch.where(mask, self.lengths.double(), 0.0) / self.budget.double()[:, None]
        lower = scale * self.native_min**self.exponent
        upper = mask.to(torch.float64) if self.native_max is None else scale * self.native_max**self.exponent
        if (
            not torch.isfinite(lower).all() or not torch.isfinite(upper).all()
            or (lower[mask] <= 0).any() or (lower > upper).any()
            or (lower.sum(dim=-1) > 1.0 + 1e-12).any() or (upper.sum(dim=-1) < 1.0 - 1e-12).any()
        ):
            raise ValueError("Material budget and native bounds do not define a nonempty feasible set")
        object.__setattr__(self, "_scale", scale)
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)

    def _checked_values(self, values: torch.Tensor, *, positive: bool) -> torch.Tensor:
        if (
            values.shape != self.edge_mask.shape or values.device != self.edge_mask.device
            or not values.is_floating_point()
        ):
            raise ValueError("Expected a floating value for each edge on the chart device")
        valid = values[self.edge_mask]
        if not torch.isfinite(valid).all():
            raise ValueError("Valid edge values must be finite")
        if positive and (valid <= 0).any():
            raise ValueError("Valid material coordinates must be positive")
        return torch.where(self.edge_mask, values.double(), 1.0 if positive else 0.0)

    def to_shares(self, native: torch.Tensor) -> torch.Tensor:
        values = self._checked_values(native, positive=True)
        shares = self._scale * values.pow(self.exponent)
        self._checked_values(shares, positive=True)
        return shares

    def to_native(self, shares: torch.Tensor) -> torch.Tensor:
        values = self._checked_values(shares, positive=True)
        safe_scale = torch.where(self.edge_mask, self._scale, 1.0)
        native = (values / safe_scale).pow(1.0 / self.exponent)
        self._checked_values(native, positive=True)
        return torch.where(self.edge_mask, native, 0.0)

    def to_share_benefit(self, unit_benefit: torch.Tensor) -> torch.Tensor:
        values = self._checked_values(unit_benefit, positive=False)
        shares = self.budget.double()[:, None] * values
        self._checked_values(shares, positive=False)
        return shares

    def to_unit_benefit(self, native: torch.Tensor, native_gradient: torch.Tensor) -> torch.Tensor:
        values = self._checked_values(native, positive=True)
        gradient = self._checked_values(native_gradient, positive=False)
        shares = torch.where(self.edge_mask, self.to_shares(native), 1.0)
        cost_derivative = self.exponent * self.budget.double()[:, None] * shares / values
        self._checked_values(cost_derivative, positive=True)
        benefit = -gradient / cost_derivative
        self._checked_values(benefit, positive=False)
        return benefit

    def require_feasible(self, shares: torch.Tensor, *, atol: float = 1e-10) -> None:
        if not math.isfinite(atol) or atol < 0:
            raise ValueError("Material tolerance must be finite and nonnegative")
        self._checked_values(shares, positive=True)
        if (shares[~self.edge_mask] != 0).any():
            raise ValueError("Material share on padding must be zero")
        values = shares.double()
        if ((values.sum(dim=-1) - 1.0).abs() > atol).any():
            raise ValueError("Material shares do not match the budget")
        if ((values < self.lower - atol) | (values > self.upper + atol)).any():
            raise ValueError("Material share outside design bounds")
