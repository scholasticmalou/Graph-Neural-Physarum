"""Task definitions and scoring of already solved states. No rollout or solver calls."""
from dataclasses import dataclass
from enum import Enum

import torch

from ..genfp_goal import condition
from ..genfp_response import Equilibrium


@dataclass(frozen=True)
class Observation:
    """Public equilibrium plus native-unit measurements. Weights are per node, not labels."""
    equilibrium: Equilibrium
    power: torch.Tensor
    potential: torch.Tensor | None = None
    reference_solves: int = 0


class Goal(str, Enum):
    POWER = "power"
    TEMPERATURE = "temperature"
    MIXED = "mixed"


@dataclass(frozen=True)
class Task:
    goal: Goal = Goal.POWER
    power_weight: torch.Tensor | None = None
    recovery: bool = False

    def __post_init__(self):
        if not isinstance(self.goal, Goal):
            raise ValueError("Expected a Goal, not a domain name")
        if (self.goal == Goal.MIXED) != (self.power_weight is not None):
            raise ValueError("Only a mixed goal takes explicit power weights")
        if self.power_weight is not None:
            w = self.power_weight
            if w.ndim != 1 or not ((w >= 0) & (w <= 1)).all():
                raise ValueError("Expected one mixture weight in [0,1] per graph")

    def policy_input(self, obs: Observation):
        eq = obs.equilibrium
        if self.goal == Goal.POWER:
            return condition(eq, 1., torch.zeros_like(eq.state.p))
        if eq.cost_weights is None or obs.potential is None:
            raise ValueError("A temperature or mixed goal requires nodal weights and potential")
        if self.power_weight is None:
            w = 0.
        else:
            if self.power_weight.shape != obs.power.shape:
                raise ValueError("One weight per graph required")
            w = self.power_weight
        return condition(eq, w, eq.cost_weights)

    def score(self, obs: Observation, initial: Observation):
        eq = obs.equilibrium
        m = eq.service.margin(eq.state, scored=True)
        margin = m.masked_fill(~eq.service.mask, torch.inf).amin(1)
        margin = margin.masked_fill(~eq.service.mask.any(1), 0.)
        if self.goal == Goal.POWER:
            cost = obs.power
            better = cost < initial.power * (1. - 1.e-8)
        elif self.goal == Goal.TEMPERATURE:
            cost = obs.potential
            if cost is None:
                raise ValueError("Missing thermal reading")
            better = initial.potential - cost > 1.e-6
        else:
            w = self.power_weight.to(obs.power)
            if w.shape != obs.power.shape or obs.potential is None or (initial.power <= 0).any():
                raise ValueError("Missing mixed-goal inputs")
            cost = w*(obs.power/initial.power).log() + (1-w)*(obs.potential-initial.potential)/10
            better = -cost > 1.e-8
        if cost.shape != margin.shape or not (cost.isfinite() & margin.isfinite()).all():
            raise ValueError("Invalid physical score")
        ok = margin >= 0
        return cost, margin, ok if self.recovery else ok & better


@dataclass(frozen=True)
class Delivery:
    """One row per paid snapshot, including the start. No best index means no service."""
    shares: torch.Tensor
    cost: torch.Tensor
    margin: torch.Tensor
    success: torch.Tensor
    power: torch.Tensor
    potential: torch.Tensor | None
    calls: dict[str, int]

    @property
    def feasible(self):
        return self.margin >= 0

    @property
    def best_at(self):
        valid = self.feasible
        times = self.cost.masked_fill(~valid, torch.inf).argmin(0)
        return times.masked_fill(~valid.any(0), -1)

    @property
    def best_shares(self):
        t = self.best_at
        row = torch.arange(len(t), device=t.device)
        return self.shares[t.clamp_min(0), row].masked_fill((t < 0)[:, None], torch.nan)

    @property
    def best_success(self):
        return self.success.any(0)

    @property
    def held(self):
        ok = self.feasible
        return ok.any(0) & ~(ok[:-1] & ~ok[1:]).any(0)
