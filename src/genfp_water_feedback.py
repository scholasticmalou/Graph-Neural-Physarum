"""Expose nominal physical progress to the unchanged mean-policy GRU."""

from dataclasses import dataclass

import torch
from torch import nn

from .genfp_receiver_gnn import ReceiverGNN


@dataclass(frozen=True)
class Progress:
    anchor: torch.Tensor
    previous_log: torch.Tensor

    @classmethod
    def read(cls, power, history):
        power = power.clamp_min(0.)
        anchor = power.detach() if history is None else history.anchor
        floor = (1e-12 * anchor).clamp_min(1e-30)
        log_level = (power + floor).log()
        prev = log_level if history is None else history.previous_log
        return torch.stack((log_level - (anchor + floor).log(), log_level - prev), -1), cls(anchor, log_level)


@dataclass(frozen=True)
class FeedbackBound:
    policy: nn.Module
    weight: torch.Tensor
    enabled: bool

    uses_perturbation = True
    observation_encoding = "bounded"
    pressure = "tangent"
    emergency_offset = 10.

    @property
    def tracks_nominal_power(self):
        return self.enabled

    def __call__(self, obs, topology, hidden, chart, shares, initial):
        gru, progress = (None, None) if hidden is None else hidden
        if self.enabled:
            if obs.nominal_power is None:
                raise ValueError("Progress requires the reused nominal solve")
            raw, progress = Progress.read(obs.nominal_power, progress)
        else:
            raw = obs.edge.new_zeros((obs.edge.size(0), 2))
        context = self.policy.progress_context(raw.to(self.policy.progress_context.weight))
        action, gru = self.policy(obs, topology, gru, self.weight, None, context=context)
        return action, (gru, progress)


class FeedbackMean(ReceiverGNN):
    def __init__(self, *, progress=False, blind=False, width=32):
        super().__init__("mean", width=width)
        self.progress_enabled, self.blind = progress, blind
        self.progress_context = nn.Linear(2, width, bias=False)
        nn.init.zeros_(self.progress_context.weight)

    def bind(self, topology, weight):
        base = super().bind(topology, weight)
        signal = torch.full_like(base.weight, .5) if self.blind else base.weight
        return FeedbackBound(self, signal, self.progress_enabled)
