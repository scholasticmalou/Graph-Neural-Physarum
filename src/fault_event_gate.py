"""Weight paired fault events before building the signed co-response matrix."""

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class FaultEvents:
    signed: torch.Tensor
    severity: torch.Tensor
    magnitude: torch.Tensor
    valid: torch.Tensor


class EventGate(nn.Module):
    """Add a shared learned event score to the fixed severity score."""

    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(2, 8)
        self.readout = nn.Linear(8, 1, bias=False)
        nn.init.zeros_(self.readout.weight)

    def forward(self, severity, magnitude):
        x = torch.stack((severity, magnitude), dim=-1).to(self.hidden.weight)
        return self.readout(self.hidden(x).tanh()).squeeze(-1).to(severity)


def _shift_valid_severities(severity, valid):
    indices = torch.arange(valid.size(-1), device=valid.device).expand_as(valid)
    ordered = torch.where(valid, indices, valid.size(-1)).sort(dim=-1).values
    next_rank = valid.to(torch.int64).cumsum(-1) % valid.sum(-1, keepdim=True).clamp_min(1)
    source = ordered.gather(-1, next_rank).clamp_max(valid.size(-1) - 1)
    return torch.where(valid, severity.gather(-1, source), 0.)


def event_covariance(events, gate=None, *, mismatch=False):
    """Form a masked positive weighted sum, retaining the original event support."""
    z, valid = events.signed, events.valid
    if (valid.ndim != 2 or valid.dtype != torch.bool or valid.size(-1) == 0 or z.ndim != 3
            or valid.shape != (z.size(0), z.size(2))
            or events.severity.shape != valid.shape or events.magnitude.shape != valid.shape):
        raise ValueError("Inconsistent fault event dimensions or mask")
    severity = torch.where(valid, events.severity, 0.)
    magnitude = torch.where(valid, events.magnitude, 0.)
    if mismatch:
        severity = _shift_valid_severities(severity, valid)
    logits = severity.log1p()
    if gate is not None:
        logits = logits + gate(severity, magnitude)
    logits = logits.masked_fill(~valid, -torch.inf)
    logits = torch.where(valid.any(-1, keepdim=True), logits, 0.)
    weights = torch.where(valid, logits.softmax(-1), 0.)
    live = torch.where(valid[:, None], z, 0.)
    return (live * weights[:, None]).bmm(live.transpose(1, 2)), weights
