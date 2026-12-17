"""Compare edge-specific and graph-shared assignment over the same fault events."""

import math

import torch
from torch import nn


def per_event_dipole(transfer, weight, source, signed):
    """Return signed aligned values in [batch, edge, group, event, channel] order."""
    b, g, e, c = source.shape
    rhs = source.unsqueeze(-2) * (weight[..., None] * signed)[:, None, :, :, None]
    out = (transfer @ rhs.reshape(b, g, e, -1)).reshape(b, g, e, signed.size(-1), c)
    return out.transpose(1, 2) * signed[:, :, None, :, None]


def edge_event_weights(residual, severity, edge_mask, event_mask, *, shared):
    """Use the original event support, with zero mass for padded receivers."""
    if (edge_mask.dtype != torch.bool or event_mask.dtype != torch.bool or edge_mask.ndim != 2
            or event_mask.ndim != 2 or residual.ndim != 3 or event_mask.size(1) == 0
            or residual.shape[:2] != edge_mask.shape or residual.shape[::2] != event_mask.shape
            or severity.shape != event_mask.shape):
        raise ValueError("Inconsistent edge/event attention dimensions or masks")
    support = edge_mask[..., None] & event_mask[:, None]
    scores = torch.where(support, residual, 0.)
    if shared:
        scores = scores.sum(dim=1, keepdim=True) / edge_mask.sum(-1)[:, None, None].clamp_min(1)
    scores = scores + torch.where(event_mask, severity, 0.).log1p()[:, None]
    scores = scores.masked_fill(~support, -torch.inf)
    scores = torch.where(support.any(-1, keepdim=True), scores, 0.)
    return torch.where(support, scores.softmax(-1), 0.)


class EdgeFaultAttention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.query = nn.Linear(width, 8)
        self.key = nn.Linear(4, 8)
        nn.init.zeros_(self.query.weight)
        nn.init.zeros_(self.query.bias)

    def forward(self, transfer, weight, source, edge, events, edge_mask, *, shared):
        signed = torch.where(edge_mask[..., None] & events.valid[:, None], events.signed, 0.)
        severity = torch.where(events.valid, events.severity, 0.)
        magnitude = torch.where(events.valid, events.magnitude, 0.)
        response = per_event_dipole(transfer, weight, source, signed)
        response_rms = torch.linalg.vector_norm(response, dim=(2, 4)) / math.sqrt(
            response.size(2) * response.size(4))
        features = torch.stack((severity[:, None].expand_as(signed), magnitude[:, None].expand_as(signed),
                                signed.abs(), response_rms / (1 + response_rms)), dim=-1)
        q = self.query(edge).tanh()
        k = self.key(features.to(q)).tanh()
        residual = (q[:, :, None] * k).sum(-1) / math.sqrt(q.size(-1))
        alpha = edge_event_weights(residual, severity, edge_mask, events.valid, shared=shared)
        return (response * alpha[:, :, None, :, None]).sum(dim=-2), alpha
