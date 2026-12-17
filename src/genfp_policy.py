"""The domain-independent edge response and terminal training objective."""

from __future__ import annotations

import math

import torch
from torch import nn


def _observations(chart, shares, feedback):
    mask = chart.edge_mask
    g = feedback.share_benefit
    if feedback.left_share_benefit is not None:
        g = 0.5 * g + 0.5 * feedback.left_share_benefit
    g = torch.where(mask, g, 0.0)
    count = mask.sum(-1, keepdim=True)
    scale = g.abs().amax(-1, keepdim=True)
    scaled = g / torch.where(scale > 0, scale, 1.0)
    centered = torch.where(mask, scaled - scaled.sum(-1, keepdim=True) / count, 0.0)
    rms = (centered.square().sum(-1, keepdim=True) / count).sqrt()
    normalized = centered / torch.where(rms > 1e-12, rms, 1.0)
    pos = (shares - chart.lower) / (chart.upper.clamp_max(1.0) - chart.lower).clamp_min(1e-15)
    abundance = torch.where(mask, shares * count, 1.0).log()
    return torch.stack((abundance, pos.clamp(0, 1), normalized), dim=-1)


class EdgeResponse(nn.Module):
    """One shared per-edge head with s in [1/5, 5] and exact unit initialization."""

    def __init__(self, width: int = 32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, chart, shares, feedback):
        mask = chart.edge_mask
        obs = _observations(chart, shares, feedback)[mask].to(self.net[0].weight)
        response = (math.log(5.0) * self.net(obs).flatten().double().tanh()).exp()
        return torch.ones_like(shares.double()).masked_scatter(mask, response)


def terminal_objective(state):
    """Exact score value and its local first-order pullback in material units."""
    feedback = state.feedback
    benefit = feedback.share_benefit
    if feedback.left_share_benefit is not None:
        benefit = 0.5 * benefit + 0.5 * feedback.left_share_benefit
    return feedback.objective - ((state.shares - state.shares.detach()) * benefit).sum(-1)
