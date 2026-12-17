"""Opt-in history observation for the shared GenFP response head."""

from __future__ import annotations

import math

import torch
from torch import nn

from .genfp_policy import EdgeResponse, _observations


class MarginalHistoryResponse(EdgeResponse):
    """One extra affine input: change in normalized material benefit."""

    def __init__(self, width: int = 32):
        super().__init__(width)
        self.history_weight = nn.Parameter(torch.zeros(width))

    def forward(self, *args, **kwargs):
        raise RuntimeError("Bind the history response to a fresh rollout before use")

    def _respond(self, shares, mask, obs, delta):
        obs = obs[mask].to(self.net[0].weight)
        hidden = self.net[0](obs)
        if delta is not None:
            hidden = hidden + delta[mask].to(hidden)[:, None] * self.history_weight
        for i in range(1, len(self.net)):
            hidden = self.net[i](hidden)
        response = (math.log(5.0) * hidden.flatten().double().tanh()).exp()
        return torch.ones_like(shares.double()).masked_scatter(mask, response)

    def bind_rollout(self):
        """History lives in the policy invocation, once per accepted state."""
        previous = None

        def respond(chart, shares, feedback):
            nonlocal previous
            obs = _observations(chart, shares, feedback)
            benefit = obs[..., 2].detach()
            delta = None if previous is None else benefit - previous
            previous = benefit
            return self._respond(shares, chart.edge_mask, obs, delta)

        return respond
