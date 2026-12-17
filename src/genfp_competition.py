"""A graph-wide temperature for the existing bounded GenFP actions."""

import torch
from torch import nn


class CompetitionGain(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.readout = nn.Linear(2 * width, 1, dtype=torch.float64)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, hidden, edge_mask):
        valid = edge_mask[..., None]
        mean = hidden.masked_fill(~valid, 0.).sum(1) / valid.sum(1).clamp_min(1)
        peak = hidden.masked_fill(~valid, -torch.inf).amax(1)
        return 2. * self.readout(torch.cat((mean, peak), dim=1)).sigmoid()
