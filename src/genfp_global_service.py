"""A permutation-invariant broadcast from the existing dimensionless user margins."""
import torch
from torch import nn


def service_features(margin, users):
    if margin is None or margin.shape != users.shape:
        raise ValueError("Expected one raw normalized margin per node")
    n = users.sum(1)
    safe = margin.masked_fill(~users, 0.)
    low = safe.masked_fill(~users, torch.inf).amin(1)
    low = torch.where(n > 0, low, 0.)
    avg = safe.sum(1)/n.clamp_min(1)
    share = torch.sigmoid(-safe/.02).masked_fill(~users, 0.).sum(1)/n.clamp_min(1)
    def bounded(x, scale):
        return x/torch.hypot(x, x.new_full((),scale))
    return torch.stack((bounded(low,1.),bounded(low,.02),bounded(avg,.1),share),-1)


class GlobalService(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4,16),nn.SiLU(),nn.Linear(16,width))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, margin, users):
        return self.net(service_features(margin,users).to(self.net[0].weight))
