"""Material proposal adaptation from a loaded and a reference transport state."""
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class TransportPair:
    """B x E edge fields. A positive drop follows the edge orientation."""
    flux: torch.Tensor
    drop: torch.Tensor
    reference_flux: torch.Tensor
    reference_drop: torch.Tensor


def drive_features(fields, x, valid, split=True):
    q, d = fields.flux, fields.drop
    q0, d0 = fields.reference_flux, fields.reference_drop
    if valid.dtype != torch.bool or any(t.shape != x.shape for t in (q, d, q0, d0, valid)):
        raise ValueError("One current/reference pair per material coordinate required")
    if x.ndim != 2 or not valid.any(1).all():
        raise ValueError("Empty material graph")
    q, d, q0, d0 = (t.masked_fill(~valid, 0.) for t in (q, d, q0, d0))
    mass = x.masked_fill(~valid, 1.)
    if not (mass > 0).all():
        raise ValueError("Active material must have positive support")
    total = (q*d).abs()
    held = (q0*d0).abs()
    forced = ((q-q0)*(d-d0)).abs()
    a, b = (v.sum(1, keepdim=True) for v in (held, forced))
    scale = torch.where(a+b > 0, a+b, 1.)
    product = (a/scale)*(b/scale)
    # Inactive subfields must not differentiate sqrt at the origin.
    live = product > 0
    mix = torch.where(live, 2*torch.where(live, product, 1.).sqrt(), 0.)
    if not split:
        held = forced = total
    z = torch.stack([total/mass, held/mass, forced/mass, mass], -1)
    z = z.masked_fill(~valid[..., None], 0.)
    mean = z.sum(1, keepdim=True)/valid.sum(1)[:, None, None]
    out = (z-mean)/torch.where(z+mean > 0, z+mean, 1.)
    return out.masked_fill(~valid[..., None], 0.), mix


class DriveProposal(nn.Module):
    """A single shared logit increment. No task, step, endpoint type or oracle label."""
    def __init__(self, split=True):
        super().__init__()
        self.split = split
        self.net = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, fields, x, valid):
        z, r = drive_features(fields, x, valid, self.split)
        change = 3*r*self.net(z).squeeze(-1).tanh()
        return change.masked_fill(~valid, 0.)
