"""Offline diagnostics for a signed action-to-constraint map, with no index pairing."""
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Opportunity:
    objects: int
    rows: torch.Tensor
    columns: torch.Tensor
    weights: torch.Tensor

    @classmethod
    def from_actions(cls, effect, units):
        """Allocate one unit of slack per row, in proportion to consuming action units."""
        cost = (-effect).relu()
        demand = (cost * units[:, None]).sum(-1)
        batch, row, col = cost.nonzero(as_tuple=True)
        return cls(cost.size(1), batch*cost.size(1)+row, batch*cost.size(2)+col,
                   units[batch, col] / demand[batch, row])

    def send(self, willingness):
        values = willingness.reshape(-1)[self.columns]*self.weights
        dst = willingness.new_zeros(willingness.size(0)*self.objects)
        return dst.index_add(0, self.rows, values).view(willingness.size(0), self.objects)


def evidence(margin, scale, response, request, earlier):
    """Pre-action state only. Keep identity until the last three interactions."""
    need = (-margin).relu()/scale
    relief = torch.minimum(need, response.relu()/scale)
    signed = margin/scale
    progress = (margin-earlier)/scale
    call = request*scale
    weights = call / torch.where(call.sum(1, True)>0, call.sum(1, True), 1.)
    features = {
        "N_min": signed.amin(1), "N_mean": signed.mean(1),
        "N_debt": need.mean(1), "N_bad": (need>0).to(need.dtype).mean(1),
        "R_max": relief.amax(1), "R_mean": relief.mean(1),
        "R_remaining": (need-relief).amax(1), "R_change": (response/scale).mean(1),
        "H_top": call.amax(1), "H_total": call.mean(1),
        "H_rise": progress.amax(1), "H_mean": progress.mean(1),
        "H_fall": progress.amin(1),
        "I_margin": (weights*signed).sum(1), "I_trend": (weights*progress).sum(1),
        "I_release": (weights*response/scale).sum(1),
    }
    return features


def match_moves(left, right):
    """Never enlarge the lower-volume proposal. Valid on star-shaped action sets."""
    x, y = (d.abs().sum(-1, keepdim=True) for d in (left, right))
    common = torch.minimum(x, y)
    return [d*(common/torch.where(size>0, size, 1.)) for d, size in ((left, x), (right, y))]
