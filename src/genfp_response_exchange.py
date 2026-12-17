"""Stateless response encoding followed by conservative material exchange."""

from dataclasses import dataclass
import math

import torch
from torch import nn

from .hanoi_hydraulics import WaterNetworkBatch
from .neural_physarum_v2 import uniform_native_shares
from .physical_observables import NODE_DIM, RESPONSE_DIM, STATE_DIM, hydraulic_batch, observe, prepare_topology


@dataclass(frozen=True)
class ExchangeStep:
    shares: torch.Tensor
    transfers: torch.Tensor


def _limited_ratio(headroom, amount):
    active = amount > 0
    safe_amount = torch.where(active, amount, 1.0)
    return torch.where(active, headroom.minimum(safe_amount) / safe_amount, 1.0)


def exchange_material(shares, priority, fraction, chart, *, limit=1.0):
    """Settle all directed proposals against the current donor and receiver bounds."""
    chart.require_feasible(shares, atol=1e-12)
    mask = chart.edge_mask
    if (priority.shape != mask.shape or fraction.shape != mask.shape[:1]
            or priority.device != mask.device or fraction.device != mask.device
            or not priority.is_floating_point() or not fraction.is_floating_point()
            or not torch.where(mask, torch.isfinite(priority), True).all()
            or not (torch.isfinite(fraction) & (fraction >= 0) & (fraction <= 1)).all()
            or not math.isfinite(limit) or not 0 <= limit <= 1):
        raise ValueError("Expected finite edge priorities and a fraction and limit in [0, 1]")
    p = torch.where(mask, priority.double(), 0.0)
    proposal = (p.unsqueeze(-2) - p.unsqueeze(-1)).relu()
    proposal = torch.where(mask.unsqueeze(-2) & mask.unsqueeze(-1), proposal, 0.0)
    normalizer = 1 + proposal.sum(dim=(-2, -1), keepdim=True)
    if not torch.isfinite(normalizer).all():
        raise ValueError("Priority differences overflowed")
    proposed = proposal / normalizer
    donor = _limited_ratio((shares - chart.lower).clamp_min(0), proposed.sum(-1))
    receiver = _limited_ratio((chart.upper - shares).clamp_min(0), proposed.sum(-2))
    cleared = proposed * donor.unsqueeze(-1).minimum(receiver.unsqueeze(-2))
    volume = cleared.sum(dim=(-2, -1))
    multiplier = fraction * _limited_ratio(torch.full_like(volume, limit), volume)
    transfers = cleared * multiplier[:, None, None]
    updated = shares + (transfers.sum(-2) - transfers.sum(-1))
    return ExchangeStep(updated, transfers)


def _mlp(in_features, width, out_features):
    return nn.Sequential(nn.Linear(in_features, width), nn.SiLU(), nn.Linear(width, out_features))


class ResponseExchange(nn.Module):
    def __init__(self, pooling, *, width=32):
        super().__init__()
        if pooling not in ("event", "summary") or not isinstance(width, int) or width < 1:
            raise ValueError("Expected event or summary pooling and a positive width")
        self.pooling = pooling
        self.response_encoder = _mlp(RESPONSE_DIM, width, width)
        self.edge_encoder = _mlp(STATE_DIM + 2 * NODE_DIM + width + 5, width, width)
        self.priority = nn.Linear(width, 1)
        self.fraction = _mlp(width, width, 1)

    def _response_context(self, events, mask):
        if events is None:
            raise ValueError("The response policy requires event-resolved observations")
        values, valid, weight = events.values, events.valid, events.weight
        if (values.ndim != 4 or values.shape[:2] != mask.shape or values.shape[-1] != RESPONSE_DIM
                or values.shape[-2] < 1 or valid.shape != values.shape[:-1] or valid.dtype != torch.bool
                or weight.shape != (mask.shape[0], values.shape[-2])
                or not (torch.isfinite(weight) & (weight >= 0)).all()):
            raise ValueError("Invalid event values, mask or weights")
        valid = valid & mask[..., None] & (weight[:, None, :] > 0)
        values = torch.where(valid[..., None], values, 0.0).to(self.priority.weight)
        if not torch.isfinite(values).all():
            raise ValueError("Valid response entries must be finite")
        weights = (valid * weight[:, None, :]).to(values)
        mass = weights.sum(-1, keepdim=True)
        if self.pooling == "event":
            pooled = (self.response_encoder(values) * weights[..., None]).sum(-2)
        else:
            mean = (values * weights[..., None]).sum(-2) / torch.where(mass > 0, mass, 1.0)
            pooled = self.response_encoder(mean) * mass
        peak = values[..., :3].amax(-2)
        return torch.cat((pooled, peak, mass, (mass > 0).to(pooled)), -1)

    def forward(self, fields, topology):
        mask = topology.edge_mask
        context = self._response_context(fields.events, mask)
        node = fields.node.to(context)
        a, b = topology.edge_index.unbind(1)
        end_a = node.gather(1, a[..., None].expand(-1, -1, NODE_DIM))
        end_b = node.gather(1, b[..., None].expand(-1, -1, NODE_DIM))
        nominal = fields.edge[..., :STATE_DIM].to(context)
        hidden = self.edge_encoder(torch.cat((nominal, (end_a + end_b) / 2, (end_a - end_b).abs(), context), -1))
        hidden = torch.where(mask[..., None], hidden, 0.0)
        p = torch.where(mask, self.priority(hidden).squeeze(-1), 0.0)
        rho = self.fraction(hidden.sum(-2) / mask.sum(-1, keepdim=True)).squeeze(-1).sigmoid()
        return p, rho


@dataclass(frozen=True)
class ExchangeTrajectory:
    shares: tuple[torch.Tensor, ...]
    steps: tuple[ExchangeStep, ...]


def rollout_response_exchange(policy, chart, batch, *, steps=15, topology=None, initial=None, limit=1.0):
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("Expected a positive integer number of adaptation steps")
    if not torch.equal(chart.edge_mask, batch.edge_mask):
        raise ValueError("Material chart and physics must use the same valid edges")
    topology = prepare_topology(batch) if topology is None else topology
    if isinstance(batch, WaterNetworkBatch):
        batch = hydraulic_batch(batch, topology)
    shares = uniform_native_shares(chart) if initial is None else initial
    chart.require_feasible(shares, atol=1e-12)
    states, exchanges = [shares], []
    for _ in range(steps):
        fields = observe(shares, chart, batch, topology, perturb=True, encoding="bounded", response_events=True)
        priority, fraction = policy(fields, topology)
        step = exchange_material(shares, priority, fraction, chart, limit=limit)
        shares = step.shares
        states.append(shares)
        exchanges.append(step)
    return ExchangeTrajectory(tuple(states), tuple(exchanges))
