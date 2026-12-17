"""Pure forward same-pipe load-response slots for the water policy."""

from dataclasses import dataclass, replace
import time

import torch
from torch import nn

from .genfp_boundary_head import BoundaryMean, HeadBound
from .hanoi_hydraulics import WaterNetworkBatch, solve_hazen_williams
from .physical_observables import hydraulic_batch


def varying_reservoir_heads(graph):
    reservoirs = graph.effective_res_mask()
    heads = graph.effective_res_heads()
    if not reservoirs.any(-1).all():
        raise ValueError("Hydraulic probe requires a fixed head in every graph")
    return heads.masked_fill(~reservoirs, -torch.inf).amax(-1) > heads.masked_fill(~reservoirs, torch.inf).amin(-1)


@torch.no_grad()
def load_slots(q, dh, q0, dh0, mask):
    if not (q.ndim == 3 and q.shape == dh.shape == q0.shape == dh0.shape
            and mask.shape == (q.shape[0], q.shape[2])):
        raise ValueError("Load observations must carry the same scenario and pipe axes")
    power = (q * dh).abs().mean(1).masked_fill(~mask, 0.)
    eps = (1e-6 * power.sum(-1, keepdim=True) / mask.sum(-1, keepdim=True).clamp_min(1)).clamp_min(1e-30)
    a, b = (q * dh0).mean(1), (q0 * dh0).abs().mean(1)
    z = torch.stack((a / (power + eps + a.abs()), b / (power + eps + b)), dim=-1)
    return z.masked_fill(~mask[..., None], 0.)


@dataclass(frozen=True)
class LoadBound:
    base: HeadBound
    empty: WaterNetworkBatch | None
    ids: torch.Tensor

    uses_perturbation = True
    observation_encoding = "bounded"
    pressure = "tangent"
    emergency_offset = 10.

    @property
    def reads_load_probe(self):
        return self.empty is not None

    @torch.no_grad()
    def physical_slots(self, obs, chart, x):
        slots = x.new_zeros((*x.shape, 2))
        if self.empty is not None:
            if obs.hydraulic_pair is None:
                raise ValueError("Load probe requires the original full-load solve")
            native = chart.to_native(x)[self.ids]
            timing = self.base.policy.empty_solve_seconds
            if timing is not None and native.is_cuda:
                torch.cuda.synchronize(native.device)
            tick = time.perf_counter() if timing is not None else None
            state = solve_hazen_williams(native, self.empty, call_tag="empty_load")
            if timing is not None:
                if native.is_cuda:
                    torch.cuda.synchronize(native.device)
                timing.append(time.perf_counter() - tick)
            q, dh = (a[self.ids] for a in obs.hydraulic_pair)
            slots[self.ids] = load_slots(q, dh, state["Q"], state["dH"], self.empty.edge_mask)
        return slots

    def __call__(self, obs, topology, hidden, chart, shares, initial):
        model = self.base.policy
        context = model.load_projection(self.physical_slots(obs, chart, shares))
        return model(obs, topology, hidden, self.base.weight, None,
                     nominal_node_context=self.base.node_context, nominal_edge_context=context)


class WaterLoadMean(BoundaryMean):
    def __init__(self, *, enabled, width=32, allow_dual_task=False):
        super().__init__(metadata=False, width=width)
        self.enabled = enabled
        self.allow_dual_task = allow_dual_task
        # Leave the original parameter initialization and RNG stream intact.
        with torch.random.fork_rng(devices=[]):
            self.load_projection = nn.Linear(2, width, bias=False)
        nn.init.zeros_(self.load_projection.weight)
        self.empty_solve_seconds = None

    def bind_graph(self, graph, topology, weight=0.):
        base = super().bind_graph(graph, topology, weight)
        if not self.allow_dual_task and torch.count_nonzero(base.weight):
            raise ValueError("W1 is defined only for the nominal task")
        ids = varying_reservoir_heads(graph).nonzero().flatten() if self.enabled else graph.res_idx[:0]
        empty = None
        if ids.numel():
            g = hydraulic_batch(graph, topology).slice(ids)
            empty = replace(g, demands=torch.zeros_like(g.demands))
        return LoadBound(base, empty, ids)

    def extra_observation_calls(self, graph, steps):
        return steps if self.enabled and bool(varying_reservoir_heads(graph).any()) else 0
