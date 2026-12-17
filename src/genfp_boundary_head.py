"""Static raw boundary metadata for the existing task-conditioned mean policy."""

from dataclasses import dataclass

import torch
from torch import nn

from .genfp_receiver_gnn import ReceiverGNN


def relative_source_heads(graph):
    source = graph.effective_res_mask()
    user = graph.node_mask & ~source
    heads = graph.effective_res_heads()
    center = heads.sum(-1, keepdim=True) / source.sum(-1, keepdim=True).clamp_min(1)
    threshold = graph.effective_h_min().masked_fill(~user, 0.).sum(-1, keepdim=True)
    threshold = threshold / user.sum(-1, keepdim=True).clamp_min(1)
    scale = (center - threshold).abs().clamp_min(1.)
    return torch.where(source, (heads-center)/scale, 0.)[..., None]


@dataclass(frozen=True)
class HeadBound:
    policy: nn.Module
    weight: torch.Tensor
    node_context: torch.Tensor

    uses_perturbation = True
    observation_encoding = "bounded"
    pressure = "tangent"
    emergency_offset = 10.

    def __call__(self, obs, topology, hidden, chart, shares, initial):
        return self.policy(obs, topology, hidden, self.weight, None, nominal_node_context=self.node_context)


class BoundaryMean(ReceiverGNN):
    def __init__(self, *, metadata, width=32):
        super().__init__("mean", width=width)
        self.metadata = metadata
        self.head_projection = nn.Linear(1, width, bias=False)
        nn.init.zeros_(self.head_projection.weight)

    def bind_graph(self, graph, topology, weight=0.):
        base = super().bind(topology, weight)
        raw = relative_source_heads(graph).to(self.head_projection.weight)
        context = self.head_projection(raw if self.metadata else torch.zeros_like(raw))
        return HeadBound(self, base.weight, context)
