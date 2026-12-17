"""Task-conditioned edge messages with the original recurrent material update."""

from dataclasses import dataclass

import torch
from torch import nn

from .neural_physarum_v2 import _EdgeNodeLayer, _mlp
from .physical_observables import NODE_DIM, PERTURB_DIM, PRESSURE_DIM, STATE_DIM


@dataclass(frozen=True)
class NeighborPairs:
    graph: torch.Tensor
    receiver: torch.Tensor
    sender: torch.Tensor
    node: torch.Tensor
    slot: torch.Tensor
    count: torch.Tensor

    @classmethod
    def make(cls, topology):
        endpoints = topology.edge_index.transpose(1, 2)
        mask = topology.edge_mask
        b, e = mask.shape
        u, v = topology.edge_index.unbind(1)
        adj = (endpoints[..., None] == u[:, None, None, :]) | (endpoints[..., None] == v[:, None, None, :])
        distinct = ~torch.eye(e, dtype=torch.bool, device=mask.device)
        valid = adj & mask[:, :, None, None] & mask[:, None, None, :] & distinct[None, :, None, :]
        graph, receiver, side, sender = valid.nonzero(as_tuple=True)
        slot = (graph * e + receiver) * 2 + side
        return cls(graph, receiver, sender, endpoints[graph, receiver, side], slot,
                   valid.sum(-1).reshape(b * e * 2, 1))


def receiver_context(layer, edge, node, topology, pairs):
    """Apply the original shared node kernel to sender-receiver contrasts before averaging."""
    g, r, s, n = pairs.graph, pairs.receiver, pairs.sender, pairs.node
    difference = edge[g, s] - edge[g, r]
    messages = layer.node_update(torch.cat((node[g, n], difference), -1))
    b, e, w = edge.shape
    pooled = edge.new_zeros((b * e * 2, w)).index_add(0, pairs.slot, messages)
    pooled = (pooled / pairs.count.clamp_min(1)).reshape(b, e, 2, w)
    u, v = topology.edge_index.unbind(1)
    endpoints = torch.stack((node.gather(1, u[..., None].expand(-1, -1, w)),
                             node.gather(1, v[..., None].expand(-1, -1, w))), 2)
    return (endpoints + pooled).unbind(2)


def propagate(layer, edge, node, topology, pairs=None):
    if pairs is None:
        return layer(edge, node, topology)
    hu, hv = receiver_context(layer, edge, node, topology, pairs)
    pair = torch.cat((edge, (hu + hv) * .5, (hu - hv).abs()), -1)
    edge_next = torch.where(topology.edge_mask[..., None], edge + layer.edge_update(pair), 0.)
    # Keep the original shared node update for context at the next layer.
    u, v = topology.edge_index.unbind(1)
    indices = torch.cat((u, v), 1)
    degree = edge.new_zeros(topology.node_mask.shape).scatter_add(1, indices,
                                                                 topology.edge_mask.repeat(1, 2).to(edge))
    expanded = indices[..., None].expand(-1, -1, edge.size(-1))
    mean = torch.zeros_like(node).scatter_add(1, expanded, torch.cat((edge, edge), 1))
    mean = mean / degree.clamp_min(1)[..., None]
    node_next = torch.where(topology.node_mask[..., None], node + layer.node_update(torch.cat((node, mean), -1)), 0.)
    return edge_next, node_next


@dataclass(frozen=True)
class BoundReceiverPolicy:
    policy: nn.Module
    weight: torch.Tensor
    pairs: NeighborPairs | None

    uses_perturbation = True
    observation_encoding = "bounded"
    pressure = "tangent"
    emergency_offset = 10.

    def __call__(self, observations, topology, hidden, chart, shares, initial):
        return self.policy(observations, topology, hidden, self.weight, self.pairs)


class ReceiverGNN(nn.Module):
    def __init__(self, mode, *, width=32):
        super().__init__()
        if mode not in ("mean", "compare"):
            raise ValueError(f"Unknown neighbor operator: {mode}")
        self.mode = mode
        self.edge_nom = _mlp(STATE_DIM, width, width)
        self.node_nom = _mlp(NODE_DIM, width, width)
        self.edge_fault = _mlp(PERTURB_DIM, width, width)
        self.node_fault = _mlp(PRESSURE_DIM, width, width)
        self.layers = nn.ModuleList(_EdgeNodeLayer(width) for _ in range(2))
        self.memory = nn.GRUCell(width, width)
        self.readout = nn.Linear(width, 1)
        nn.init.normal_(self.readout.weight, std=1e-3)
        nn.init.zeros_(self.readout.bias)

    def bind(self, topology, weight):
        weight = torch.as_tensor(weight, device=topology.edge_mask.device, dtype=self.readout.weight.dtype)
        if weight.ndim == 0:
            weight = weight.expand(topology.edge_mask.size(0))
        if weight.shape != topology.edge_mask.shape[:1] or not ((weight == 0.) | (weight == .5)).all():
            raise ValueError("The paired water tasks require one fixed weight of 0 or 0.5 per graph")
        return BoundReceiverPolicy(self, weight[:, None, None],
                                   NeighborPairs.make(topology) if self.mode == "compare" else None)

    def forward(self, obs, topology, hidden, weight, pairs, *, context=None, nominal_node_context=None,
                nominal_edge_context=None):
        if (pairs is None) != (self.mode == "mean"):
            raise ValueError("Neighbor metadata must match the selected operator")
        if obs.edge.size(-1) != STATE_DIM + PERTURB_DIM or obs.node.size(-1) != NODE_DIM + PRESSURE_DIM:
            raise ValueError("Expected split nominal and bounded tangent observations")
        eraw, nraw = obs.edge.to(self.readout.weight), obs.node.to(self.readout.weight)
        em, nm = topology.edge_mask[..., None], topology.node_mask[..., None]
        ez, nz = (encoder(raw).masked_fill(~mask, 0.) for encoder, raw, mask in (
            (self.edge_nom, eraw[..., :STATE_DIM], em), (self.node_nom, nraw[..., :NODE_DIM], nm)))
        if nominal_node_context is not None:
            nz = (nz + nominal_node_context).masked_fill(~nm, 0.)
        if nominal_edge_context is not None:
            if nominal_edge_context.shape != ez.shape:
                raise ValueError("Load context must have one hidden vector per edge")
            ez = (ez + nominal_edge_context).masked_fill(~em, 0.)
        if hasattr(self, 'service_paths'):
            node_signal, edge_signal = self.service_paths(obs.service_state, topology)
            nz, ez = nz + node_signal, ez + edge_signal
        ef, nf = (encoder(raw).masked_fill(~mask, 0.) for encoder, raw, mask in (
            (self.edge_fault, eraw[..., STATE_DIM:], em), (self.node_fault, nraw[..., NODE_DIM:], nm)))
        for layer in self.layers:
            ez, nz = propagate(layer, ez, nz, topology, pairs)
            ef, nf = propagate(layer, ef, nf, topology, pairs)
        edge = ez + weight * ef
        if hasattr(self, "global_service"):
            context = self.global_service(obs.service_margin, topology.free)
            if getattr(self, "context_sink", None) is not None:
                self.context_sink(context.detach(), edge.detach(), topology.edge_mask)
        if context is not None:
            edge = edge + context[:, None, :]
        h = torch.zeros_like(edge) if hidden is None else hidden
        h = self.memory(edge.flatten(0, 1), h.flatten(0, 1)).reshape_as(edge).masked_fill(~em, 0.)
        logit = self.readout(h)
        if hasattr(self, "reflex"):
            logit = logit + self.reflex(edge)
        action = 3. * logit.squeeze(-1).tanh()
        return torch.where(topology.edge_mask, action.double(), 0.), h
