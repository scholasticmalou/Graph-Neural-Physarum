"""Faithful graph linear adapter for the unmodified NeurIPS 2025 FSNet feasibility layer.

Upstream reference:
- Repository: https://github.com/MOSSLab-MIT/FSNet (MIT License)
- Pinned commit: 826457df85302da8c7553977ce74a4ee18d1b362
- Pinned solver: utils/lbfgs.py (SHA-256 7a8ae7c2d82621ca24ef615a3d7c810a0103454080ebb25bde07caf280c93a1c)

Unlike the legacy `FSNet-style` heuristic in `src/modern_baselines.py`, this adapter
runs the unmodified author `hybrid_lbfgs_solve` (training) and `nondiff_lbfgs_solve`
(evaluation) directly on the material equality (sum x_e = 1) and box inequality
(lower_e <= x_e <= upper_e) residuals, with the exact FSNet projection-distance loss.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from experiments.baselines.fsnet_water import AUTHOR_COMMIT, AUTHOR_SOLVER_SHA256, load_author_solver
from src.material_coordinates import MaterialCoordinates
from src.neural_physarum_v2 import _EdgeNodeLayer, _mlp, uniform_native_shares
from src.physical_observables import NODE_DIM, PERTURB_DIM, STATE_DIM, observe, prepare_topology

LINEAR_SOLVER = dict(max_iter=100, memory=30, scale=1.0, val_tol=1e-26, grad_tol=1e-14)
LINEAR_DIFF_ITERS = 5
LINEAR_DISTANCE_WEIGHT = 5.0


class GraphFSNetLinear(nn.Module):
    """One-shot variable-size GNN predicting raw unconstrained shares before author L-BFGS."""

    def __init__(self, width: int = 32, *, full_interval: bool = False):
        super().__init__()
        self.full_interval = full_interval
        self.edge = _mlp(STATE_DIM + PERTURB_DIM, width, width)
        self.node = _mlp(NODE_DIM, width, width)
        self.layers = nn.ModuleList(_EdgeNodeLayer(width) for _ in range(2))
        self.output = nn.Linear(width, 1)
        nn.init.normal_(self.output.weight, std=1e-3)
        nn.init.zeros_(self.output.bias)

    def forward(self, graph, chart: MaterialCoordinates, *, topology=None, uncapped=False) -> torch.Tensor:
        if topology is None:
            topology = prepare_topology(graph)
        initial = uniform_native_shares(chart)
        with torch.no_grad():
            obs = observe(initial, chart, graph, topology, perturb=True, encoding="bounded", pressure="legacy")
        edge = torch.where(topology.edge_mask[..., None], self.edge(obs.edge), 0.0)
        node = torch.where(topology.node_mask[..., None], self.node(obs.node), 0.0)
        for layer in self.layers:
            edge, node = layer(edge, node, topology)
        active_count = topology.edge_mask.sum(dim=-1, keepdim=True).to(initial.dtype).clamp_min(1.0)
        score = self.output(edge).squeeze(-1)
        if self.full_interval:
            # FSNet sigmoid + scale_full, with a fixed origin at the initial physical design.
            # Padding has no interval. The total budget is still enforced by author L-BFGS.
            lo = chart.lower.masked_fill(~chart.edge_mask, 0.)
            hi = chart.upper.clamp_max(1.).masked_fill(~chart.edge_mask, 1.)
            base = initial.masked_fill(~chart.edge_mask, .5)
            origin = (base-lo).log() - (hi-base).log()
            if not torch.isfinite(origin).all():
                raise ValueError("Expected an interior starting design")
            raw = lo + (hi-lo) * torch.sigmoid(score+origin)
            return raw.masked_fill(~chart.edge_mask, 0.)
        delta = (2.0 / active_count) * (score if uncapped else score.tanh())
        return torch.where(topology.edge_mask, initial + delta, 0.0)


class LinearMaterialRepair:
    """Equality (budget sum = 1) and box inequality (lower <= y <= upper) residuals for FSNet."""

    def __init__(self, chart: MaterialCoordinates):
        self.mask = chart.edge_mask
        self.lower = torch.where(self.mask, chart.lower.double(), 0.0)
        self.upper = torch.where(self.mask, chart.upper.double().clamp_max(1.0), 0.0)

    def eq_resid(self, _, y: torch.Tensor) -> torch.Tensor:
        total = torch.where(self.mask, y, 0.0).sum(dim=-1, keepdim=True)
        return total - 1.0

    def ineq_resid(self, _, y: torch.Tensor) -> torch.Tensor:
        lo = torch.where(self.mask, (self.lower - y).clamp_min(0.0), 0.0)
        hi = torch.where(self.mask, (y - self.upper).clamp_min(0.0), 0.0)
        return torch.cat((lo, hi), dim=-1)


def max_material_violation(shares: torch.Tensor, chart: MaterialCoordinates) -> torch.Tensor:
    mask = chart.edge_mask
    eq_err = (torch.where(mask, shares, 0.0).sum(dim=-1) - 1.0).abs()
    lo_err = torch.where(mask, (chart.lower - shares).clamp_min(0.0), 0.0).amax(dim=-1)
    hi_err = torch.where(mask, (shares - chart.upper.clamp_max(1.0)).clamp_min(0.0), 0.0).amax(dim=-1)
    pad_err = torch.where(~mask, shares.abs(), 0.0).amax(dim=-1) if (~mask).any() else torch.zeros_like(eq_err)
    return torch.maximum(torch.maximum(eq_err, pad_err), torch.maximum(lo_err, hi_err))


def predict_and_repair_linear(
    model: GraphFSNetLinear,
    graph,
    chart: MaterialCoordinates,
    author,
    *,
    train: bool,
    topology=None,
) -> tuple[torch.Tensor, torch.Tensor, LinearMaterialRepair]:
    y0 = model(graph, chart, topology=topology)
    problem = LinearMaterialRepair(chart)
    cfg = author.LBFGSConfig(**LINEAR_SOLVER)
    if train:
        y1 = author.hybrid_lbfgs_solve(None, y0, problem, max_diff_iter=LINEAR_DIFF_ITERS, config=cfg)
    else:
        y1 = author.nondiff_lbfgs_solve(None, y0, problem, config=cfg)
    return y0, y1, problem


__all__ = [
    "AUTHOR_COMMIT",
    "AUTHOR_SOLVER_SHA256",
    "LINEAR_DIFF_ITERS",
    "LINEAR_DISTANCE_WEIGHT",
    "LINEAR_SOLVER",
    "GraphFSNetLinear",
    "LinearMaterialRepair",
    "load_author_solver",
    "max_material_violation",
    "predict_and_repair_linear",
]
