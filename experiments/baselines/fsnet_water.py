"""Graph water adapter for the author's unmodified FSNet feasibility layer."""

import importlib.util
from decimal import Decimal, localcontext
from pathlib import Path

import torch
from torch import nn

from src.box_softmax import box_softmax
from src.determinism import sha256_file
from src.hanoi_hydraulics import _compute_resistance_coeff, _headloss_and_deriv_q, solve_hazen_williams
from src.neural_physarum_v2 import _EdgeNodeLayer, _mlp, uniform_native_shares
from src.physical_observables import (
    NODE_DIM, PERTURB_DIM, PRESSURE_DIM, STATE_DIM, hydraulic_batch, observe, prepare_topology,
)


AUTHOR_COMMIT = "826457df85302da8c7553977ce74a4ee18d1b362"
AUTHOR_SOLVER_SHA256 = "7a8ae7c2d82621ca24ef615a3d7c810a0103454080ebb25bde07caf280c93a1c"
SOLVER = dict(max_iter=50, memory=30, scale=1., val_tol=1e-13, grad_tol=1e-9)
DIFF_ITERS = 5
DISTANCE_WEIGHT = 5.


def load_author_solver(path: Path):
    if sha256_file(path) != AUTHOR_SOLVER_SHA256:
        raise ValueError("FSNet feasibility solver fingerprint differs from pinned author source")
    spec = importlib.util.spec_from_file_location("bioai_fsnet_upstream_lbfgs", path)
    if spec is None or spec.loader is None:
        raise ImportError("Author solver is not an importable Python file")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _decimal_row(logits, lo, hi):
    """Rare large-range root: subtract the multiplier before ordinary precision is lost."""
    z, lower, upper = ([Decimal.from_float(x) for x in row] for row in (logits, lo, hi))
    digits = max(0, max(x.adjusted() for x in z if x != 0)) if any(z) else 0
    with localcontext() as ctx:
        ctx.prec = max(52, digits + 48)
        if sum(lower) >= 1:
            return [float(x) for x in lower]
        if sum(upper) <= 1:
            return [float(x) for x in upper]
        log_lo, log_hi = [[v.ln() for v in row] for row in (lower, upper)]
        left = min(a - b for a, b in zip(z, log_hi, strict=True))
        right = max(a - b for a, b in zip(z, log_lo, strict=True))
        for _ in range((digits + 52) * 4):
            root = (left + right) / 2
            gap = [a - root for a in z]
            mass = [l if q <= ll else u if q >= lu else q.exp()
                    for q, l, u, ll, lu in zip(gap, lower, upper, log_lo, log_hi, strict=True)]
            error = sum(mass) - 1
            if abs(error) < Decimal("1e-26"):
                return [float(x) for x in mass]
            if error > 0:
                left = root
            else:
                right = root
        raise FloatingPointError("High-precision material root did not close")


def _chart_value(logits, chart):
    try:
        return box_softmax(logits, chart)
    except FloatingPointError:
        if not torch.where(chart.edge_mask, logits.isfinite(), True).all():
            raise
        # Heavy L-BFGS trial logits can make the shared multiplier unresolvable
        # at double precision. Re-evaluate the same equation, not a clipped logit.
        out = torch.zeros_like(logits)
        active = chart.edge_mask
        for i in range(out.size(0)):
            row = active[i]
            exact = _decimal_row(logits[i, row].tolist(), chart.lower[i, row].tolist(),
                                 chart.upper[i, row].clamp_max(1.).tolist())
            out[i, row] = out.new_tensor(exact)
        chart.require_feasible(out, atol=1e-12)
        return out


def chart_second_order(logits, chart):
    """Use the exact BoxSoftmax value and its closed-form, fixed-active-set jet."""
    x = _chart_value(logits.detach(), chart)
    if not torch.is_grad_enabled() or not logits.requires_grad:
        return x
    live = chart.edge_mask
    free = live & (x > chart.lower) & (x < chart.upper.clamp_max(1.))
    remainder = 1. - torch.where(free, 0., x).sum(-1, keepdim=True)
    z = logits.masked_fill(~free, -torch.inf)
    z = torch.where(free.any(-1, keepdim=True), z, 0.)
    free_share = torch.where(free, remainder * z.softmax(-1), 0.)
    return x + (free_share - free_share.detach())


def water_shares(logits, chart):
    """Keep the stock first-order VJP when the ordinary chart resolves."""
    try:
        return box_softmax(logits, chart)
    except FloatingPointError:
        return chart_second_order(logits, chart)


def hydraulic_heads_jet(diameter, graph, topology):
    """Reattach the converged hydraulic root up to second order."""
    with torch.no_grad():
        state = solve_hazen_williams(diameter, graph)
    if not torch.is_grad_enabled() or not diameter.requires_grad:
        return state["H"]
    h, q = state["H"], state["Q"]
    # At a root the Newton map has zero state Jacobian. Two applications
    # recover the first and second implicit derivatives from detached state.
    incidence = topology.full_incidence(h.dtype)
    free = topology.free.to(h)
    grounded = incidence * free[:, None]
    r = _compute_resistance_coeff(diameter, graph.lengths, graph.roughness, topology.edge_mask)
    for _ in range(2):
        loss, _, g = _headloss_and_deriv_q(q, r, topology.edge_mask)
        edge_res = loss - h.bmm(incidence.transpose(-1, -2))
        mass = (q.bmm(grounded) + graph.demands) * free[:, None]
        rhs = -mass + (g * edge_res).bmm(grounded)
        j = grounded[:, None].transpose(-1, -2) @ (g[..., None] * grounded[:, None])
        j = j + torch.diag_embed(1. - free)[:, None]
        step_h = torch.linalg.solve(j, rhs.unsqueeze(-1)).squeeze(-1) * free[:, None]
        h = h + step_h
        q = q + g * (step_h.bmm(incidence.transpose(-1, -2)) - edge_res)
    return state["H"] + (h - h.detach())


class GraphWarmStart(nn.Module):
    """One-shot variable-size predictor, with only initial public observations."""

    def __init__(self, width=32):
        super().__init__()
        self.edge = _mlp(STATE_DIM + PERTURB_DIM, width, width)
        self.node = _mlp(NODE_DIM + PRESSURE_DIM, width, width)
        self.layers = nn.ModuleList(_EdgeNodeLayer(width) for _ in range(2))
        self.output = nn.Linear(width, 1)
        nn.init.normal_(self.output.weight, std=1e-3)
        nn.init.zeros_(self.output.bias)

    def forward(self, graph, chart, emergency_offset, *, topology=None, clean=None):
        if topology is None:
            topology = prepare_topology(graph)
        if clean is None:
            clean = hydraulic_batch(graph, topology)
        initial = uniform_native_shares(chart)
        with torch.no_grad():
            obs = observe(initial, chart, clean, topology, perturb=True, encoding="bounded",
                          pressure="tangent", emergency_offset=emergency_offset)
        edge = torch.where(topology.edge_mask[..., None], self.edge(obs.edge), 0.)
        node = torch.where(topology.node_mask[..., None], self.node(obs.node), 0.)
        for layer in self.layers:
            edge, node = layer(edge, node, topology)
        delta = 3. * self.output(edge).squeeze(-1).tanh()
        return torch.where(topology.edge_mask, torch.where(topology.edge_mask, initial, 1.).log() + delta, 0.)


class WaterRepair:
    """Hydraulic equality is solved, material equality is charted, pressure is repaired."""

    def __init__(self, chart, graph, topology, *, second_order):
        self.chart, self.graph, self.topology = chart, graph, topology
        self.second_order = second_order
        self.threshold = graph.effective_h_min(dtype=graph.lengths.dtype)
        high = graph.effective_res_heads(dtype=graph.lengths.dtype).masked_fill(~topology.fixed, -torch.inf).amax(-1)
        low = self.threshold.masked_fill(~topology.free, torch.inf).amin(-1)
        self.scale = torch.where(topology.free.any(-1), (high - low).abs().clamp_min(1.), 1.)

    def eq_resid(self, _, y):
        return y[:, :0]

    def ineq_resid(self, _, y):
        mapping = chart_second_order if self.second_order else water_shares
        shares = mapping(y, self.chart)
        native = self.chart.to_native(shares)
        h = (hydraulic_heads_jet(native, self.graph, self.topology) if self.second_order
             else solve_hazen_williams(native, self.graph)["H"])
        violation = (self.threshold[:, None] - h) / self.scale[:, None, None]
        return torch.where(self.topology.free[:, None], violation.clamp_min(0.), 0.).flatten(1)


def predictor_and_repair(model, graph, adapter, author, *, train):
    chart, topology = adapter.coordinates(graph), prepare_topology(graph)
    clean = hydraulic_batch(graph, topology)
    y0 = model(graph, chart, adapter.n1_h_min_offset, topology=topology, clean=clean)
    problem = WaterRepair(chart, clean, topology, second_order=train)
    cfg = author.LBFGSConfig(**SOLVER)
    if train:
        y1 = author.hybrid_lbfgs_solve(None, y0, problem, max_diff_iter=DIFF_ITERS, config=cfg)
    else:
        y1 = author.nondiff_lbfgs_solve(None, y0, problem, config=cfg)
    return y0, y1, chart, problem
