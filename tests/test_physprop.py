"""Structural gates for the evolving physical propagation backbone."""

from dataclasses import replace
from statistics import median
import time

import pytest
import torch
from torch.func import functional_call

from src import hanoi_hydraulics as hw, physics
from src.box_softmax import box_softmax
from src.datasets import GraphBatch
from src.neural_physarum_v2 import (
    NeuralPhysarumV2, PhysPropLayer, PropagationMedium, rollout, uniform_native_shares,
)
from src.physical_observables import (
    PreparedTopology, hydraulic_batch, normalized_oriented_flow, observe, prepare_topology,
)
from test_neural_physarum_v2 import _chart, _linear, _permuted_padded, _tensor, _water, device


def policy(batch, *, backbone="physprop", mode="full", width=3, detach=False):
    torch.manual_seed(491)
    model = NeuralPhysarumV2(3, width=width, observation_encoding="bounded",
                             pressure="tangent" if isinstance(batch, hw.WaterNetworkBatch) else "legacy",
                             backbone=backbone, physprop_mode=mode, detach_physics_obs=detach)
    with torch.no_grad():
        model.readout.weight.mul_(40)
    return model.to(batch.lengths)


def fields(model, batch, x=None):
    chart, topo = _chart(batch), prepare_topology(batch)
    x = uniform_native_shares(chart) if x is None else x
    if isinstance(batch, hw.WaterNetworkBatch):
        batch = hydraulic_batch(batch, topo)
    action_inputs = observe(x, chart, batch, topo, perturb=True, encoding="bounded", pressure=model.pressure,
                            propagation_medium=True)
    return action_inputs, topo, chart, x


def action(model, batch):
    obs, topo, chart, x = fields(model, batch)
    a, h = model(obs, topo, None, chart, x, x)
    return a, h, obs


def linear_components(device):
    # Two cycles and an isolated zero-demand node. Gauge choices must not enter propagation.
    return GraphBatch(_tensor([[[0, 1, 2, 3, 4, 5], [1, 2, 0, 4, 5, 3]]], device, torch.long),
                      _tensor([[1., 1.4, 1.7, 1.6, 2., 2.2]], device), torch.zeros(1, 7, 2, device=device),
                      _tensor([[[1., 0.], [0., -1.], [-1., 1.], [2., 0.], [-2., 1.], [0., -1.], [0., 0.]]], device),
                      torch.ones(1, 7, dtype=torch.bool, device=device),
                      torch.ones(1, 6, dtype=torch.bool, device=device), _tensor([12.], device))


def permute_nodes(batch, order):
    inverse = torch.argsort(order)
    changes = dict(edge_index=inverse[batch.edge_index], node_mask=batch.node_mask[:, order])
    if isinstance(batch, hw.WaterNetworkBatch):
        return replace(batch, **changes, demands=batch.demands[:, :, order], res_idx=inverse[batch.res_idx],
                       res_mask=batch.res_mask[:, order], res_heads_node=batch.res_heads_node[:, order],
                       elevations=batch.elevations[:, order])
    return replace(batch, **changes, demands=batch.demands[:, order], coords=batch.coords[:, order])


def test_p1_node_permutation(device):
    for batch in (linear_components(device), _water(device)):
        model = policy(batch)
        order = torch.randperm(batch.node_mask.size(1), generator=torch.Generator().manual_seed(41)).to(device)
        original = action(model, batch)
        permuted = action(model, permute_nodes(batch, order))
        for before, after in zip(original[:2], permuted[:2]):
            assert (before - after).abs().max() < 1e-12


def test_p2_flip_half_edges(device):
    for batch in (_linear(device), _water(device)):
        model = policy(batch)
        count = batch.edge_mask.size(-1)
        subset = torch.randperm(count, generator=torch.Generator().manual_seed(302))[:count // 2].to(device)
        edges = batch.edge_index.clone()
        edges[:, :, subset] = edges[:, [1, 0]][:, :, subset]
        a, h, obs = action(model, batch)
        af, hf, flipped = action(model, replace(batch, edge_index=edges))
        assert (af - a).abs().max() < 1e-12 and (hf - h).abs().max() < 1e-12
        torch.testing.assert_close(flipped.unit_flow[..., subset], -obs.unit_flow[..., subset], atol=1e-12, rtol=0)
        assert obs.unit_flow.abs().max() > .1


def test_p3_scaling_and_extreme_real_hydraulics(device):
    batch = _linear(device)
    model = policy(batch)
    a, _, obs = action(model, batch)
    for other in (replace(batch, lengths=batch.lengths * 10, budget=batch.budget * 10),
                  replace(batch, demands=batch.demands * 10)):
        assert (action(model, other)[0] - a).abs().max() < 1e-10
    layer = model.layers[0]
    topo = prepare_topology(batch)
    edge, node = model.edge_encoder(obs.edge), model.node_encoder(obs.node)
    medium = PropagationMedium.construct(topo, obs.conductance, obs.boundary)
    scaled = PropagationMedium.construct(topo, obs.conductance * 10, obs.boundary)
    assert (medium.matrix(*layer.scales()) - scaled.matrix(*layer.scales())).abs().max() < 1e-10
    raw = _tensor([[[.2, -.6], [2., 1.]]], device).repeat(1, 1, edge.size(1))[:, :, :edge.size(1)]
    rms = (raw.square().mean(1) + 1e-14).sqrt()
    unit = normalized_oriented_flow(raw, rms, topo.edge_mask)
    for m, q in ((scaled, unit), (medium, normalized_oriented_flow(raw * 10, rms * 10, topo.edge_mask))):
        for x, y in zip(layer(edge, node, topo, medium, unit), layer(edge, node, topo, m, q)):
            assert (x - y).abs().max() < 1e-10

    batch = _water(device)
    # A nearly closed pipe that leaves connected alternate paths creates real tangent contrast.
    lengths = batch.lengths.clone()
    lengths[0, 0] *= 1e13
    batch = replace(batch, lengths=lengths, budget=hw.HANOI_COST_COEFF * lengths.sum(-1) * .57**hw.HANOI_COST_GAMMA)
    chart = _chart(batch)
    wobs, topo, _, _ = fields(policy(batch), batch, uniform_native_shares(chart))
    w = wobs.conductance
    assert (w.max() / w.min()).item() > 1e8
    wm = PropagationMedium.construct(topo, w, wobs.boundary)
    k, g = layer.scales()
    msrc = torch.linspace(-1, 1, 3 * 4, device=device, dtype=torch.float64).reshape(1, 3, 4, 1)
    current = w[:, None, None, :, None] * wobs.unit_flow[:, None, :, :, None].expand(-1, 3, -1, -1, -1)
    mono, dip = wm.fields(k, g, msrc, current)
    gradient = torch.einsum("ben,bgnsc->bgsec", wm.incidence, dip)
    assert torch.isfinite(mono).all() and torch.isfinite(gradient).all()
    assert mono.abs().max() <= 1. and gradient.abs().max() <= 2 / PhysPropLayer.kappa_min
    eig = torch.linalg.eigvalsh(wm.matrix(k, g))
    assert (eig[..., 0] >= k - 1e-12).all() and (eig[..., -1] <= 2 + k + g + 1e-12).all()


def unit_medium(edges, device, *, reservoir=None):
    n = 1 + max(max(edge) for edge in edges)
    e = len(edges)
    b = torch.zeros(1, n, dtype=torch.bool, device=device)
    if reservoir is not None:
        b[0, reservoir] = True
    em = torch.ones(1, e, dtype=torch.bool, device=device)
    topo = PreparedTopology(_tensor([edges], device, torch.long).transpose(1, 2), em,
                            torch.ones_like(b), b, em)
    return PropagationMedium.construct(topo, em.double(), b)


def test_p4_raw_and_aligned_long_range(device):
    ring = unit_medium([(i, (i + 1) % 8) for i in range(8)] + [(2, 8), (8, 9)], device)
    pulse = torch.zeros(1, 1, 2, 10, 1, dtype=torch.float64, device=device)
    pulse[:, :, 0, 0] = 1.
    pulse[:, :, 1, 0] = -1.
    no_mono = torch.zeros(1, 1, 10, 1, dtype=torch.float64, device=device)
    jumps = []
    for k in (.03, .005, 1e-6):
        _, dip = ring.fields(_tensor([k], device), _tensor([0.], device), no_mono, pulse)
        raw = torch.einsum("ben,bgnsc->bgsec", ring.incidence, dip)[0, 0, :, :, 0]
        assert raw[0, 4].abs() > 5 * raw[0, 8:].abs().max()
        assert raw[0, 4].abs() > .09
        aligned = (raw * _tensor([[.7], [-.7]], device)).mean(0)
        assert aligned[4].abs() > .06 and torch.allclose(raw[0], -raw[1])
        jumps.append(raw[0, 8:].abs().max().item())
    assert jumps[2] < 1e-5 < jumps[1] < jumps[0]

    tree = unit_medium([(i, i + 1) for i in range(6)] + [(2, 7), (7, 8)], device, reservoir=0)
    source = torch.zeros(1, 1, 9, 1, dtype=torch.float64, device=device)
    source[0, 0, 6] = 1.
    mono, _ = tree.fields(_tensor([.03], device), _tensor([2.], device), source, None)
    raw = torch.einsum("ben,bgnc->bgec", tree.incidence, mono).flatten()
    assert (raw[:6] < -.01).all() and raw[6:].abs().max() < .25 * raw[:6].abs().min()
    assert (raw[:6] * .7 < -.007).all()


def test_p5_rollout_gradients_and_medium(device):
    for batch in (_linear(device), _water(device)):
        model = policy(batch)
        chart = _chart(batch)
        weights = torch.linspace(.4, 1.7, chart.edge_mask.size(1), device=device, dtype=torch.float64)
        params = dict(model.named_parameters())
        keys = [name for name in params if name.endswith(("theta_kappa", "theta_gamma"))]

        class Forward(torch.nn.Module):
            def __init__(self, p):
                super().__init__()
                self.policy = p

            def forward(self, z):
                x = box_softmax(z, chart)
                trace = rollout(self.policy, chart, batch, steps=2, initial=x)
                return (trace.shares[-1] * weights).sum()

        p = Forward(model)
        z = uniform_native_shares(chart).log().detach().requires_grad_()
        def output(z, *scales):
            return functional_call(p, {"policy." + key: value for key, value in zip(keys, scales)}, (z,))
        args = (z, *(params[key] for key in keys))
        assert torch.autograd.gradcheck(output, args, eps=1e-5, atol=2e-8, rtol=2e-3)
        grads = torch.autograd.grad(output(*args), args)
        for key, grad in zip(keys, grads[1:]):
            if key.endswith("theta_gamma") and not isinstance(batch, hw.WaterNetworkBatch):
                assert grad.count_nonzero() == 0
            else:
                assert grad.norm() > 1e-9, (key, grad)
        _, topo, _, _ = fields(model, batch)
        rhs = torch.linspace(-.7, 1.3, 3 * topo.node_mask.size(-1), device=device,
                             dtype=torch.float64).reshape(1, 3, -1, 1)
        k, g = (x.detach() for x in model.layers[0].scales())
        def matrix_only(logits):
            current = box_softmax(logits, chart)
            obs, _, _, _ = fields(model, batch, current)
            m = PropagationMedium.construct(topo, obs.conductance, obs.boundary)
            return (rhs * torch.cholesky_solve(rhs, torch.linalg.cholesky(m.matrix(k, g)))).sum()
        assert torch.autograd.grad(matrix_only(z), z)[0].norm() > 1e-7
        assert torch.autograd.gradcheck(matrix_only, (z,), eps=1e-5, atol=2e-8, rtol=2e-3)


def test_p5_padding_binding_cost_and_controls(device, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Scoring or adjoint entered the forward rollout")
    for owner, name in ((hw, "compute_hanoi_objective"), (hw, "_implicit_backward"),
                        (hw, "compute_nonlinear_n1_resilience"), (physics, "compute_n_minus_1_dissipation")):
        if hasattr(owner, name):
            monkeypatch.setattr(owner, name, forbidden)
    monkeypatch.setattr(hw._ImplicitHazenWilliamsFn, "backward", staticmethod(forbidden))
    for batch in (linear_components(device), _water(device)):
        gnn, model = (policy(batch, backbone=name, width=32) for name in ("gnn", "physprop"))
        for name, p in model.state_dict().items():
            if not name.startswith("layers."):
                assert torch.equal(p, gnn.state_dict()[name])
        assert sum(p.numel() for p in model.layers[0].parameters()) == 7710
        obs, topo, chart, x = fields(model, batch)
        assert topo.full_incidence(torch.float64).sum(-1).count_nonzero() == 0
        assert topo.incidence(torch.float64).sum(-1).count_nonzero() > 0
        with pytest.raises(ValueError, match="positive finite conductance"):
            PropagationMedium.construct(topo, -obs.conductance, obs.boundary)
        with pytest.raises(ValueError, match="requires conductance"):
            model(replace(obs, conductance=None), topo, None, chart, x, x)
        with torch.no_grad(), hw.track_gga_calls() as calls:
            trace = rollout(model, chart, batch)
        assert calls.total_calls == (15 if isinstance(batch, hw.WaterNetworkBatch) else 0)
        assert calls.n1_calls == 0
        for x in trace.shares:
            chart.require_feasible(x, atol=1e-12)
        padded, _, _ = _permuted_padded(batch)
        obs, topo, chart, x = fields(model, padded)
        corrupt = replace(obs,
            edge=obs.edge.masked_fill(~topo.edge_mask[..., None], float("nan")),
            node=obs.node.masked_fill(~topo.node_mask[..., None], float("nan")),
            conductance=obs.conductance.masked_fill(~topo.edge_mask, float("nan")),
            unit_flow=obs.unit_flow.masked_fill(~topo.edge_mask[:, None], float("nan")),
            boundary=obs.boundary.masked_fill(~topo.node_mask, float("nan")))
        for before, after in zip(model(obs, topo, None, chart, x, x), model(corrupt, topo, None, chart, x, x)):
            assert torch.equal(before, after)
        for mode in ("monopole", "frozen_medium"):
            ablation = policy(batch, mode=mode, width=32)
            medium_records = []
            handle = ablation.layers[0].register_forward_pre_hook(
                lambda _, values: medium_records.append(values[3].weight))
            with torch.no_grad():
                ablated = rollout(ablation, _chart(batch), batch, steps=3)
            handle.remove()
            if mode == "frozen_medium":
                assert all(torch.equal(w, medium_records[0]) for w in medium_records)
            assert not torch.equal(ablated.actions[-1], trace.actions[2])
    with pytest.raises(ValueError, match="rung 3"):
        NeuralPhysarumV2(2, backbone="physprop")


@torch.no_grad()
def test_p5_record_single_step_cost(device):
    sync = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else lambda: None
    for domain, batch in (("linear", _linear(device)), ("water", _water(device))):
        chart, topology = _chart(batch), prepare_topology(batch)
        models = [policy(batch, backbone=name, width=32).eval() for name in ("gnn", "physprop")]
        times = [[], []]
        for i in range(8):
            for j in (i % 2, 1 - i % 2):
                sync()
                started = time.perf_counter()
                rollout(models[j], chart, batch, steps=1, topology=topology)
                sync()
                if i:
                    times[j].append(time.perf_counter() - started)
        base, phys = map(median, times)
        params = [sum(p.numel() for p in m.parameters()) for m in models]
        print(f"P5 {device} {domain}: params={params}; single_step_seconds={[base, phys]}; ratio={phys/base:.4f}")
