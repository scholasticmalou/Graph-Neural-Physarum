"""Phase 0 gates N1–N7 for the state-driven material adaptation law."""

from dataclasses import replace
import os

import pytest
import torch
from torch.func import functional_call
from unittest.mock import patch

from experiments.run_neural_physarum_v2 import _loss_for_states, _score
from src import generalized_physarum, hanoi_hydraulics as hw, physics
from src.box_softmax import box_softmax
from src.datasets import GraphBatch, generate_delaunay_dataset
from src.determinism import enable_strict_determinism
from src.generalized_physarum import build_twin_rung_counterexample
from src.material_coordinates import MaterialCoordinates
from src.neural_physarum_v2 import NeuralPhysarumV2, rollout, uniform_native_shares
from src.physical_observables import (
    _closure_gain, _nonlinear_fault_states, _tangent_system, closure_response, hydraulic_batch, linear_state, observe,
    prepare_topology, transfer_impedance,
)


@pytest.fixture(scope="module")
def device():
    enable_strict_determinism(804)
    torch.set_num_threads(1)
    return torch.device(os.environ.get("NP_V2_TEST_DEVICE", "cpu"))


def _tensor(data, device, dtype=torch.float64):
    return torch.tensor(data, dtype=dtype, device=device)


def _chart(batch):
    if isinstance(batch, hw.WaterNetworkBatch):
        return MaterialCoordinates(batch.lengths, batch.budget, batch.edge_mask, hw.HANOI_COST_GAMMA,
                                   hw.HANOI_D_MIN, hw.HANOI_D_MAX, hw.HANOI_COST_COEFF)
    return MaterialCoordinates(batch.lengths, batch.budget, batch.edge_mask, 0.5, 1e-4)


def _linear(device):
    return generate_delaunay_dataset(1, 8, 8, seed=72, regime="multicommodity_fullcover",
                                     num_scenarios=8, dtype=torch.float64).to(device)


def _water(device):
    edges = _tensor([[[0, 0, 1, 1, 2, 0], [1, 2, 2, 3, 3, 3]]], device, torch.long)
    lengths = _tensor([[100., 190., 110., 160., 120., 200.]], device)
    nm = torch.ones((1, 4), dtype=torch.bool, device=device)
    em = torch.ones_like(lengths, dtype=torch.bool)
    budget = hw.HANOI_COST_COEFF * lengths.sum(-1) * 0.57**hw.HANOI_COST_GAMMA
    return hw.WaterNetworkBatch(
        edges, lengths, torch.full_like(lengths, 125.), _tensor([[[0., .014, .019, 0.]]], device),
        _tensor([0], device, torch.long), _tensor([52.], device), _tensor([20.], device), budget,
        nm, em, em.clone(), res_mask=_tensor([[True, False, False, True]], device, torch.bool),
        res_heads_node=_tensor([[52., 0., 0., 51.8]], device), elevations=_tensor([[0., 7., 8., 0.]], device),
    )


def _model(device, *, detach=False, width=3):
    torch.manual_seed(374)
    model = NeuralPhysarumV2(3, width=width, detach_physics_obs=detach,
                             observation_encoding="bounded").to(device=device, dtype=torch.float64)
    with torch.no_grad():
        model.readout.weight.mul_(30.)
    return model


def test_n1_box_softmax(device):
    mask = torch.ones((1, 4), dtype=torch.bool, device=device)
    chart = MaterialCoordinates(_tensor([[1., 1., 1., 1.]], device), _tensor([1.], device), mask, 1., .1, .45)
    for row in ([0., .1, -.1, 0.], [1.6, .25, .1, 0.], [4., -5., -4., 0.]):
        z = _tensor([row], device).requires_grad_()
        result = box_softmax(z, chart)
        assert (result.sum(-1) - 1.).abs().max() < 1e-12
        assert ((result >= chart.lower) & (result <= chart.upper)).all()
        torch.testing.assert_close(result, box_softmax(z + 100., chart), rtol=0, atol=1e-13)
        assert torch.autograd.gradcheck(lambda logits: box_softmax(logits, chart), (z,), atol=1e-8)
    two = MaterialCoordinates(_tensor([[1., 1.]], device), _tensor([1.], device), mask[:, :2], 1., .1, .9)
    z = _tensor([[20., 0.]], device).requires_grad_()
    pinned = box_softmax(z, two)
    torch.testing.assert_close(pinned, _tensor([[.9, .1]], device), rtol=0, atol=1e-13)
    assert torch.autograd.gradcheck(lambda logits: box_softmax(logits, two), (z,), atol=1e-8)
    moved = box_softmax(pinned.log() + _tensor([[-1., 1.]], device), two)
    assert (moved > two.lower).all() and (moved < two.upper).all()
    assert box_softmax(pinned.log(), two).sub(pinned).abs().max() < 1e-12
    with pytest.raises(ValueError, match="nonempty feasible"):
        MaterialCoordinates(two.lengths, two.budget, two.edge_mask, 1., .6, .9)
    with pytest.raises(ValueError, match="finite"):
        box_softmax(_tensor([[float("nan"), 0.]], device), two)


def test_n2_objective_free_rollout(device, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Objective code entered the physical adaptation path")

    monkeypatch.setattr(physics, "compute_n_minus_1_dissipation", forbidden)
    monkeypatch.setattr(generalized_physarum, "compute_transfer_impedance_quantities", forbidden)
    monkeypatch.setattr(hw, "compute_hanoi_objective", forbidden)
    monkeypatch.setattr(hw, "compute_nonlinear_n1_resilience", forbidden)
    with torch.no_grad():
        for batch in (_linear(device), _water(device)):
            chart = _chart(batch)
            trace = rollout(_model(device), chart, batch)
            assert len(trace.shares) == 16
            for x in trace.shares:
                chart.require_feasible(x, atol=1e-12)
            assert torch.linalg.vector_norm(trace.shares[-1] - trace.shares[0]) > 1e-7


def test_n3_twin_rung_and_direct_closure(device):
    batch, which = build_twin_rung_counterexample(device=device)
    chart, topo = _chart(batch), prepare_topology(batch)
    x = uniform_native_shares(chart)
    base = observe(x, chart, batch, topo, perturb=False)
    perturbed = observe(x, chart, batch, topo, perturb=True)
    a, b = which["e_A"], which["e_B"]
    torch.testing.assert_close(base.edge[0, a], base.edge[0, b], rtol=0, atol=1e-7)
    assert perturbed.edge[0, a, 7] - perturbed.edge[0, b, 7] > 5
    bounded = observe(x, chart, batch, topo, perturb=True, encoding="bounded")
    torch.testing.assert_close(bounded.edge[0, a, :5], bounded.edge[0, b, :5], rtol=0, atol=1e-7)
    assert bounded.edge[0, a, 7] - bounded.edge[0, b, 7] > .5
    torch.testing.assert_close(bounded.nominal_rms, perturbed.nominal_rms)
    torch.testing.assert_close(bounded.perturbed_rms, perturbed.perturbed_rms)
    native = chart.to_native(x)
    state = linear_state(native, batch, topo, transfer=True)
    c = transfer_impedance(state.weight[:, None], topo, state.inverse)
    fault, pairs, _ = closure_response(state.flow, state.weight[:, None], c, topo)
    for f in (0, 5):
        failed = native.clone()
        failed[0, f] = 0
        direct = physics.solve_kirchhoff(failed, batch.lengths, batch.edge_index, batch.demands,
                                        batch.node_mask, batch.edge_mask)["flows"].transpose(1, 2)
        comparison = pairs[0, :, f]
        torch.testing.assert_close(fault[0, :, comparison, f], direct[0, :, comparison], rtol=0, atol=1e-12)

    disconnected = GraphBatch(
        _tensor([[[0, 2], [1, 3]]], device, torch.long), _tensor([[1., 2.]], device),
        _tensor([[[0., 0.]] * 4], device), _tensor([[[1.], [-1.], [2.], [-2.]]], device),
        torch.ones((1, 4), dtype=torch.bool, device=device), torch.ones((1, 2), dtype=torch.bool, device=device),
        _tensor([3.], device),
    )
    top = prepare_topology(disconnected)
    state = linear_state(torch.ones_like(disconnected.lengths), disconnected, top, transfer=True)
    torch.testing.assert_close(state.flow, _tensor([[[1., 2.]]], device))
    assert top.fixed.sum() == 2 and not top.admissible_closure.any()
    with pytest.raises(physics.InfeasibleFlowError, match="unbalanced"):
        prepare_topology(replace(disconnected, demands=_tensor([[[1.], [0.], [0.], [-1.]]], device)))


def test_bounded_encoding_bridge_and_zero_flow(device):
    batch = GraphBatch(
        _tensor([[[0, 1, 2, 1], [1, 2, 3, 3]]], device, torch.long),
        _tensor([[1., 1., 1., 1.]], device), _tensor([[[0., 0.]] * 4], device),
        _tensor([[[1.], [0.], [0.], [-1.]]], device),
        torch.ones((1, 4), dtype=torch.bool, device=device),
        torch.ones((1, 4), dtype=torch.bool, device=device), _tensor([5.], device),
    )
    chart, topology = _chart(batch), prepare_topology(batch)
    x = uniform_native_shares(chart).requires_grad_()
    fields = observe(x, chart, batch, topology, perturb=True, encoding="bounded")
    assert fields.edge.abs().max() <= 1. + 1e-12
    torch.testing.assert_close(fields.edge[0, 0, 5:7], _tensor([1., -1.], device))
    assert (fields.edge[0, 1:, 6] > -1.).all()
    assert torch.isfinite(torch.autograd.grad(fields.edge.sum(), x)[0]).all()
    for magnitude in (0., 1e-80):
        still = replace(batch, demands=batch.demands * magnitude)
        values = observe(x, chart, still, topology, perturb=True, encoding="bounded")
        assert torch.isfinite(values.edge).all() and torch.isfinite(values.node).all()
        assert torch.isfinite(torch.autograd.grad(values.edge.sum(), x)[0]).all()
    with pytest.raises(ValueError, match="encoding"):
        observe(x, chart, batch, topology, perturb=True, encoding="invalid")


def test_pointwise_gru_has_no_neighbor_message(device):
    graph = _linear(device)
    chart, topo = _chart(graph), prepare_topology(graph)
    x = uniform_native_shares(chart)
    gnn = _model(device)
    local = NeuralPhysarumV2(3, width=3, observation_encoding="bounded", pointwise_gru=True).to(x)
    local.load_state_dict(gnn.state_dict())
    assert sum(p.numel() for p in local.parameters()) == sum(p.numel() for p in gnn.parameters())
    observations = observe(x, chart, graph, topo, perturb=True, encoding="bounded")
    incident = (topo.edge_index[0, :, :1, None] == topo.edge_index[0, None]).any((0, 1))
    neighbor = (incident & topo.edge_mask[0]).nonzero().flatten()[1]
    perturbed = observations.edge.clone()
    perturbed[0, neighbor, 0] += 0.5
    modified = replace(observations, edge=perturbed)
    seeds = tuple(policy(obs, topo, None, chart, x, x)[0][0, 0]
                  for policy in (local, gnn) for obs in (observations, modified))
    torch.testing.assert_close(seeds[0], seeds[1], rtol=0, atol=1e-14)
    assert (seeds[2] - seeds[3]).abs() > 1e-8
    _check_equivariance(local, graph)


def test_tangent_service_identity_and_cost(device):
    batch = _water(device)
    topology = prepare_topology(batch)
    chart = _chart(batch)
    shares = uniform_native_shares(chart).requires_grad_()
    native = chart.to_native(shares)
    solved = hw.solve_hazen_williams(native, batch, return_tangent=True)
    flow, weights = solved["Q"], solved["g_tan"]
    c, z = transfer_impedance(weights, topology, return_node_transfer=True)
    gain, _ = _closure_gain(weights, c, topology)
    delta = z * (flow * gain)[..., None, :]
    incidence = topology.incidence(weights.dtype)
    system = _tangent_system(weights, topology)
    assert delta[..., topology.fixed[0], :].count_nonzero() == 0
    for f in range(flow.shape[-1]):
        b = incidence[0, f]
        lhs = system - weights[..., f, None, None] * torch.outer(b, b)
        rhs = flow[..., f, None] * b
        torch.testing.assert_close((lhs @ delta[..., f, None]).squeeze(-1), rhs, rtol=1e-10, atol=1e-12)
        failed = native.clone()
        failed[..., f] *= 0.05
        exact = hw.solve_hazen_williams(failed, batch)["H"] - solved["H"]
        changed = exact.abs() > 1e-7
        assert (exact[changed].sign() == delta[..., f][changed].sign()).all()
    with hw.track_gga_calls() as calls, patch("torch.linalg.solve", wraps=torch.linalg.solve) as solves:
        fields = observe(shares, chart, batch, topology, perturb=True, encoding="bounded", pressure="tangent")
        count = solves.call_count
    with patch("torch.linalg.solve", wraps=torch.linalg.solve) as solves:
        control = observe(shares, chart, batch, topology, perturb=True, encoding="bounded", pressure="zero")
        assert solves.call_count == count
    assert calls.total_calls == 1 and calls.n1_calls == 0
    assert control.node[..., -2:].count_nonzero() == 0
    assert fields.node[..., -2:].abs().max() <= 1
    assert fields.node[..., -2:][topology.free].abs().sum() > 0
    assert torch.autograd.gradcheck(
        lambda x: observe(x, chart, batch, topology, perturb=True, encoding="bounded", pressure="tangent").node[..., -2:],
        (shares,), eps=1e-6, atol=2e-5, rtol=1e-3)
    flipped = replace(batch, edge_index=batch.edge_index.flip(1))
    other = observe(shares, chart, flipped, prepare_topology(flipped), perturb=True, encoding="bounded", pressure="tangent")
    torch.testing.assert_close(fields.node, other.node, rtol=1e-10, atol=1e-12)
    linear = _linear(device)
    linear_chart = _chart(linear)
    extra = observe(uniform_native_shares(linear_chart), linear_chart, linear, prepare_topology(linear),
                    perturb=True, encoding="bounded", pressure="tangent").node[..., -2:]
    assert extra.count_nonzero() == 0
    with pytest.raises(ValueError, match="pressure"):
        NeuralPhysarumV2(1, pressure="tangent")
    with pytest.raises(ValueError, match="offset"):
        NeuralPhysarumV2(3, pressure="tangent", emergency_offset=float("nan"))


def _permuted_padded(batch):
    n, m = batch.node_mask.size(1), batch.edge_mask.size(1)
    device = batch.lengths.device
    ep = torch.arange(m - 1, -1, -1, device=device)
    np = torch.arange(n, device=device).roll(2)
    pid = torch.argsort(np)
    old = batch.edge_index[:, [1, 0]][:, :, ep]
    edges = torch.cat((pid[old], torch.full((1, 2, 2), 1000, device=device)), -1)
    em = torch.nn.functional.pad(batch.edge_mask[:, ep], (0, 2))
    nm = torch.nn.functional.pad(batch.node_mask[:, np], (0, 1))
    pad = torch.nn.functional.pad
    if isinstance(batch, hw.WaterNetworkBatch):
        return replace(
            batch, edge_index=edges, edge_mask=em, node_mask=nm, res_idx=pid[batch.res_idx],
            lengths=pad(batch.lengths[:, ep], (0, 2), value=float("nan")),
            roughness=pad(batch.roughness[:, ep], (0, 2), value=float("nan")),
            demands=pad(batch.demands[:, :, np], (0, 1), value=float("nan")),
            non_bridge_mask=pad(batch.non_bridge_mask[:, ep], (0, 2)),
            res_mask=pad(batch.res_mask[:, np], (0, 1), value=True),
            res_heads_node=pad(batch.res_heads_node[:, np], (0, 1), value=float("nan")),
            elevations=pad(batch.elevations[:, np], (0, 1), value=float("nan")),
        ), ep, np
    return replace(
        batch, edge_index=edges, edge_mask=em, node_mask=nm,
        lengths=pad(batch.lengths[:, ep], (0, 2), value=float("nan")),
        demands=pad(batch.demands[:, np], (0, 0, 0, 1), value=float("nan")),
        coords=pad(batch.coords[:, np], (0, 0, 0, 1), value=float("nan")),
    ), ep, np


def test_n4_relabel_flip_padding(device):
    model = _model(device)
    for batch in (_linear(device), _water(device)):
        _check_equivariance(model, batch)


def _check_equivariance(model, batch):
    other, ep, np = _permuted_padded(batch)
    ch, oc = _chart(batch), _chart(other)
    top, other_top = prepare_topology(batch), prepare_topology(other)
    if isinstance(batch, hw.WaterNetworkBatch):
        batch, other = hydraulic_batch(batch, top), hydraulic_batch(other, other_top)
    a = observe(uniform_native_shares(ch), ch, batch, top, perturb=True)
    b = observe(uniform_native_shares(oc), oc, other, other_top, perturb=True)
    torch.testing.assert_close(b.edge[:, :-2], a.edge[:, ep], atol=1e-11, rtol=0)
    torch.testing.assert_close(b.node[:, :-1], a.node[:, np], atol=1e-11, rtol=0)
    assert b.edge[:, -2:].count_nonzero() == b.node[:, -1:].count_nonzero() == 0
    t1, t2 = rollout(model, ch, batch, steps=3), rollout(model, oc, other, steps=3)
    for one, two in zip(t1.actions + t1.shares, t2.actions + t2.shares):
        torch.testing.assert_close(two[:, :-2], one[:, ep], atol=1e-11, rtol=0)
        assert not two[:, -2:].count_nonzero()


class _Trajectory(torch.nn.Module):
    def __init__(self, model, batch, steps, loss_fn=None):
        super().__init__()
        self.policy = model
        self.batch, self.steps, self.loss_fn = batch, steps, loss_fn
        self.chart, self.topology = _chart(batch), prepare_topology(batch)

    def forward(self):
        shares = rollout(self.policy, self.chart, self.batch, topology=self.topology, steps=self.steps).shares
        return shares[-1] if self.loss_fn is None else self.loss_fn(shares)


def _check_parameter_gradients(batch, device, steps, loss_fn=None, *, model=None):
    module = _Trajectory(_model(device) if model is None else model, batch, steps, loss_fn)
    parameters = dict(module.named_parameters())
    generator = torch.Generator(device=device).manual_seed(91)
    directions = {
        key: (torch.randn(param.shape, generator=generator, device=device, dtype=param.dtype) / param.numel()**.5)
        for key, param in parameters.items()
    }
    coefficients = torch.zeros(len(parameters), dtype=torch.float64, device=device, requires_grad=True)

    def output(c):
        values = {key: value + c[i] * directions[key] for i, (key, value) in enumerate(parameters.items())}
        return functional_call(module, values, ())

    assert torch.autograd.gradcheck(output, (coefficients,), eps=1e-5, atol=1e-6, rtol=3e-3)
    value = output(coefficients.detach())
    if loss_fn is None:
        weights = torch.linspace(.5, 2., value.size(-1), device=device, dtype=torch.float64)
        value = (value * weights).sum()
    grads = torch.autograd.grad(value, tuple(parameters.values()))
    assert all(torch.isfinite(g).all() for g in grads)
    assert sum(g.square().sum() for g in grads) > 1e-8


def test_n5_linear_bptt(device):
    batch = _linear(device)
    reference = _score(uniform_native_shares(_chart(batch)), batch)[0].detach()
    _check_parameter_gradients(batch, device, 3, loss_fn=lambda states: _loss_for_states(states, batch, reference))


def test_n6_water_bptt_and_dirichlet(device):
    batch = _water(device)
    topo = prepare_topology(batch)
    assert topo.fixed.sum() == 2
    native = _chart(batch).to_native(uniform_native_shares(_chart(batch)))
    clean = hydraulic_batch(batch, topo)
    sol = hw.solve_hazen_williams(native, clean, return_tangent=True)
    c = transfer_impedance(sol["g_tan"], topo)
    incidence = topo.incidence(torch.float64)[:, None]
    direct = incidence @ torch.linalg.solve(sol["J_tan"], incidence.transpose(-1, -2))
    torch.testing.assert_close(c, direct, atol=1e-12, rtol=1e-11)
    _check_parameter_gradients(batch, device, 2)
    reference = hw.compute_hanoi_objective(native, clean)["total"].detach()

    def loss(states):
        score = hw.compute_hanoi_objective(_chart(batch).to_native(states[-1]), clean)["total"]
        return (score / reference).log().sum()

    _check_parameter_gradients(batch, device, 2, loss_fn=loss)
    _check_near_bridge_taper(topo, device)
    with pytest.raises(physics.InfeasibleFlowError, match="no fixed-head"):
        prepare_topology(replace(batch, res_mask=torch.zeros_like(topo.fixed)))


def _check_near_bridge_taper(topology, device):
    flow = _tensor([[[0.2, -0.1, 0.3, 0.05, 0.2, 0.1]]], device)
    weights = torch.ones_like(flow)
    offdiag = _tensor([1e-7], device).expand(1, 1, 6, 6)

    def response(margin):
        transfer = offdiag + torch.diag_embed((1 - margin - 1e-7).expand_as(flow))
        out, pairs, _ = closure_response(flow, weights, transfer, topology)
        return torch.where(pairs[:, None], out, 0.0)

    for margin in (0.5e-6, 8e-6, 5e-5, 2e-4):
        value = _tensor(margin, device).requires_grad_()
        assert torch.autograd.gradcheck(response, (value,), eps=1e-9, atol=5e-5, rtol=5e-4)


def test_exact_n1_observation(device):
    batch = _water(device)
    topology = prepare_topology(batch)
    chart = _chart(batch)
    x = uniform_native_shares(chart)
    d = chart.to_native(x)
    heads, flows, drops = _nonlinear_fault_states(d, batch, topology, 0.05)
    for edge in range(batch.num_edges):
        damaged = d.clone()
        damaged[:, edge] *= 0.05
        solved = hw.solve_hazen_williams(damaged, batch)
        for value, key in zip((heads, flows, drops), ("H", "Q", "dH")):
            torch.testing.assert_close(value[..., edge], solved[key], atol=1e-8, rtol=1e-8)
    with pytest.raises(ValueError, match="fault masks differ"):
        _nonlinear_fault_states(d, replace(batch, non_bridge_mask=~batch.non_bridge_mask), topology, 0.05)
    model = NeuralPhysarumV2(3, width=3, pressure="tangent", hydraulic_fault_ratio=0.05,
                             observation_encoding="bounded").to(device=device, dtype=x.dtype)
    with torch.no_grad():
        model.readout.weight.mul_(30.)
    _check_equivariance(model, batch)
    _check_parameter_gradients(batch, device, 2, model=model)
    with patch.object(hw, "compute_hanoi_objective", side_effect=AssertionError("scoring in rollout")):
        with hw.track_gga_calls() as calls:
            trajectory = rollout(model, chart, batch, steps=15)
    assert calls.nominal_calls == calls.n1_calls == 15
    assert calls.n1_batch_scenarios == 15 * batch.num_scenarios * batch.num_edges
    for shares in trajectory.shares:
        chart.require_feasible(shares, atol=1e-12)


def test_n7_detach_isolates_physics_gradient(device):
    for batch in (_linear(device), _water(device)):
        full = _Trajectory(_model(device), batch, 3)
        cut = _Trajectory(_model(device, detach=True), batch, 3)
        cut.load_state_dict(full.state_dict())
        outputs = full(), cut()
        torch.testing.assert_close(*outputs, rtol=0, atol=1e-13)
        weights = torch.linspace(0., 1., outputs[0].size(-1), device=device, dtype=torch.float64)
        gfull, gcut = (
            torch.autograd.grad((z * weights).sum(), module.policy.readout.weight)[0]
            for z, module in zip(outputs, (full, cut))
        )
        assert (gfull - gcut).norm() > 1e-8
        chart, topology = _chart(batch), prepare_topology(batch)
        initial = uniform_native_shares(chart).requires_grad_()
        fields = observe(initial, chart, batch, topology, perturb=True)
        action, _ = cut.policy(fields, topology, None, chart, initial, initial.detach())
        material_grad = torch.autograd.grad(action.sum(), initial)[0]
        assert torch.isfinite(material_grad).all() and material_grad.norm() > 1e-8
