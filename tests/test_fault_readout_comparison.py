"""Matched-capacity and path-specific controls for the paired fault readouts."""

from dataclasses import replace

import pytest
import torch

from src import hanoi_hydraulics as hw
from src.box_softmax import box_softmax
from src.determinism import sha256_tensors
from src.neural_physarum_v2 import NeuralPhysarumV2, rollout, uniform_native_shares
from src.physical_observables import hydraulic_batch, observe, prepare_topology
from test_neural_physarum_v2 import _chart, _permuted_padded, _water, device


def models(graph):
    common = dict(width=4, observation_encoding="bounded", pressure="tangent", backbone="physprop")
    models = {}
    for arm in ("nominal", "concat", "action"):
        torch.manual_seed(351)
        new = dict(physprop_signal="fault_delta", fault_readout=arm) if arm != "nominal" else {}
        models[arm] = NeuralPhysarumV2(3, **common, **new).to(graph.lengths)
    return models


def inputs(graph):
    top, chart = prepare_topology(graph), _chart(graph)
    x = uniform_native_shares(chart)
    clean = hydraulic_batch(graph, top)
    obs = observe(x, chart, clean, top, perturb=True, encoding="bounded", pressure="tangent",
                  propagation_medium=True, fault_alignment=True)
    return obs, top, None, chart, x, x


def enable(model, arm):
    with torch.no_grad():
        if arm == "concat":
            model.layers[-1].edge_update[0].weight[:, -12:].fill_(.17)
        else:
            model.fault_action_gain.weight.fill_(.17)


def test_matched_initialization_and_signal_gradient(device):
    graph = _water(device)
    pair = models(graph)
    args = inputs(graph)
    base = pair["nominal"]
    action, hidden = base(*args)
    size = sum(p.numel() for p in base.parameters())
    digest = sha256_tensors(base.state_dict())
    for arm in ("concat", "action"):
        model = pair[arm]
        assert sum(p.numel() for p in model.parameters()) == size + 4 * 12
        assert sha256_tensors(model.base_policy_state_dict()) == digest
        actual, h = model(*args)
        torch.testing.assert_close(actual, action, atol=1e-12, rtol=0.)
        torch.testing.assert_close(h, hidden, atol=1e-12, rtol=0.)
        weights = torch.arange(1, 1 + action.numel(), device=device, dtype=action.dtype)
        p = model.layers[-1].edge_update[0].weight if arm == "concat" else model.fault_action_gain.weight
        gradient = torch.autograd.grad((actual * weights).sum(), p)[0]
        if arm == "concat":
            gradient = gradient[:, -12:]
        assert gradient.abs().sum() > 1e-10


def test_concat_is_an_appended_feature_and_action_bypasses_memory(device):
    graph = _water(device)
    pair = models(graph)
    args = inputs(graph)
    zero = replace(args[0], fault_covariance=torch.zeros_like(args[0].fault_covariance))
    x0, h0 = pair["nominal"](*args)
    signals = {}
    for arm in ("concat", "action"):
        model = pair[arm]
        enable(model, arm)
        before, memory = model(zero, *args[1:])
        torch.testing.assert_close(before, x0, atol=1e-12, rtol=0.)
        torch.testing.assert_close(memory, h0, atol=1e-12, rtol=0.)
        seen = []
        hook = model.layers[-1].register_forward_hook(lambda _, _args, out: seen.append(out))
        after, memory = model(*args)
        hook.remove()
        assert (after - before).abs().max() > 1e-7
        if arm == "concat":
            assert (memory - h0).abs().max() > 1e-7
        else:
            torch.testing.assert_close(memory, h0, atol=1e-12, rtol=0.)
            response = seen[0][2]
            gain = model.fault_action_gain(memory).tanh()
            expected = model.max_action * (model.readout(memory).squeeze(-1)
                                           + (gain * response).sum(-1) / 12**.5).tanh()
            torch.testing.assert_close(after, expected, atol=1e-12, rtol=0.)
        signals[arm] = seen[0][2]
    torch.testing.assert_close(signals["concat"], signals["action"], atol=1e-12, rtol=0.)


def test_enabled_readouts_are_equivariant_and_budget_feasible(device):
    graph = _water(device)
    padded, order, _ = _permuted_padded(graph)
    for arm, model in models(graph).items():
        if arm == "nominal":
            continue
        enable(model, arm)
        chart = _chart(graph)
        with torch.no_grad(), hw.track_gga_calls() as calls:
            trace = rollout(model, chart, graph)
        assert calls.nominal_calls == 15 and calls.other_calls == calls.n1_calls == 0
        with torch.no_grad():
            other = rollout(model, _chart(padded), padded)
        for a, b in zip(trace.actions, other.actions, strict=True):
            torch.testing.assert_close(a[:, order], b[:, :-2], atol=1e-12, rtol=0.)
        for x in trace.shares:
            chart.require_feasible(x, atol=1e-12)


def test_parameterization_bounds_and_two_step_gradients(device):
    with pytest.raises(ValueError, match="fault_readout"):
        NeuralPhysarumV2(3, fault_readout="action")
    with pytest.raises(ValueError, match="fault_readout"):
        NeuralPhysarumV2(3, backbone="physprop", fault_readout="concat")
    graph = _water(device)
    chart = _chart(graph)
    x = uniform_native_shares(chart).log().detach().requires_grad_()
    w = torch.arange(1, 1 + x.numel(), device=device, dtype=x.dtype)
    for arm, model in models(graph).items():
        if arm == "nominal":
            continue
        enable(model, arm)

        def step(z):
            trace = rollout(model, chart, graph, initial=box_softmax(z, chart), steps=2)
            assert all(a.abs().max() <= model.max_action for a in trace.actions)
            return (trace.shares[-1] * w).sum()

        assert torch.autograd.gradcheck(step, (x,), eps=1e-5, atol=2e-7, rtol=2e-3)
