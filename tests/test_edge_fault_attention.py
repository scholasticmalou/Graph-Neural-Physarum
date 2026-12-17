"""Counterexamples and equivalences for pre-aggregation edge queries."""

from dataclasses import replace
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from src.edge_fault_attention import edge_event_weights, per_event_dipole
from src.fault_event_gate import FaultEvents, event_covariance
from src.neural_physarum_v2 import fault_aligned_dipole, rollout
from test_fault_readout_comparison import inputs, models
from test_frozen_fault_readout import assert_trace
from test_neural_physarum_v2 import _chart, _permuted_padded, _water, device
from train_edge_fault_attention import EdgeEventReadout


def test_opposite_event_assignments_are_not_shared(device):
    residual = torch.tensor([[[3., -3., 99.], [-3., 3., 99.], [99., 99., 99.]],
                             [[float("nan")] * 3] * 3], device=device, dtype=torch.double)
    edges = torch.tensor([[True, True, False], [True, True, False]], device=device)
    events = torch.tensor([[True, True, False], [False, False, False]], device=device)
    severity = residual.new_zeros(events.shape)
    local = edge_event_weights(residual, severity, edges, events, shared=False)
    shared = edge_event_weights(residual, severity, edges, events, shared=True)
    assert local[0, 0, 0] > .99 and local[0, 1, 1] > .99
    torch.testing.assert_close(shared[0, :2, :2], torch.full_like(shared[0, :2, :2], .5))
    assert not local[:, 2].any() and not local[..., 2].any()
    assert not local[1].any() and not shared[1].any()
    assert torch.isfinite(local).all() and torch.isfinite(shared).all()


def test_exact_fixed_contraction_and_gradient(device):
    gen = torch.Generator(device=device).manual_seed(13)

    def sample(*shape):
        return torch.randn(shape, dtype=torch.double, device=device, generator=gen, requires_grad=True)

    t, w, psi, z = (sample(2, 3, 4, 4), sample(2, 4), sample(2, 3, 4, 2), sample(2, 4, 5))
    valid = torch.tensor([[True, False, True, True, False], [False] * 5], device=device)
    s = sample(2, 5).sigmoid()
    event = FaultEvents(z, s, s, valid)
    cov, alpha = event_covariance(event)
    old = fault_aligned_dipole(t, cov, w, psi).transpose(1, 2)
    values = per_event_dipole(t, w, psi, torch.where(valid[:, None], z, 0.))
    new = (values * alpha[:, None, None, :, None]).sum(-2)
    torch.testing.assert_close(new, old, rtol=0., atol=1e-12)
    grad_a = torch.autograd.grad(new.square().sum(), (t, w, psi, z), retain_graph=True)
    grad_b = torch.autograd.grad(old.square().sum(), (t, w, psi, z))
    for a, b in zip(grad_a, grad_b, strict=True):
        torch.testing.assert_close(a, b, rtol=0., atol=1e-11)
    flip = w.new_tensor([1., -1., 1., -1.])
    perm = torch.tensor([2, 4, 0, 3, 1], device=device)
    changed = per_event_dipole(t * flip[:, None] * flip, w, psi,
                               torch.where(valid[:, None], z, 0.)[..., perm] * flip[:, None])
    torch.testing.assert_close(changed, values[..., perm, :], rtol=0., atol=1e-12)


def test_initialized_policy_gradients_and_restored_pooling(device):
    graph = _water(device)
    chart = _chart(graph)
    nominal = models(graph)["nominal"]
    edge, shared = (EdgeEventReadout(nominal, a) for a in ("edge", "shared"))
    base = rollout(nominal, chart, graph, steps=3)
    assert_trace(rollout(edge, chart, graph, steps=3), base)
    assert_trace(rollout(shared, chart, graph, steps=3), base)
    with torch.no_grad():
        edge.extra.fill_(.2)
        shared.extra.copy_(edge.extra)
    assert_trace(rollout(edge, chart, graph, steps=3), rollout(shared, chart, graph, steps=3))
    init = rollout(edge, chart, graph, steps=3)
    w = torch.arange(1, 1 + init.shares[-1].numel(), device=device, dtype=graph.lengths.dtype)
    (init.shares[-1] * w).sum().backward()
    assert edge.check_gradients() > 1e-12
    params = [p for p in edge.parameters() if p.requires_grad]
    assert sum(p.numel() for p in params) == 128
    torch.optim.AdamW(params, lr=.2, weight_decay=.1).step()
    edge.require_frozen()
    ckpt = {**edge.checkpoint_metadata(), "state_dict": edge.export()}
    restored = EdgeEventReadout(nominal, "edge")
    restored.load_export(ckpt)
    actual = rollout(restored, chart, graph, steps=3)
    assert_trace(actual, rollout(edge, chart, graph, steps=3))
    graph2, order, _ = _permuted_padded(graph)
    moved = rollout(restored, _chart(graph2), graph2, steps=3)
    for a, b in zip(actual.actions, moved.actions, strict=True):
        torch.testing.assert_close(a[:, order], b[:, :-2], rtol=0., atol=1e-12)
    restored.counterfactual("pooled")
    pooled = rollout(restored, chart, graph, steps=3)
    assert (actual.actions[0] - pooled.actions[0]).abs().max() > 1e-10
    restored.counterfactual("muted")
    assert_trace(rollout(restored, chart, graph, steps=3), base)
    with pytest.raises(ValueError, match="arm"):
        shared.load_export(ckpt)
    with pytest.raises(ValueError, match="event"):
        edge(*inputs(graph))
