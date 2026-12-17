"""Fail-closed checks for event pairing, masks, and frozen allocation."""

from dataclasses import replace
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from src.fault_event_gate import EventGate, FaultEvents, event_covariance
from src.physical_observables import observe
from test_fault_readout_comparison import inputs, models
from test_frozen_fault_readout import assert_trace
from test_neural_physarum_v2 import _chart, _permuted_padded, _water, device
from train_fault_event_gate import EventReadout
from train_frozen_fault_readout import rollout, sha256_tensors


def test_swapping_risk_only_distinguishes_events_and_masks(device):
    z = torch.tensor([[[1., 0., float("nan")], [0., 1., float("nan")]],
                      [[float("nan")] * 3] * 2], dtype=torch.double, device=device)
    valid = torch.tensor([[True, True, False], [False, False, False]], device=device)
    severity = z.new_tensor([[0., 1., float("nan")], [float("nan")] * 3])
    events = FaultEvents(z, severity, severity, valid)
    cov, mass = event_covariance(events)
    shuffled, _ = event_covariance(events, mismatch=True)
    torch.testing.assert_close(mass, z.new_tensor([[1/3, 2/3, 0.], [0., 0., 0.]]))
    torch.testing.assert_close(cov[0], torch.diag(z.new_tensor([1/3, 2/3])))
    torch.testing.assert_close(shuffled[0], torch.diag(z.new_tensor([2/3, 1/3])))
    assert torch.isfinite(cov).all() and not cov[1].any()
    with pytest.raises(ValueError, match="event dimensions"):
        event_covariance(replace(events, valid=valid[:, :2]))


def test_weighted_covariance_permutations_and_edge_sign(device):
    graph = _water(device)
    obs, top, _, chart, shares, _ = inputs(graph)
    event_obs = observe(shares, chart, graph, top, perturb=True, encoding="bounded", pressure="tangent",
                        propagation_medium=True, fault_alignment=True, fault_events=True)
    events = event_obs.fault_events
    uniform, _ = event_covariance(replace(events, severity=torch.zeros_like(events.severity)))
    torch.testing.assert_close(uniform, obs.fault_covariance, rtol=0., atol=1e-12)
    gate = EventGate().to(shares)
    a, alpha = event_covariance(events)
    b, beta = event_covariance(events, gate)
    torch.testing.assert_close(a, b, rtol=0., atol=0.)
    torch.testing.assert_close(alpha, beta, rtol=0., atol=0.)
    with torch.no_grad():
        gate.readout.weight.fill_(0.2)
    a, _ = event_covariance(events, gate)
    perm = torch.arange(events.valid.size(-1) - 1, -1, -1, device=device)
    sign = torch.ones_like(shares)
    sign[:, ::2] = -1.
    transformed = FaultEvents(events.signed[..., perm] * sign[..., None],
                              events.severity[..., perm], events.magnitude[..., perm], events.valid[..., perm])
    b, _ = event_covariance(transformed, gate)
    torch.testing.assert_close(b, a * sign[..., None] * sign[:, None], rtol=0., atol=1e-12)
    assert (torch.linalg.eigvalsh(a) >= -1e-12).all()


def test_only_new_blocks_learn_and_restored_muting_is_nominal(device):
    graph = _water(device)
    chart = _chart(graph)
    nominal = models(graph)["nominal"]
    fixed, attention = (EventReadout(nominal, arm) for arm in ("fixed", "attention"))
    base_trace = rollout(nominal, chart, graph, steps=3)
    assert_trace(rollout(fixed, chart, graph, steps=3), base_trace)
    assert_trace(rollout(attention, chart, graph, steps=3), base_trace)
    params = [p for p in attention.parameters() if p.requires_grad]
    assert sum(p.numel() for p in params) == 48 + 32
    opt = torch.optim.AdamW(params, lr=.1, weight_decay=.5)
    weights = torch.arange(1, 1 + base_trace.shares[-1].numel(), device=device, dtype=graph.lengths.dtype)
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        trace = rollout(attention, chart, graph, steps=3)
        (trace.shares[-1] * weights).sum().backward()
        opt.step()
    assert attention.event_gate.readout.weight.grad.abs().sum() > 1e-12
    assert all(p.grad is None for p in attention.policy.parameters())
    assert sha256_tensors(attention.policy.base_policy_state_dict()) == sha256_tensors(nominal.state_dict())
    saved = {"state_dict": attention.export(), **attention.checkpoint_metadata()}
    restored = EventReadout(nominal, "attention").eval()
    restored.load_export(saved)
    actual = rollout(restored, chart, graph, steps=3)
    assert_trace(actual, rollout(attention, chart, graph, steps=3))
    padded, order, _ = _permuted_padded(graph)
    other = rollout(restored, _chart(padded), padded, steps=3)
    for a, b in zip(actual.actions, other.actions, strict=True):
        torch.testing.assert_close(a[:, order], b[:, :-2], rtol=0., atol=1e-12)
    restored.muted = True
    assert_trace(rollout(restored, chart, graph, steps=3), base_trace)
    with pytest.raises(ValueError, match="arm"):
        fixed.load_export(saved)
