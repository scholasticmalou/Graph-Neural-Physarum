"""Verify optimization, export, and repeated muting of the frozen readout."""

from pathlib import Path
import sys

import pytest
import torch

from test_fault_readout_comparison import models
from test_neural_physarum_v2 import _chart, _water, device

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from train_frozen_fault_readout import FrozenReadout, NeuralPhysarumV2, rollout, sha256_tensors


def assert_trace(actual, expected):
    for left, right in ((actual.actions, expected.actions), (actual.shares, expected.shares)):
        for a, b in zip(left, right, strict=True):
            torch.testing.assert_close(a, b, rtol=0., atol=1e-12)


@pytest.mark.parametrize("arm", ["concat", "action"])
def test_adamw_learns_only_extra_and_muting_replays_nominal(device, arm):
    graph = _water(device)
    chart = _chart(graph)
    base = models(graph)["nominal"]
    tuned = FrozenReadout(base, arm)
    digest = sha256_tensors(base.state_dict())
    reference = rollout(base, chart, graph, steps=3)
    initial = rollout(tuned, chart, graph, steps=3)
    assert_trace(initial, reference)
    assert tuned.extra.numel() == 48
    opt = torch.optim.AdamW([tuned.extra], lr=0.1, weight_decay=0.5)
    opt.zero_grad()
    weights = torch.arange(1, 1 + initial.shares[-1].numel(), device=device, dtype=graph.lengths.dtype)
    (initial.shares[-1] * weights).sum().backward()
    assert tuned.extra.grad.abs().max() > 1e-9
    assert all(p.grad is None for p in tuned.policy.parameters())
    opt.step()
    assert sha256_tensors(tuned.policy.base_policy_state_dict()) == digest
    active = rollout(tuned, chart, graph, steps=3)
    assert (active.actions[-1] - reference.actions[-1]).abs().max() > 1e-8
    exported = NeuralPhysarumV2(3, **tuned.options).to(graph.lengths)
    exported.load_state_dict(tuned.export(), strict=True)
    assert sha256_tensors(exported.base_policy_state_dict()) == digest
    assert_trace(rollout(exported, chart, graph, steps=3), active)
    tuned.muted = True
    assert_trace(rollout(tuned, chart, graph, steps=3), reference)


def test_changed_base_or_wrong_checkpoint_fails_closed(device):
    graph = _water(device)
    pair = models(graph)
    with pytest.raises(ValueError, match="nominal tangent"):
        FrozenReadout(pair["action"], "concat")
    tuned = FrozenReadout(pair["nominal"], "concat")
    with torch.no_grad():
        tuned.policy.readout.bias.add_(1.)
    with pytest.raises(ValueError, match="base tensors changed"):
        tuned.export()
