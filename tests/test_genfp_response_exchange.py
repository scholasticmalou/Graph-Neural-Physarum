"""Structural and physical gates for the response exchange policy."""

from dataclasses import replace

import pytest
import torch

from src.genfp_response_exchange import ResponseExchange, exchange_material, rollout_response_exchange
from src.material_coordinates import MaterialCoordinates
from src.physical_observables import observe, prepare_topology

from test_neural_physarum_v2 import _chart, _linear, _permuted_padded, _water, device


def _ledger_input(device):
    # Include a lower-bound donor, a nearly full receiver and inert padding.
    lengths = torch.tensor([[1, 1, 1, 1, 0]], dtype=torch.float64, device=device)
    chart = MaterialCoordinates(lengths, lengths.new_ones(1), lengths > 0, 1, 0.05, 0.45)
    shares = lengths.new_tensor([[0.05, 0.44, 0.43, 0.08, 0]])
    priority = lengths.new_tensor([[-10, 10, -2, 5, 80]])
    return shares, priority, chart


def test_exchange_rejects_infeasible_or_invalid_input(device):
    x, p, chart = _ledger_input(device)
    for bad_x, bad_p, fraction in (
        (x + 0.01, p, 0.5),
        (x, p * torch.nan, 0.5),
        (x, p, 1.1),
        (x, p, -0.1),
    ):
        with pytest.raises(ValueError):
            exchange_material(bad_x, bad_p, x.new_tensor([fraction]), chart)


def test_exchange_direction_and_budget(device):
    x, p, chart = _ledger_input(device)
    for priority in (p, -p):
        step = exchange_material(x, priority, x.new_tensor([0.8]), chart, limit=0.07)
        chart.require_feasible(step.shares, atol=1e-12)
        assert step.transfers[0, 0].abs().max() == 0
        assert step.transfers[0, -1].abs().max() == 0
        assert step.transfers[0, :, -1].abs().max() == 0
        assert torch.all(step.transfers[priority[:, :, None] >= priority[:, None, :]] == 0)
        assert step.transfers.sum().item() <= 0.8 * 0.07 + 1e-12
        expected = x + step.transfers.sum(-2) - step.transfers.sum(-1)
        torch.testing.assert_close(step.shares, expected, rtol=0, atol=1e-15)
        shifted = exchange_material(x, priority + 17, x.new_tensor([0.8]), chart, limit=0.07)
        torch.testing.assert_close(step.transfers, shifted.transfers)
    assert exchange_material(x, p, x.new_zeros(1), chart).transfers.count_nonzero() == 0
    assert exchange_material(x, p, x.new_ones(1), chart, limit=0).transfers.count_nonzero() == 0
    assert exchange_material(x, p * 0, x.new_ones(1), chart).transfers.count_nonzero() == 0


@pytest.mark.parametrize("factory", [_linear, _water])
def test_physics_and_rollout_are_differentiable(device, factory, monkeypatch):
    from src import physical_observables

    batch = factory(device)
    chart = _chart(batch)
    original = physical_observables.solve_hazen_williams if factory is _water else physical_observables.linear_state
    name = original.__name__
    calls = []

    def track(*args, **kwargs):
        calls.append(name)
        return original(*args, **kwargs)

    monkeypatch.setattr(physical_observables, name, track)
    first = ResponseExchange("event", width=8).to(device)
    control = ResponseExchange("summary", width=8).to(device)
    control.load_state_dict(first.state_dict())
    trajectory = rollout_response_exchange(first, chart, batch, steps=3)
    assert len(calls) == 3
    for shares in trajectory.shares:
        chart.require_feasible(shares, atol=1e-12)
    weights = torch.arange(chart.edge_mask.size(-1), device=device, dtype=torch.float64)
    (trajectory.shares[-1] * weights).sum().backward()
    for head in (first.priority, first.fraction, first.response_encoder):
        grads = [p.grad for p in head.parameters()]
        assert all(g is not None and torch.isfinite(g).all() for g in grads)
        assert sum(g.abs().sum().item() for g in grads) > 0


def test_response_event_order_and_invalid_entries(device):
    batch = _linear(device)
    chart = _chart(batch)
    topology = prepare_topology(batch)
    from src.neural_physarum_v2 import uniform_native_shares
    fields = observe(uniform_native_shares(chart), chart, batch, topology,
                     perturb=True, encoding="bounded", response_events=True)
    events = fields.events
    order = torch.arange(events.valid.shape[-1] - 1, -1, -1, device=device)
    corrupted = events.values.masked_fill(~events.valid[..., None], float("nan"))
    permuted = replace(fields, events=replace(events, values=corrupted[:, :, order],
                       valid=events.valid[:, :, order], weight=events.weight[:, order]))
    for mode in ("event", "summary"):
        model = ResponseExchange(mode, width=8).to(device)
        for actual, expected in zip(model(permuted, topology), model(fields, topology)):
            torch.testing.assert_close(actual, expected)
        bad = replace(fields, events=replace(events, weight=-events.weight))
        with pytest.raises(ValueError):
            model(bad, topology)


def test_per_graph_response_scaling_in_batched_rollout(device):
    batch = _linear(device)
    repeated = batch.slice(torch.zeros(3, device=device, dtype=torch.long))
    model = ResponseExchange("event", width=8).to(device)
    single = rollout_response_exchange(model, _chart(batch), batch, steps=2)
    batched = rollout_response_exchange(model, _chart(repeated), repeated, steps=2)
    for one, many in zip(single.shares, batched.shares):
        torch.testing.assert_close(one.expand_as(many), many, rtol=2e-6, atol=2e-7)


def test_equal_statistics_can_hide_event_information(device):
    # For the shared scalar encoder psi(z)=z^2, [0,2,4] and [1,1,4]
    # have the same mean and max but different pooled encodings.
    batch = _linear(device)
    chart = _chart(batch)
    topology = prepare_topology(batch)
    from src.neural_physarum_v2 import uniform_native_shares
    from src.physical_observables import ResponseEvents
    base = observe(uniform_native_shares(chart), chart, batch, topology,
                   perturb=True, encoding="bounded", response_events=True)
    shape = (*chart.edge_mask.shape, 3, base.events.values.shape[-1])
    values = chart.lower.new_zeros(shape)
    values[..., 0] = values.new_tensor([0, 2, 4])
    alt = values.clone()
    alt[..., 0] = values.new_tensor([1, 1, 4])
    valid = chart.edge_mask[..., None].expand(-1, -1, 3)
    weights = values.new_full((shape[0], 3), 1 / 3)
    model = ResponseExchange("summary", width=8).to(device)
    with torch.no_grad():
        a = replace(base, events=ResponseEvents(values, valid, weights))
        b = replace(base, events=ResponseEvents(alt, valid, weights))
        torch.testing.assert_close(model(a, topology)[0], model(b, topology)[0])
        model.pooling = "event"
        assert not torch.allclose(model(a, topology)[0], model(b, topology)[0])


@pytest.mark.parametrize("factory", [_linear, _water])
def test_edge_node_relabel_flip_padding(device, factory):
    batch = factory(device)
    permuted, edge_order, _ = _permuted_padded(batch)
    for mode in ("event", "summary"):
        model = ResponseExchange(mode, width=8).to(device)
        a = rollout_response_exchange(model, _chart(batch), batch, steps=2)
        b = rollout_response_exchange(model, _chart(permuted), permuted, steps=2)
        for aa, bb in zip(a.shares, b.shares):
            torch.testing.assert_close(bb[:, :edge_order.numel()], aa[:, edge_order], rtol=2e-6, atol=2e-7)
            assert bb[:, edge_order.numel():].count_nonzero() == 0
