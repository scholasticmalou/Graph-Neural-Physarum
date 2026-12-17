"""Gates for the opt-in, event-matched signed readout."""

from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

from src import hanoi_hydraulics as hw
from src.box_softmax import box_softmax
from src.datasets import GraphBatch
from src.neural_physarum_v2 import NeuralPhysarumV2, PhysPropLayer, PropagationMedium, rollout, uniform_native_shares
from src.physical_observables import closure_response, linear_state, observe, prepare_topology, transfer_impedance
from test_neural_physarum_v2 import _chart, _linear, _permuted_padded, _tensor, _water, device


def wheatstone(device, *, subdivide=False):
    if subdivide:
        # Inserting c on b-t at fixed series resistance creates the nonincident c-t sender.
        return GraphBatch(
            _tensor([[[0, 1, 0, 2, 4, 1], [1, 3, 2, 4, 3, 2]]], device, torch.long),
            _tensor([[1., 1., 1., .5, .5, 1.]], device),
            torch.zeros(1, 5, 2, device=device, dtype=torch.float64),
            _tensor([[[1.], [0.], [0.], [-1.], [0.]]], device),
            torch.ones(1, 5, device=device, dtype=torch.bool),
            torch.ones(1, 6, device=device, dtype=torch.bool), _tensor([5.], device),
        )
    return GraphBatch(
        _tensor([[[0, 1, 0, 2, 1], [1, 3, 2, 3, 2]]], device, torch.long),
        torch.ones(1, 5, device=device, dtype=torch.float64),
        torch.zeros(1, 4, 2, device=device, dtype=torch.float64),
        _tensor([[[1.], [0.], [0.], [-1.]]], device),
        torch.ones(1, 4, device=device, dtype=torch.bool), torch.ones(1, 5, device=device, dtype=torch.bool),
        _tensor([5.], device),
    )


def policy(batch, signal):
    torch.manual_seed(916)
    m = NeuralPhysarumV2(3, width=4, backbone="physprop", observation_encoding="bounded",
                         pressure="tangent" if isinstance(batch, hw.WaterNetworkBatch) else "legacy",
                         physprop_signal=signal).to(batch.lengths)
    with torch.no_grad():
        m.readout.weight.mul_(30.)
    return m


def test_dormant_backup_receives_remote_only_signal(device):
    from src.physical_observables import fault_response_covariance

    graph = wheatstone(device, subdivide=True)
    sender, receiver = 4, 5
    assert not (graph.edge_index[0, :, sender, None] == graph.edge_index[0, None, :, receiver]).any()
    topo, chart = prepare_topology(graph), _chart(graph)
    shares = uniform_native_shares(chart)
    nominal = linear_state(chart.to_native(shares), graph, topo, transfer=True)
    weights = nominal.weight[:, None]
    transfer = transfer_impedance(weights, topo, nominal.inverse)
    fault, pair, _ = closure_response(nominal.flow, weights, transfer, topo)
    assert nominal.flow[0, 0, receiver].abs() < 1e-12
    torch.testing.assert_close(fault[0, 0, receiver, 0], _tensor(-1. / 3, device), atol=1e-12, rtol=0.)

    scenario = torch.zeros_like(topo.admissible_closure)
    scenario[:, 0] = True
    cov = fault_response_covariance(nominal.flow, fault, pair & scenario[:, None], scenario, topo.edge_mask,
                                    _tensor([[2e-8]], device))
    obs = observe(shares, chart, graph, topo, perturb=True, encoding="bounded",
                  propagation_medium=True, fault_alignment=True)
    layer = PhysPropLayer(3).to(shares)
    medium = PropagationMedium.construct(topo, obs.conductance, obs.boundary)
    edge, node = shares.new_zeros(1, 6, 3), shares.new_zeros(1, 5, 3)
    edge[:, sender, 0] = 1.  # Only c-t emits; the receiving edge a-b has no local source.
    with torch.no_grad():
        layer.dip_source.bias.zero_()
        layer.dip_source.weight.zero_()
        layer.dip_source.weight[:, 0] = .5
    readout = []
    handle = layer.edge_update.register_forward_pre_hook(lambda _, args: readout.append(args[0]))
    # Test the structural zero separately from the linear solver's roundoff at zero flow.
    unit_flow = obs.unit_flow.clone()
    unit_flow[..., receiver] = 0.0
    with patch("torch.linalg.cholesky", wraps=torch.linalg.cholesky) as factor, patch(
            "torch.cholesky_solve", wraps=torch.cholesky_solve) as solve:
        layer(edge, node, topo, medium, unit_flow, fault_covariance=cov)
        assert factor.call_count == solve.call_count == 1
        assert solve.call_args.args[0].shape[-1] == layer.cm + layer.cd + graph.edge_mask.shape[1]
    layer(edge, node, topo, medium, unit_flow)
    layer(edge, node, topo, medium, obs.unit_flow)
    handle.remove()
    first = edge.size(-1) + 3 * layer.groups * layer.cm
    last = first + layer.groups * layer.cd
    assert readout[0][0, receiver, first:last].abs().min() > 1e-4
    assert readout[1][0, receiver, first:last].count_nonzero() == 0
    assert readout[0][0, receiver, first:last].abs().min() > 1e5 * readout[2][0, receiver, first:last].abs().max()
    torch.testing.assert_close(readout[0][..., :first], readout[1][..., :first])
    torch.testing.assert_close(readout[0][..., last:], readout[1][..., last:])


def test_pair_then_reduce_and_mask_not_reduce_then_pair(device):
    from src.physical_observables import fault_response_covariance

    flow = _tensor([[[0., 1., -1., 0.], [0., -1., 1., 0.]]], device)
    delta = _tensor([[[[2., 7., 8., 9.], [1., 7., 8., 9.], [6., 7., 8., 9.], [6., 7., 8., 9.]],
                      [[-2., -7., -8., -9.], [-1., -7., -8., -9.], [-6., -7., -8., -9.], [-6., -7., -8., -9.]]]],
                    device)
    active = _tensor([[False, False, True, False]], device, torch.bool)
    edges = _tensor([[True, True, True, False]], device, torch.bool)
    pair = edges[..., None] & active[:, None]
    pair[:, 2, 2] = False
    fault = flow[..., None] + delta
    fault = fault.masked_fill(~pair[:, None], float("nan"))
    floor = _tensor([[1e-8]], device)
    cov = fault_response_covariance(flow, fault, pair, active, edges, floor)
    assert cov[0, 0, 1] > .5
    assert cov[0, 2:].count_nonzero() == cov[0, :, 2:].count_nonzero() == 0
    torch.testing.assert_close(cov, cov.transpose(-1, -2), atol=1e-12, rtol=0.)
    assert torch.linalg.eigvalsh(cov).min() > -1e-12
    perm = _tensor([3, 0, 2, 1], device, torch.long)
    copied = fault_response_covariance(flow, fault[..., perm], pair[..., perm], active[:, perm], edges, floor)
    torch.testing.assert_close(cov, copied, atol=1e-12, rtol=0.)
    assert fault_response_covariance(flow, fault, torch.zeros_like(pair), torch.zeros_like(active),
                                     edges, floor).count_nonzero() == 0


def test_exact_equivalence_and_derivative_to_independent_event_solves(device):
    from src.neural_physarum_v2 import fault_aligned_dipole

    topo = prepare_topology(wheatstone(device))
    incidence = topo.full_incidence(torch.float64)
    kappa, gamma = _tensor([.04, .7], device), _tensor([.4, .8], device)
    boundary = _tensor([[1., 0., 0., 0.]], device)
    p = _tensor([[[[.1, .8, .2], [-.2, .1, .1], [.5, -.1, .6], [0., -.4, .5], [.7, .6, -.2]]]], device)
    p = torch.cat((p, -.7 * p), dim=1).requires_grad_()
    rate = _tensor([[[.1, .3, -.5, .4, 0.], [.6, -.2, .8, 0., -.1], [-.6, .2, -.8, 0., .1]]],
                   device).requires_grad_()
    logs = _tensor([[.2, -.3, .9, -.8, .1]], device).requires_grad_()

    def compressed(lw, rates, psi):
        med = PropagationMedium.construct(topo, lw.exp(), boundary)
        cov = rates.transpose(1, 2).bmm(rates) / rates.size(1)
        mono = lw.new_zeros(1, 2, 4, 1)
        _, _, transfer = med.fields_with_transfer(kappa, gamma, mono, None)
        return fault_aligned_dipole(transfer, cov, lw.exp(), psi)

    def explicit(lw, rates, psi):
        w = lw.exp()
        degree = torch.einsum("ben,be->bn", incidence.abs(), w)
        laplace = incidence.transpose(1, 2).bmm(w[..., None] * incidence)
        total = []
        for i in range(kappa.numel()):
            matrix = laplace + torch.diag_embed(degree * (kappa[i] + gamma[i] * boundary))
            replies = []
            for r in rates.unbind(1):
                current = (w * r)[..., None] * psi[:, i]
                potentials = torch.linalg.solve(matrix, incidence.transpose(1, 2).bmm(current))
                replies.append(r[..., None] * incidence.bmm(potentials))
            total.append(torch.stack(replies).mean(0))
        return torch.stack(total, dim=1)

    inputs = (logs, rate, p)
    a, b = compressed(*inputs), explicit(*inputs)
    torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)
    for da, db in zip(torch.autograd.grad(a.square().sum(), inputs),
                      torch.autograd.grad(b.square().sum(), inputs), strict=True):
        torch.testing.assert_close(da, db, atol=1e-12, rtol=1e-10)
    assert torch.autograd.gradcheck(compressed, inputs, fast_mode=True, atol=1e-7, rtol=1e-4)


def test_binding_orientation_padding_and_water_forward_cost(device):
    with pytest.raises(ValueError, match="fault_delta"):
        NeuralPhysarumV2(3, physprop_signal="fault_delta")
    with pytest.raises(ValueError, match="fault_delta"):
        NeuralPhysarumV2(3, backbone="physprop", physprop_mode="monopole", physprop_signal="fault_delta")

    for batch in (_linear(device), _water(device)):
        chart, topo = _chart(batch), prepare_topology(batch)
        m = policy(batch, "fault_delta")
        default = policy(batch, "nominal")
        torch.testing.assert_close(m.state_dict(), default.state_dict(), atol=0., rtol=0.)
        padded, order, _ = _permuted_padded(batch)
        with torch.no_grad(), hw.track_gga_calls() as calls:
            original = rollout(m, chart, batch)
        assert calls.n1_calls == 0 and calls.total_calls == (15 if isinstance(batch, hw.WaterNetworkBatch) else 0)
        with torch.no_grad():
            other = rollout(m, _chart(padded), padded)
        for before, after in zip(original.actions, other.actions, strict=True):
            torch.testing.assert_close(before[:, order], after[:, :-2], atol=1e-12, rtol=0.)
            assert after[:, -2:].count_nonzero() == 0
        for x in original.shares:
            chart.require_feasible(x, atol=1e-12)
        x = uniform_native_shares(chart)
        fields = observe(x, chart, batch, topo, perturb=True, encoding="bounded", pressure=m.pressure,
                         propagation_medium=True)
        with pytest.raises(ValueError, match="fault covariance"):
            m(fields, topo, None, chart, x, x)


def test_two_step_water_backprop(device):
    water = _water(device)
    m, chart = policy(water, "fault_delta"), _chart(water)
    z = uniform_native_shares(chart).log().requires_grad_()
    w = torch.linspace(.5, 1.5, z.size(-1), device=device, dtype=z.dtype)

    def objective(logits):
        x = box_softmax(logits, chart)
        return (rollout(m, chart, water, steps=2, initial=x).shares[-1] * w).sum()

    assert torch.autograd.gradcheck(objective, (z,), eps=1e-5, atol=2e-7, rtol=2e-3)
    dipole_grad = torch.autograd.grad(objective(z), m.layers[0].dip_source.weight)[0]
    assert torch.isfinite(dipole_grad).all() and dipole_grad.abs().max() > 1e-9
