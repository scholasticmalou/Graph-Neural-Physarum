"""Native solver sanity and the adapted water feasibility layer's proof obligations."""

import os
from pathlib import Path

import pytest
import torch

from experiments.baselines.fsnet_water import (
    GraphWarmStart, WaterRepair, chart_second_order, hydraulic_heads_jet, load_author_solver,
)
from src.box_softmax import box_softmax
from src.hanoi_hydraulics import solve_hazen_williams
from src.material_coordinates import MaterialCoordinates
from src.neural_physarum_v2 import uniform_native_shares
from src.physical_observables import hydraulic_batch, prepare_topology
from src.transport_feedback import HydraulicTransportFeedback
from test_neural_physarum_v2 import _permuted_padded, _water, device


@pytest.fixture(scope="module")
def author():
    path = os.environ.get("FSNET_LBFGS")
    if path is None:
        pytest.skip("Set FSNET_LBFGS to the pinned author's utils/lbfgs.py")
    return load_author_solver(Path(path))


def test_pinned_author_and_qp_gradient(author, device, tmp_path):
    fake = tmp_path / "lbfgs.py"
    fake.write_text("# not the upstream solver", encoding="ascii")
    with pytest.raises(ValueError, match="fingerprint"):
        load_author_solver(fake)

    class QP:
        def eq_resid(self, x, y):
            return y[:, :1] + y[:, 1:] - x

        def ineq_resid(self, x, y):
            return (y[:, :1] - .2).clamp_min(0.)

    y0 = torch.tensor([[1.4, .6]], device=device, dtype=torch.double, requires_grad=True)
    x = y0.new_tensor([[1.]])
    cfg = author.LBFGSConfig(max_iter=50, val_tol=1e-13, grad_tol=1e-9)
    prediction = author.hybrid_lbfgs_solve(x, y0, QP(), max_diff_iter=5, config=cfg)
    exact = author.nondiff_lbfgs_solve(x, y0, QP(), config=cfg)
    torch.testing.assert_close(prediction, exact, atol=1e-12, rtol=0)
    assert QP().eq_resid(x, prediction).abs().max() < 1e-6
    assert QP().ineq_resid(x, prediction).abs().max() < 1e-6
    loss = prediction.square().sum() + (prediction - y0).square().sum()
    assert torch.isfinite(torch.autograd.grad(loss, y0)[0]).all()


def test_chart_active_set_second_derivative(device):
    lengths = torch.ones(1, 4, dtype=torch.double, device=device)
    chart = MaterialCoordinates(lengths, lengths[:, 0], lengths.bool(), 1., .1, .45)
    z = lengths.new_tensor([[3., .2, 0., -.15]]).requires_grad_()
    actual = chart_second_order(z, chart)
    torch.testing.assert_close(actual, box_softmax(z, chart), rtol=0, atol=1e-13)
    chart.require_feasible(actual, atol=1e-12)
    assert actual[0, 0] == .45
    assert torch.autograd.gradgradcheck(lambda u: chart_second_order(u, chart), (z,), atol=1e-7)


def test_extreme_trial_retains_same_bounded_exponential_chart(device):
    lengths = torch.ones(1, 5, dtype=torch.double, device=device)
    chart = MaterialCoordinates(lengths, lengths[:, 0], lengths.bool(), 1., .02, .45)
    extreme = lengths.new_tensor([[1e14, .5, .25, -.125, -1e14]]).requires_grad_()
    equivalent = lengths.new_tensor([[100., .5, .25, -.125, -100.]])
    actual = chart_second_order(extreme, chart)
    expected = box_softmax(equivalent, chart)
    chart.require_feasible(actual, atol=1e-12)
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-13)
    derivative = torch.autograd.grad(actual[:, 1].sum(), extreme)[0]
    assert derivative[0, 0] == 0 and derivative[0, -1] == 0 and derivative[0, 1] > 0


def test_hydraulic_second_order_matches_implicit_first_and_fd(device):
    graph = _water(device)
    adapter = HydraulicTransportFeedback()
    chart = adapter.coordinates(graph)
    native = chart.to_native(uniform_native_shares(chart)).requires_grad_()
    heads = solve_hazen_williams(native, graph)
    weights = torch.arange(1., 5., device=device, dtype=torch.double)[None, None]
    jet = hydraulic_heads_jet(native, graph, prepare_topology(graph))
    torch.testing.assert_close(jet, heads["H"], rtol=0, atol=1e-12)
    scalar = lambda h: (h.square() * weights).sum()
    g = torch.autograd.grad(scalar(jet), native, create_graph=True)[0]
    ref = torch.autograd.grad(scalar(heads["H"]), native)[0]
    torch.testing.assert_close(g, ref, rtol=2e-8, atol=1e-8)
    tangent = native.new_tensor([[.13, -.21, .17, -.16, .19, -.24]])
    hv = torch.autograd.grad((g * tangent).sum(), native)[0]

    def d1(x):
        q = x.detach().requires_grad_(True)
        return torch.autograd.grad(scalar(solve_hazen_williams(q, graph)["H"]), q)[0]

    eps = 1e-4
    fd = (d1(native + eps * tangent) - d1(native - eps * tangent)) / (2 * eps)
    torch.testing.assert_close(hv, fd, rtol=5e-5, atol=2e-7)


def test_real_water_constraint_repair_and_shared_predictor(author, device):
    graph = _water(device)
    adapter = HydraulicTransportFeedback()
    chart = adapter.coordinates(graph)
    model = GraphWarmStart(width=8).to(graph.lengths)
    raw = model(graph, chart, adapter.n1_h_min_offset)
    other, order, _ = _permuted_padded(graph)
    changed = model(other, adapter.coordinates(other), adapter.n1_h_min_offset)
    torch.testing.assert_close(raw[:, order], changed[:, :-2], atol=2e-12, rtol=0)
    threshold = solve_hazen_williams(chart.to_native(box_softmax(raw, chart)), graph)["H"][:, 0].detach()
    threshold = threshold + threshold.new_tensor([[0., .008, 0., 0.]])
    from dataclasses import replace
    graph = replace(graph, h_min_node=threshold)
    topology = prepare_topology(graph)
    clean = hydraulic_batch(graph, topology)
    problem = WaterRepair(chart, clean, topology, second_order=True)
    cfg = author.LBFGSConfig(max_iter=50, memory=30, scale=1., val_tol=1e-13, grad_tol=1e-9)
    violation = problem.ineq_resid(raw, raw).square().sum()
    repaired = author.hybrid_lbfgs_solve(raw, raw, problem, max_diff_iter=5, config=cfg)
    assert problem.ineq_resid(raw, repaired).square().sum() < violation * .1
    chart.require_feasible(box_softmax(repaired, chart), atol=1e-12)
    loss = repaired.square().sum() + (repaired - raw).square().sum()
    g = torch.autograd.grad(loss, list(model.parameters()), allow_unused=False)
    assert all(torch.isfinite(t).all() for t in g) and any(t.norm() > 0 for t in g)
