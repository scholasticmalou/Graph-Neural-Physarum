import math
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from src.genfp_receiver_gnn import ReceiverGNN
from src.genfp_water_feedback import FeedbackMean, Progress
from src.hanoi_hydraulics import generate_synthetic_water_dataset, track_gga_calls
from src.physical_observables import observe
from src.transport_feedback import HydraulicTransportFeedback
from train_genfp_receiver_gnn import TaskPair
from water_coverage_panel import coverage_panel


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def device(request):
    torch.set_num_threads(1)
    torch.manual_seed(7)
    return request.param


def test_anchored_power_tracks_multiplicative_rebound(device):
    state = None
    for value, expected in ((8., (0., 0.)), (10., (math.log(1.25), math.log(1.25))),
                            (68., (math.log(8.5), math.log(6.8)))):
        features, state = Progress.read(torch.tensor([value], device=device, dtype=torch.float64), state)
        torch.testing.assert_close(features, features.new_tensor([expected]), atol=1e-11, rtol=0.)


def test_power_reuses_solver_and_zero_feedback_preserves_rollout(device):
    graph = generate_synthetic_water_dataset(1, 9, 9, seed=561, num_scenarios=2, dtype=torch.float64).to(device)
    pair = TaskPair(graph, HydraulicTransportFeedback())
    widths = dict(width=5)
    old = ReceiverGNN("mean", **widths).to(device=device, dtype=torch.float64)
    feedback = FeedbackMean(progress=True, **widths).to(device=device, dtype=torch.float64)
    blind = FeedbackMean(blind=True, **widths).to(device=device, dtype=torch.float64)
    for model in (feedback, blind):
        missing, extra = model.load_state_dict(old.state_dict(), strict=False)
        assert missing == ["progress_context.weight"] and extra == []
    with torch.no_grad():
        expected = pair.trajectory(old)
        with track_gga_calls() as calls:
            actual = pair.trajectory(feedback)
        assert (calls.nominal_calls, calls.n1_calls) == (15, 0)
        for u, v in zip(expected.shares, actual.shares, strict=True):
            torch.testing.assert_close(u, v, atol=0., rtol=0.)
        blind_trace = pair.trajectory(blind)
        for x in blind_trace.shares:
            torch.testing.assert_close(x[:1], x[1:], atol=1e-12, rtol=0.)
        for x in actual.shares[:3]:
            p = observe(x, pair.chart, pair.combo, pair.top, perturb=True, pressure="tangent",
                        encoding="bounded", track_nominal_power=True).nominal_power
            torch.testing.assert_close(p, pair.score(x, ("nom_diss_kw",))["nom_diss_kw"], atol=1e-10, rtol=1e-10)
    trace = pair.trajectory(feedback)
    score = pair.score(trace.shares[-1])["total"].log().sum()
    grad, = torch.autograd.grad(score, feedback.progress_context.weight)
    assert grad.isfinite().all() and grad.norm().item() > 1e-12


def test_coverage_owns_a_budget_feasible_witness_and_blind_fault_mask(device):
    g, telem = coverage_panel(2, 6011, device)
    assert telem["sources"] == [2, 1]
    assert all(34 <= n <= 50 for n in telem["nodes"])
    assert all(1 <= m <= 3 for m in telem["witness_min_margin_m"])
    assert all(n > 0 for n in telem["long_pipes"])
    assert (g.demands.masked_select(g.effective_res_mask()[:, None].expand_as(g.demands)) == 0).all()
    pair = TaskPair(g, HydraulicTransportFeedback())
    assert torch.equal(pair.top.admissible_closure, pair.combo.non_bridge_mask)
