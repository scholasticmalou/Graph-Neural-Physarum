"""Validate the new feedback path against independent physical scores."""

from dataclasses import replace
import unittest
from unittest.mock import patch

import torch

from src.baselines import compute_objective
from src.datasets import GraphBatch, generate_delaunay_dataset
from src.hanoi_hydraulics import HydraulicConvergenceError, compute_hanoi_objective, load_epanet_wdn
from src.hanoi_models import run_uniform_water
from src.physics import InfeasibleFlowError, uniform_conductance
from src.sndlib import load_sndlib_network
from src.transport_feedback import HydraulicTransportFeedback, LinearTransportFeedback, NonsmoothFeedbackError


def linear_path(n):
    dtype = torch.float64
    demands = torch.zeros((1, n, 1), dtype=dtype)
    demands[0, 0, 0] = 1.0
    demands[0, -1, 0] = -1.0
    return GraphBatch(
        edge_index=torch.tensor([[list(range(n - 1)), list(range(1, n))]]),
        lengths=torch.ones((1, n - 1), dtype=dtype),
        coords=torch.zeros((1, n, 2), dtype=dtype),
        demands=demands,
        node_mask=torch.ones((1, n), dtype=torch.bool),
        edge_mask=torch.ones((1, n - 1), dtype=torch.bool),
        budget=torch.tensor([float(n - 1)], dtype=dtype),
    )


def check_score_direction(chart, shares, feedback, score, *, rtol):
    valid = chart.edge_mask[0].nonzero().flatten()
    g = feedback.share_benefit[0, valid]
    donor, receiver = valid[g.argmin()], valid[g.argmax()]
    direction = torch.zeros_like(shares)
    direction[0, donor] = -1.0
    direction[0, receiver] = 1.0
    eps = 1e-6
    plus, minus = shares + eps * direction, shares - eps * direction
    chart.require_feasible(plus)
    chart.require_feasible(minus)
    numerical = (score(chart.to_native(plus)) - score(chart.to_native(minus))) / (2 * eps)
    analytic = -(feedback.share_benefit * direction).sum(dim=-1)
    if not (analytic < 0).all():
        raise AssertionError("Fixture must have a nonzero direction of improvement")
    torch.testing.assert_close(analytic, numerical, atol=1e-7, rtol=rtol)


class TransportFeedbackTests(unittest.TestCase):
    def test_linear_score_and_material_direction(self):
        graph = generate_delaunay_dataset(1, 9, 9, num_scenarios=3, seed=51, dtype=torch.float64)
        adapter = LinearTransportFeedback()
        chart = adapter.coordinates(graph)
        d = uniform_conductance(graph.lengths, graph.budget, adapter.gamma, edge_mask=graph.edge_mask)
        shares = chart.to_shares(d)
        feedback = adapter.evaluate(shares, graph)

        def original(native):
            return compute_objective(native, graph, gamma=adapter.gamma, lambda_fail=adapter.lambda_fail)

        expected = original(d)
        for key in ("total", "diss", "n1"):
            torch.testing.assert_close(feedback.scores[key], expected[key], atol=1e-11, rtol=1e-10)
        self.assertTrue(feedback.service_feasible.item())
        check_score_direction(chart, shares, feedback, lambda native: original(native)["total"], rtol=1e-6)
        self.assertFalse(hasattr(feedback, "delta_base"))

    def test_reports_nominal_and_fault_scores_on_real_linear_graph(self):
        graph, _ = load_sndlib_network("polska", dtype=torch.float64)
        adapter = LinearTransportFeedback()
        chart = adapter.coordinates(graph)
        d = uniform_conductance(graph.lengths, graph.budget, adapter.gamma, edge_mask=graph.edge_mask)
        feedback = adapter.evaluate(chart.to_shares(d), graph)
        expected = compute_objective(d, graph, gamma=adapter.gamma, lambda_fail=adapter.lambda_fail)
        for key in ("total", "diss", "n1"):
            torch.testing.assert_close(feedback.scores[key], expected[key], atol=1e-11, rtol=1e-10)

    def test_water_score_and_material_direction_on_pescara(self):
        batch, _ = load_epanet_wdn("pescara", dtype=torch.float64)
        adapter = HydraulicTransportFeedback(native_min=0.1, native_max=0.5)
        chart = adapter.coordinates(batch)
        d = run_uniform_water(batch, d_min=0.1, d_max=0.5)
        shares = chart.to_shares(d)
        feedback = adapter.evaluate(shares, batch)

        def original(native):
            return compute_hanoi_objective(
                native, batch, lambda_fail=adapter.lambda_fail, nom_head_weight=adapter.nom_head_weight,
            )

        expected = original(d)
        for key in ("total", "nom_diss_kw", "mean_n1_obj", "nom_min_pressure", "nom_max_deficit"):
            torch.testing.assert_close(feedback.scores[key], expected[key], atol=1e-7, rtol=1e-9)
        torch.testing.assert_close(feedback.service_feasible, expected["nom_feasible_strict"])
        check_score_direction(chart, shares, feedback, lambda native: original(native)["total"], rtol=5e-5)

    def test_water_underservice_returns_feedback_but_failed_solve_raises(self):
        batch, _ = load_epanet_wdn("hanoi", p_min_m=1e3, dtype=torch.float32)
        adapter = HydraulicTransportFeedback(lambda_fail=0.0)
        chart = adapter.coordinates(batch)
        shares = chart.to_shares(run_uniform_water(batch))
        feedback = adapter.evaluate(shares, batch, material_atol=1e-6)
        self.assertFalse(feedback.service_feasible.item())
        self.assertTrue(torch.isfinite(feedback.objective).item())
        expected = compute_hanoi_objective(
            feedback.native_design, batch, lambda_fail=adapter.lambda_fail, nom_head_weight=adapter.nom_head_weight,
        )
        torch.testing.assert_close(feedback.objective, expected["total"], atol=0, rtol=0)
        with patch(
            "src.transport_feedback.compute_nonlinear_forward_sensitivities",
            side_effect=HydraulicConvergenceError("failed residual check"),
        ), self.assertRaisesRegex(HydraulicConvergenceError, "failed residual"):
            adapter.evaluate(shares, batch, material_atol=1e-6)

    def test_linear_disconnect_does_not_emit_feedback(self):
        graph = linear_path(2)
        adapter = LinearTransportFeedback(failure_mode="relative_drop", d_fail_ratio=0.0)
        with self.assertRaises(InfeasibleFlowError):
            adapter.evaluate(torch.ones_like(graph.lengths), graph)

    def test_absolute_floor_requires_a_direction_at_the_kink(self):
        graph = linear_path(3)
        shares = torch.tensor([[0.125, 0.875]], dtype=torch.float64)
        adapter = LinearTransportFeedback(gamma=1.0, d_fail_ratio=0.25)
        with self.assertRaisesRegex(NonsmoothFeedbackError, "fault floor"):
            adapter.evaluate(shares, graph)
        for offset in (-1e-6, 1e-6):
            off_kink = shares + shares.new_tensor([[offset, -offset]])
            self.assertTrue(torch.isfinite(adapter.evaluate(off_kink, graph).objective).item())
        with self.assertRaisesRegex(ValueError, "budget"):
            adapter.evaluate(shares * 0.99, graph)
        smooth = replace(adapter, lambda_fail=0.0)
        self.assertTrue(torch.isfinite(smooth.evaluate(shares, graph).objective).item())


if __name__ == "__main__":
    unittest.main()
