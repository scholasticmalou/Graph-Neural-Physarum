"""Backtracking warm-start mechanics without changing acceptance or constraints."""

import unittest

import torch

from src.genfp_rollout import Backtracking, run_genfp
from src.material_update import material_mirror_step
from src.transport_feedback import LinearTransportFeedback
from test_transport_feedback import linear_path


class GenFPWarmStartTests(unittest.TestCase):
    def test_reuses_accepted_reduction_and_attempt_count_is_physical(self):
        graph = linear_path(3)
        adapter = LinearTransportFeedback(gamma=1.0, lambda_fail=0.0)
        initial = torch.tensor([[0.25, 0.75]], dtype=torch.float64)
        bt = Backtracking(initial_scale=20.0)
        calls = []

        def candidate(chart, shares, g, *, eta, **kwargs):
            calls.append((eta, g[chart.edge_mask].max().item() - g[chart.edge_mask].min().item()))
            return material_mirror_step(chart, shares, g, eta=eta, **kwargs)

        cold = run_genfp(adapter, graph, initial, steps=2, backtracking=bt)
        warm = run_genfp(adapter, graph, initial, steps=2, backtracking=bt, warm_start=True, candidate_solver=candidate)
        self.assertEqual(warm.trace[0], cold.trace[0])
        self.assertGreater(warm.trace[0].trials, 2)
        self.assertEqual(len(warm.trace), 2)
        self.assertEqual(sum(r.trials for r in warm.trace), len(calls))
        start = warm.trace[0].trials
        eta, span = calls[start]
        expect = bt.initial_scale * bt.shrink ** (start - 2)
        self.assertAlmostEqual(eta * span, expect)
        self.assertTrue(all(r.status == "accepted" for r in warm.trace))
        self.assertLess(warm.last.feedback.objective.item(), warm.trace[0].objective)
        adapter.coordinates(graph).require_feasible(warm.last.shares, atol=1e-13)

    def test_first_step_resets_across_independent_rollouts(self):
        graph = linear_path(3)
        adapter = LinearTransportFeedback(gamma=1.0, lambda_fail=0.0)
        initial = torch.tensor([[0.25, 0.75]], dtype=torch.float64)
        bt = Backtracking(initial_scale=20.0)
        first = run_genfp(adapter, graph, initial, steps=3, backtracking=bt, warm_start=True)
        second = run_genfp(adapter, graph, initial, steps=1, backtracking=bt, warm_start=True)
        self.assertEqual(first.trace[0], second.trace[0])
