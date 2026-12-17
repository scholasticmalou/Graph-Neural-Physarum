"""Acceptance, service, and actual fault-floor directions."""

from types import SimpleNamespace
import unittest

import torch

from src.genfp_rollout import Backtracking, run_genfp
from src.hanoi_hydraulics import HydraulicConvergenceError, load_epanet_wdn
from src.hanoi_models import run_uniform_water
from src.material_coordinates import MaterialCoordinates
from src.transport_feedback import HydraulicTransportFeedback, LinearTransportFeedback, TransportFeedback
from test_transport_feedback import linear_path


def tensor(values):
    return torch.tensor(values, dtype=torch.float64)


class Quadratic:
    def __init__(self, fail=False):
        self.fail = fail
        self.calls = 0

    def coordinates(self, batch):
        return MaterialCoordinates(tensor([[0.05, 0.05]]), tensor([1.0]), torch.ones((1, 2), dtype=torch.bool), 1.0, 1.0)

    def evaluate_for_update(self, shares, batch, *, material_atol):
        self.calls += 1
        if self.fail and self.calls > 1:
            raise HydraulicConvergenceError("failed candidate")
        x = shares[0, 0]
        return TransportFeedback(
            self.coordinates(batch).to_native(shares), tensor([[0.0, 0.0]]),
            torch.stack((2 * (0.8 - x), 0 * x))[None, :],
            {"total": (x - 0.8).square().view(1)}, (x <= 0.4).view(1),
        )


class GenFPRolloutTests(unittest.TestCase):
    def test_failed_solves_never_replace_verified_state(self):
        start = tensor([[0.25, 0.75]])
        result = run_genfp(Quadratic(fail=True), SimpleNamespace(batch_size=1), start, steps=4)
        self.assertTrue(torch.equal(result.last.shares, start))
        self.assertIs(result.best_service, result.last)
        self.assertEqual(result.trace[0].failures, 12)
        self.assertEqual(result.trace[0].status, "exhausted")

    def test_keeps_verified_service_even_when_optimization_improves_after_it(self):
        result = run_genfp(Quadratic(), SimpleNamespace(batch_size=1), tensor([[0.25, 0.75]]), steps=4)
        self.assertFalse(result.last.feedback.service_feasible.item())
        self.assertTrue(result.best_service.feedback.service_feasible.item())
        self.assertGreater(result.best_service.feedback.objective.item(), result.last.feedback.objective.item())

    def test_real_oversized_candidate_backtracks(self):
        batch = linear_path(3)
        adapter = LinearTransportFeedback(gamma=1.0, lambda_fail=0.0)
        start = tensor([[0.25, 0.75]])
        result = run_genfp(adapter, batch, start, steps=1, backtracking=Backtracking(initial_scale=20.0))
        self.assertEqual(result.trace[0].status, "accepted")
        self.assertGreater(result.trace[0].trials, 1)
        self.assertLess(result.last.feedback.objective.item(), result.initial.feedback.objective.item())
        adapter.coordinates(batch).require_feasible(result.last.shares, atol=1e-13)

    def test_fault_floor_direction_matches_one_sided_scores(self):
        batch = linear_path(3)
        adapter = LinearTransportFeedback(gamma=1.0, d_fail_ratio=0.25)
        start = tensor([[0.125, 0.875]])
        mid = adapter.evaluate_for_update(start, batch, material_atol=1e-10)
        self.assertGreater(mid.left_share_benefit[0, 0].item(), mid.share_benefit[0, 0].item())
        eps = 1e-7
        for direction in (tensor([[1.0, -1.0]]), tensor([[-1.0, 1.0]])):
            directional = -mid.directional_gain(direction).item()
            independent = adapter.evaluate(start + eps * direction, batch).objective
            self.assertAlmostEqual(directional, ((independent - mid.objective) / eps).item(), delta=4e-5)
        result = run_genfp(adapter, batch, start, steps=2)
        self.assertEqual(result.trace[0].status, "accepted")
        self.assertLess(result.last.feedback.objective.item(), mid.objective.item())

    def test_hanoi_uses_the_same_armijo_and_does_not_claim_service(self):
        batch, _ = load_epanet_wdn("hanoi", p_min_m=1000, dtype=torch.float64)
        adapter = HydraulicTransportFeedback()
        start = adapter.coordinates(batch).to_shares(run_uniform_water(batch))
        result = run_genfp(adapter, batch, start, steps=2)
        self.assertTrue(all(row.status == "accepted" for row in result.trace))
        self.assertLess(result.last.feedback.objective.item(), result.initial.feedback.objective.item())
        self.assertIsNone(result.best_service)
        self.assertTrue(torch.isfinite(result.last.feedback.scores["nom_min_pressure"]).item())
