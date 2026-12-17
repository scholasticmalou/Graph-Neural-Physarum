"""Rerate common unit-multiplier candidates using the original physical scorers."""

import unittest

import torch

from src.baselines import compute_objective
from src.datasets import GraphBatch
from src.hanoi_hydraulics import compute_hanoi_objective, load_epanet_wdn
from src.hanoi_models import run_uniform_water
from src.material_update import material_mirror_step
from src.physics import uniform_conductance
from src.sndlib import load_sndlib_network
from src.transport_feedback import HydraulicTransportFeedback, LinearTransportFeedback


class MaterialTransportStepTests(unittest.TestCase):
    def _small_probe(self, chart, initial, feedback, *, input_atol=1e-10):
        valid = feedback.share_benefit[chart.edge_mask]
        span = (valid.max() - valid.min()).item()
        self.assertGreater(span, 0.0)
        # Preset probe scale for one-graph fixtures, not a runtime step policy.
        candidate = material_mirror_step(
            chart, initial, feedback.share_benefit, eta=0.01 / span, input_atol=input_atol,
        )
        chart.require_feasible(candidate.shares, atol=1e-13)
        self.assertGreater((feedback.share_benefit * (candidate.shares - initial)).sum().item(), 0.0)
        return candidate

    def test_polskas_transport_objective_is_recomputed_at_candidate(self):
        graph, _ = load_sndlib_network("polska", dtype=torch.float64)
        adapter = LinearTransportFeedback()
        chart = adapter.coordinates(graph)
        initial = chart.to_shares(uniform_conductance(graph.lengths, graph.budget, adapter.gamma, edge_mask=graph.edge_mask))
        before = adapter.evaluate(initial, graph)
        candidate = self._small_probe(chart, initial, before)
        verified = adapter.evaluate(candidate.shares, graph)
        expected = compute_objective(
            verified.native_design, graph, gamma=adapter.gamma, lambda_fail=adapter.lambda_fail,
        )
        for key in ("total", "diss", "n1"):
            torch.testing.assert_close(verified.scores[key], expected[key], atol=1e-11, rtol=1e-10)
        self.assertLess(verified.objective.item(), before.objective.item())
        print(
            f"Polska: objective {before.objective.item():.9g} -> {verified.objective.item():.9g}; "
            f"budget residual {candidate.budget_residual.item():.3g}",
            flush=True,
        )

    def test_pescaras_water_score_and_service_are_recomputed_at_candidate(self):
        batch, _ = load_epanet_wdn("pescara", dtype=torch.float64)
        adapter = HydraulicTransportFeedback(native_min=0.1, native_max=0.5)
        chart = adapter.coordinates(batch)
        initial = chart.to_shares(run_uniform_water(batch, d_min=0.1, d_max=0.5))
        before = adapter.evaluate(initial, batch)
        candidate = self._small_probe(chart, initial, before)
        verified = adapter.evaluate(candidate.shares, batch)
        expected = compute_hanoi_objective(
            verified.native_design, batch, lambda_fail=adapter.lambda_fail, nom_head_weight=adapter.nom_head_weight,
        )
        for key in ("total", "nom_diss_kw", "mean_n1_obj", "nom_min_pressure", "nom_max_deficit"):
            torch.testing.assert_close(verified.scores[key], expected[key], atol=1e-7, rtol=1e-9)
        torch.testing.assert_close(verified.service_feasible, expected["nom_feasible_strict"])
        self.assertLess(verified.objective.item(), before.objective.item())
        print(
            f"Pescara: objective {before.objective.item():.9g} -> {verified.objective.item():.9g}; "
            f"minimum head {before.scores['nom_min_pressure'].item():.6g} -> "
            f"{verified.scores['nom_min_pressure'].item():.6g}; "
            f"service {before.service_feasible.item()} -> {verified.service_feasible.item()}; "
            f"budget residual {candidate.budget_residual.item():.3g}",
            flush=True,
        )

    def test_fp32_water_rerate_keeps_the_original_scoring_dtype(self):
        batch, _ = load_epanet_wdn("hanoi", p_min_m=1e3, dtype=torch.float32)
        adapter = HydraulicTransportFeedback(lambda_fail=0.0)
        chart = adapter.coordinates(batch)
        initial = chart.to_shares(run_uniform_water(batch))
        before = adapter.evaluate(initial, batch, material_atol=1e-6)
        candidate = self._small_probe(chart, initial, before, input_atol=1e-6)
        verified = adapter.evaluate(candidate.shares, batch, material_atol=1e-6)
        expected = compute_hanoi_objective(
            verified.native_design, batch, lambda_fail=adapter.lambda_fail, nom_head_weight=adapter.nom_head_weight,
        )
        self.assertEqual(verified.native_design.dtype, torch.float32)
        torch.testing.assert_close(verified.objective, expected["total"], atol=0, rtol=0)
        self.assertFalse(verified.service_feasible.item())

    def test_material_descent_certificate_does_not_accept_an_oversized_physical_step(self):
        dtype = torch.float64
        graph = GraphBatch(
            edge_index=torch.tensor([[[0, 1], [1, 2]]]),
            lengths=torch.ones((1, 2), dtype=dtype),
            coords=torch.zeros((1, 3, 2), dtype=dtype),
            demands=torch.tensor([[[1.0], [0.0], [-1.0]]], dtype=dtype),
            node_mask=torch.ones((1, 3), dtype=torch.bool),
            edge_mask=torch.ones((1, 2), dtype=torch.bool),
            budget=torch.tensor([2.0], dtype=dtype),
        )
        adapter = LinearTransportFeedback(gamma=1.0, lambda_fail=0.0)
        chart = adapter.coordinates(graph)
        initial = torch.tensor([[0.25, 0.75]], dtype=torch.float64)
        before = adapter.evaluate(initial, graph)
        eta = 1.0
        result = material_mirror_step(chart, initial, before.share_benefit, eta=eta)
        y = result.shares
        kl = (y * (y / initial).log() - y + initial).sum()
        linear_gain = eta * (before.share_benefit * (y - initial)).sum()
        self.assertGreater(linear_gain.item(), kl.item())
        bad = adapter.evaluate(y, graph)
        self.assertGreater(bad.objective.item(), before.objective.item())
        print(f"Oversized step: objective {before.objective.item():.9g} -> {bad.objective.item():.9g}", flush=True)


if __name__ == "__main__":
    unittest.main()
