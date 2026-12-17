"""Negative and positive component gates; no Phase B training or performance claims."""

from __future__ import annotations

import math
import os
import unittest

import torch
from torch import nn

from src.determinism import enable_strict_determinism
from src.generalized_physarum import run_generalized_physarum_fixed_point
from src.hanoi_hydraulics import generate_synthetic_water_dataset
from src.hanoi_models import run_nonlinear_gen_physarum_fp
from src.phase_b_metrics import phase_b_gate, summarize_pairs
from src.phase_b_training import domain_loss, joint_train_step, training_denominator
from src.sndlib import load_sndlib_network
from src.unified_updater import ConstantScaleUpdater, LinearKirchhoffAdapter, UnifiedGraphScaleUpdater, WaterHydraulicsAdapter


DEVICE = torch.device(os.getenv("PHASE_B_TEST_DEVICE", "cpu"))


class TestPhaseB(unittest.TestCase):
    def setUp(self):
        enable_strict_determinism(11)

    def test_negative_policy_boundaries(self):
        model = UnifiedGraphScaleUpdater(hidden_dim=4).to(DEVICE)
        with self.assertRaises(ValueError):
            model.predict_scale(torch.zeros(1, 3, 4, device=DEVICE), torch.zeros(1, 3, dtype=torch.bool, device=DEVICE))
        mask = torch.tensor([[True, True, False]], device=DEVICE)
        with self.assertRaises(ValueError):
            model.predict_scale(torch.zeros(1, 3, 2, device=DEVICE), mask)
        with self.assertRaises(ValueError):
            model.predict_scale(torch.full((1, 3, 4), float("nan"), device=DEVICE), mask)
        # A fake per-edge readout must not be broadcast as a legitimate graph output.
        model.graph_readout = nn.Linear(8, 3).to(DEVICE)
        with self.assertRaises(ValueError):
            model.predict_scale(torch.zeros(1, 3, 4, device=DEVICE), mask)
        for fake in ([0.0, 0.0], [-1.0, 5.0], [float("nan"), 2.0]):
            with self.assertRaises(ValueError):
                training_denominator(torch.tensor(fake, device=DEVICE))
        denom, eps = training_denominator(torch.tensor([0.0, 2.0, 6.0], device=DEVICE))
        self.assertEqual(eps, 0.002)
        self.assertEqual(denom.tolist(), [0.002, 2.0, 6.0])

    def test_mean_and_max_exclude_padding_and_respect_permutations(self):
        model = UnifiedGraphScaleUpdater(hidden_dim=4).to(DEVICE)
        # The identity isolates pool semantics, including an all-negative maximum.
        model.net = nn.Identity()
        x = torch.tensor([[[-6.0, -4.0, 1.0, 1.0], [-2.0, -4.0, 3.0, 1.0]]], device=DEVICE)
        mask = torch.ones((1, 2), dtype=torch.bool, device=DEVICE)
        expected = torch.tensor([[-4., -4., 2., 1., -2., -4., 3., 1.]], device=DEVICE)
        torch.testing.assert_close(model.pool(x, mask), expected, rtol=0, atol=0)
        padded = torch.cat((x.flip(1), torch.full((1, 2, 4), torch.nan, device=DEVICE)), dim=1)
        padded_mask = torch.tensor([[True, True, False, False]], device=DEVICE)
        torch.testing.assert_close(model.pool(padded, padded_mask), expected, rtol=0, atol=0)
        with torch.no_grad():
            model.graph_readout.bias.fill_(-0.4)
            model.graph_readout.weight[0, 4] = 0.1
        scale = model.predict_scale(padded, padded_mask)
        expected_scale = math.exp(math.log(5) * math.tanh(-0.6))
        torch.testing.assert_close(scale, scale.new_tensor([[expected_scale, expected_scale, 1., 1.]]))

    def test_rollout_identity_and_nonunit_response(self):
        lb = load_sndlib_network("polska", candidate_mode="real_only")[0].to(DEVICE)
        wb = generate_synthetic_water_dataset(1, 16, 18, num_scenarios=2, seed=1101).to(DEVICE)
        opts = dict(gamma=0.5, lambda_fail=0.5, damping=2.5, d_min=1e-4, d_fail_ratio=1e-3)
        la = LinearKirchhoffAdapter(**opts, monotone_safeguard=True)
        wa = WaterHydraulicsAdapter(lambda_fail=0.5, nom_head_weight=500.0)
        model = UnifiedGraphScaleUpdater(hidden_dim=8).to(DEVICE).eval()
        with torch.inference_mode():
            ld, trace, scales = model.rollout(lb, la, num_steps=8, return_all_w=True, return_scales=True)
            self.assertGreater(model.last_domain_state["backtrack_events"], 0)
            for step, (design, scale) in enumerate(zip(trace, scales), 1):
                ref = run_generalized_physarum_fixed_point(lb, **opts, monotone_safeguard=True, num_steps=step)
                self.assertTrue(torch.equal(design, ref))
                self.assertTrue(torch.equal(scale, torch.ones_like(scale)))
            wd, water_trace, _ = model.rollout(wb, wa, num_steps=4, return_all_w=True)
            _, original_trace, _ = ConstantScaleUpdater(1.0).rollout(wb, wa, num_steps=4, return_all_w=True)
            for observed, expected in zip(water_trace, original_trace):
                self.assertTrue(torch.equal(observed, expected))
            ref_w = run_nonlinear_gen_physarum_fp(wb, num_steps=4, lambda_fail=0.5, nom_head_weight=500.0)
            self.assertTrue(torch.equal(wd, ref_w))
            model.graph_readout.bias.fill_(-1.0)
            l2, _, _ = model.rollout(lb, la, num_steps=8)
            w2, _, _ = model.rollout(wb, wa, num_steps=4)
            self.assertFalse(torch.equal(l2, ld))
            self.assertFalse(torch.equal(w2, wd))

    def test_joint_step_updates_once_with_both_domain_gradients(self):
        lb = load_sndlib_network("polska", candidate_mode="real_only")[0].to(DEVICE)
        wb = generate_synthetic_water_dataset(2, 16, 18, num_scenarios=2, seed=1101).to(DEVICE)
        la, wa = LinearKirchhoffAdapter(gamma=0.5, lambda_fail=0.5), WaterHydraulicsAdapter(lambda_fail=0.5, nom_head_weight=500.)
        a = (la, lb, torch.ones(lb.batch_size, device=DEVICE))
        b = (wa, wb, torch.full((wb.batch_size,), 100_000., device=DEVICE))
        model = UnifiedGraphScaleUpdater(hidden_dim=8).to(DEVICE)
        lr = 0.1
        optimizer = torch.optim.SGD(model.parameters(), lr=lr)
        with self.assertRaises(TypeError):
            joint_train_step(model, optimizer, a, a, steps=2)
        invalid = (wa, wb, -b[-1])
        initial = [p.detach().clone() for p in model.parameters()]
        with self.assertRaises(ValueError):
            joint_train_step(model, optimizer, a, invalid, steps=2)
        for p, start in zip(model.parameters(), initial):
            self.assertTrue(torch.equal(p, start))
        joint = 0.5 * domain_loss(model, *a, steps=2) + 0.5 * domain_loss(model, *b, steps=2)
        expected = torch.autograd.grad(joint, tuple(model.parameters()))
        d = joint_train_step(model, optimizer, a, b, steps=2)
        self.assertGreater(d["linear_grad_norm"], 0.)
        self.assertGreater(d["water_grad_norm"], 0.)
        for p, start, grad in zip(model.parameters(), initial, expected):
            torch.testing.assert_close(p, start - lr * grad)

    def test_paired_statistics_and_claim_gates(self):
        def r(total, *, feas=True, budget=10., tol=0.):
            return dict(delivered_total=total, delivered_feasible=feas, budget_ms=budget, feas_tol_m=tol)

        a = [("small", 0, 0, r(0.90), r(1.)), ("large", 0, 0, r(102.), r(100.))]
        s = summarize_pairs(a, water=False)
        self.assertAlmostEqual(s["mean_graph_change_pct"], -4.)  # ratio of means gives positive change
        with self.assertRaises(ValueError):
            summarize_pairs(a + a, water=False)
        with self.assertRaises(ValueError):
            summarize_pairs([("bad", 0, 0, r(1., tol=1e-4), r(1.))], water=True)
        with self.assertRaises(ValueError):
            summarize_pairs([("bad", 0, 0, r(1.), r(1., budget=12.))], water=True)
        w = summarize_pairs([("only", 0, 0, r(None, feas=False), r(None, feas=False))], water=True)
        self.assertEqual(w["coverage"], 0.)
        self.assertIsNone(w["mean_graph_change_pct"])
        self.assertFalse(phase_b_gate(s, w)["passed"])


if __name__ == "__main__":
    unittest.main()
