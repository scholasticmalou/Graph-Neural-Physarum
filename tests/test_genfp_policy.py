"""Policy symmetry, branch-local differentiation, and real training gradients."""

import unittest

import torch

from src.datasets import generate_delaunay_dataset
from src.genfp_policy import EdgeResponse, terminal_objective
from src.genfp_rollout import run_genfp
from src.hanoi_hydraulics import generate_synthetic_water_dataset
from src.hanoi_models import run_uniform_water
from src.material_update import attach_material_gradient, material_mirror_step
from src.physics import uniform_conductance
from src.transport_feedback import HydraulicTransportFeedback, LinearTransportFeedback
from test_material_update import make_chart, tensor


class GenFPPolicyTests(unittest.TestCase):
    def test_implicit_gradient_on_the_same_active_set(self):
        chart = make_chart([[0.10, 0.13, 0.03, 0.18]], cap_ratio=4.0)
        x = tensor([[0.29, 0.23, 0.09, 0.39]]).requires_grad_()
        s = tensor([[1.7, 0.35, 1.2, 3.0]]).requires_grad_()
        g = tensor([[4.0, -0.5, -2.0, 0.8]])
        d_x, d_s, v = tensor([[0.1, -0.4, 0.2, 0.1]]), tensor([[0.1, -0.05, 0.1, 0.8]]), tensor([[2.0, -3.0, 4.0, 1.0]])
        eps = 1e-5

        def solve(x, s):
            return material_mirror_step(chart, x.detach(), g, response=s.detach(), eta=0.6).shares

        y = solve(x, s)
        self.assertTrue((y == chart.upper).any())
        attached = attach_material_gradient(chart, x, s, y)
        self.assertTrue(torch.equal(y, attached))
        (attached * v).sum().backward()
        expected = ((solve(x + eps * d_x, s + eps * d_s) - solve(x - eps * d_x, s - eps * d_s)) * v).sum() / (2 * eps)
        actual = (x.grad * d_x + s.grad * d_s).sum()
        torch.testing.assert_close(actual, expected, atol=3e-8, rtol=0)
        self.assertTrue(torch.equal(s.grad[y == chart.upper], torch.zeros_like(s.grad[y == chart.upper])))

    def test_heterogeneous_policy_is_bounded_and_permutation_padding_invariant(self):
        from types import SimpleNamespace
        torch.manual_seed(333)
        p = EdgeResponse().double()
        with torch.no_grad():
            p.net[-1].weight.normal_(std=0.3)
        chart = make_chart([[0.04, 0.06, 0.13]])
        x, g = tensor([[0.2, 0.35, 0.45]]), tensor([[1.0, -0.4, 0.3]])
        fb = SimpleNamespace(share_benefit=g, left_share_benefit=None)
        s = p(chart, x, fb)
        self.assertGreater((s.max() - s.min()).item(), 0.01)
        self.assertTrue(((0.2 <= s) & (s <= 5.0)).all())
        padded = make_chart([[0.13, 0.0, 0.04, 0.06]], mask=torch.tensor([[True, False, True, True]]))
        p_g = SimpleNamespace(share_benefit=tensor([[0.3, float("nan"), 1, -0.4]]), left_share_benefit=None)
        p_s = p(padded, tensor([[0.45, 0.0, 0.2, 0.35]]), p_g)
        torch.testing.assert_close(p_s[:, [2, 3, 0]], s, atol=1e-14, rtol=0)
        self.assertEqual(p_s[0, 1].item(), 1.0)
        y = material_mirror_step(chart, x, g, eta=0.2, response=s.detach()).shares
        unit = material_mirror_step(chart, x, g, eta=0.2).shares
        self.assertGreater((y - unit).abs().max().item(), 1e-3)
        chart.require_feasible(y, atol=1e-13)

    def test_both_domains_replay_units_and_backpropagate_real_terminal_scores(self):
        for domain in ("linear", "water"):
            with self.subTest(domain=domain):
                if domain == "linear":
                    batch = generate_delaunay_dataset(1, 9, 9, seed=51, dtype=torch.float64)
                    adapter = LinearTransportFeedback()
                    native = uniform_conductance(batch.lengths, batch.budget, adapter.gamma, edge_mask=batch.edge_mask)
                else:
                    batch = generate_synthetic_water_dataset(1, 16, 16, seed=1101, dtype=torch.float64)
                    adapter = HydraulicTransportFeedback()
                    native = run_uniform_water(batch)
                chart = adapter.coordinates(batch)
                x = chart.to_shares(native)
                torch.manual_seed(42)
                policy = EdgeResponse().double()
                opt = torch.optim.Adam(policy.parameters(), lr=0.003)
                unit = run_genfp(adapter, batch, x, steps=3)
                learned = run_genfp(adapter, batch, x, steps=3, response_policy=policy)
                self.assertGreaterEqual(sum(row.status == "accepted" for row in unit.trace), 2)
                self.assertEqual(unit.trace, learned.trace)
                self.assertTrue(torch.equal(unit.last.shares, learned.last.shares))
                loss = terminal_objective(learned.last)
                self.assertEqual(loss.item(), learned.last.feedback.objective.item())
                (loss / loss.detach().abs().clamp_min(1e-12)).mean().backward()
                grad = policy.net[-1].weight.grad
                self.assertTrue(torch.isfinite(grad).all())
                self.assertGreater(grad.abs().max().item(), 1e-8)
                opt.step()
                changed = run_genfp(adapter, batch, x, steps=3, response_policy=policy)
                self.assertGreater((changed.last.shares - unit.last.shares).abs().max().item(), 1e-7)
                chart.require_feasible(changed.last.shares, atol=1e-13)
