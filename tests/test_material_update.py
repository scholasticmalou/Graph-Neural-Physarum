"""Independent optimality checks for the common entropic material step."""

import unittest

import numpy as np
from scipy.optimize import minimize
import torch

from src.material_coordinates import MaterialCoordinates
from src.material_update import MaterialUpdateNumericsError, material_mirror_step


def tensor(values):
    return torch.tensor(values, dtype=torch.float64)


def make_chart(lower, *, cap_ratio=None, mask=None):
    lower = tensor(lower)
    mask = torch.ones_like(lower, dtype=torch.bool) if mask is None else mask
    return MaterialCoordinates(
        lower, torch.ones(lower.size(0), dtype=lower.dtype), mask, 1.0, 1.0, native_max=cap_ratio,
    )


class MaterialMirrorStepTests(unittest.TestCase):
    def test_rejects_invalid_inputs_without_repair(self):
        mask = torch.tensor([[True, True, False]])
        chart = make_chart([[0.2, 0.2, 0.0]], cap_ratio=4.0, mask=mask)
        x = tensor([[0.5, 0.5, 0.0]])
        g = tensor([[1.0, -1.0, float("nan")]])
        for bad_x in ([[0.5, 0.4, 0]], [[0.5, 0.5, 0.01]], [[0.1, 0.9, 0]], [[0.0, 1.0, 0]]):
            with self.subTest(bad_x=bad_x), self.assertRaises(ValueError):
                material_mirror_step(chart, tensor(bad_x), g, eta=1.0)
        for bad_eta in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(bad_eta=bad_eta), self.assertRaises(ValueError):
                material_mirror_step(chart, x, g, eta=bad_eta)
        with self.assertRaisesRegex(ValueError, "input tolerance"):
            material_mirror_step(chart, x * 0.5, g, eta=1.0, input_atol=1.0)
        for bad_response in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(bad_response=bad_response), self.assertRaises(ValueError):
                material_mirror_step(chart, x, g, eta=1.0, response=tensor([[1.0, bad_response, 0.0]]))
        with self.assertRaisesRegex(ValueError, "benefit"):
            material_mirror_step(chart, x, g.flip(-1), eta=1.0)
        with self.assertRaisesRegex(ValueError, "forward"):
            material_mirror_step(chart, x.requires_grad_(), g, eta=1.0)

    def test_empty_box_or_unresolvable_dual_fails_closed(self):
        # The chart's ingestion tolerance is looser than the step's output contract.
        empty = make_chart([[0.5, 0.5000000000005]])
        with self.assertRaisesRegex(ValueError, "empty"):
            material_mirror_step(empty, tensor([[0.5, 0.5]]), tensor([[1.0, 0.0]]), eta=1.0)
        chart = make_chart([[0.1, 0.1]])
        with self.assertRaises(MaterialUpdateNumericsError):
            material_mirror_step(chart, tensor([[0.5, 0.5]]), tensor([[-1e308, 1e308]]), eta=2.0)

    def test_interior_unit_multiplier_matches_normalized_exponential(self):
        chart = make_chart([[0.01, 0.01, 0.01]])
        x = tensor([[0.2, 0.35, 0.45]])
        g = tensor([[0.7, -0.2, 1.0]])
        eta = 0.3
        y = material_mirror_step(chart, x, g, eta=eta)
        expected = (x.log() + eta * g).softmax(dim=-1)
        torch.testing.assert_close(y.shares, expected, atol=2e-13, rtol=0)
        torch.testing.assert_close(y.budget_residual, y.shares.sum(-1) - 1, atol=0, rtol=0)
        self.assertLessEqual(y.budget_residual.abs().max().item(), 1e-13)
        self.assertEqual(y.box_violation.max().item(), 0)
        uniform_response = material_mirror_step(chart, x, g, eta=eta / 2, response=torch.full_like(x, 2.0))
        torch.testing.assert_close(y.shares, uniform_response.shares, atol=2e-13, rtol=0)

    def test_boundaries_release_or_stay_by_kkt_not_by_freezing(self):
        chart = make_chart([[0.2, 0.2]], cap_ratio=4.0)
        x = tensor([[0.2, 0.8]])
        for response in (None, tensor([[1.7, 0.4]])):
            released = material_mirror_step(chart, x, tensor([[1.0, 0.0]]), eta=0.4, response=response)
            self.assertGreater(released.shares[0, 0].item(), 0.2)
            self.assertLess(released.shares[0, 1].item(), 0.8)
            stationary = material_mirror_step(chart, x, tensor([[0.0, 1.0]]), eta=0.4, response=response)
            torch.testing.assert_close(stationary.shares, x, atol=2e-13, rtol=0)
            # Finite but steep drive has a saturated solution and may have many multipliers.
            saturated = material_mirror_step(chart, x, tensor([[1e4, -1e4]]), eta=1.0, response=response)
            torch.testing.assert_close(saturated.shares, x.flip(-1), atol=2e-13, rtol=0)

    def test_matches_independent_constrained_minimizer(self):
        mask = torch.tensor([[True, True, True, True, False]])
        chart = make_chart([[0.10, 0.13, 0.03, 0.18, 0.0]], cap_ratio=4.0, mask=mask)
        x = tensor([[0.29, 0.23, 0.09, 0.39, 0.0]])
        g = tensor([[4.0, -0.5, -2.0, 0.8, float("nan")]])
        response = tensor([[1.7, 0.35, 1.2, 3.0, float("nan")]])
        eta = 0.6
        actual = material_mirror_step(chart, x, g, eta=eta, response=response).shares
        self.assertEqual(actual[~mask].item(), 0)
        lo, hi = chart.lower[mask].numpy(), chart.upper[mask].numpy()
        x0, benefit, s = x[mask].numpy(), g[mask].numpy(), response[mask].numpy()

        def entropy(y):
            return np.sum((y * np.log(y / x0) - y + x0) / s)

        def objective(y):
            return entropy(y) - eta * benefit @ (y - x0)

        oracle = minimize(
            objective, x0, jac=lambda y: np.log(y / x0) / s - eta * benefit, method="SLSQP",
            bounds=list(zip(lo, hi)),
            constraints=[{"type": "eq", "fun": lambda y: y.sum() - 1, "jac": lambda y: np.ones_like(y)}],
            options={"ftol": 1e-13, "maxiter": 100},
        )
        self.assertTrue(oracle.success, oracle.message)
        y = actual[mask].numpy()
        np.testing.assert_allclose(y, oracle.x, atol=2e-7, rtol=0)
        self.assertAlmostEqual(objective(y), oracle.fun, places=12)
        self.assertLess(entropy(y), eta * benefit @ (y - x0))
        self.assertTrue(np.any(y == hi))
        unit = material_mirror_step(chart, x, g, eta=eta).shares
        self.assertGreater((unit - actual).abs().max().item(), 0.01)

    def test_mask_permutation_shift_and_stationary_row_in_batch(self):
        mask = torch.tensor([[True, True, True, False], [True, True, False, False]])
        lower = [[0.07, 0.11, 0.16, 0.0], [0.4, 0.6, 0.0, 0.0]]
        chart = make_chart(lower, mask=mask)
        x = tensor([[0.2, 0.35, 0.45, 0.0], [0.4, 0.6, 0.0, 0.0]])
        g = tensor([[0.75, -0.25, 1.0, float("nan")], [1e5, -1e5, float("inf"), float("nan")]])
        s = tensor([[0.55, 2.0, 0.75, 0.0], [0.7, 1.5, 0.0, 0.0]])
        eta = 0.7
        y = material_mirror_step(chart, x, g, eta=eta, response=s).shares
        self.assertTrue(torch.equal(y[1], x[1]))
        equal = material_mirror_step(chart, x, torch.ones_like(x), eta=eta, response=s).shares
        torch.testing.assert_close(equal, x, atol=2e-13, rtol=0)
        order = [3, 1, 0, 2]
        permuted_chart = make_chart(tensor(lower)[:, order].tolist(), mask=mask[:, order])
        changed = material_mirror_step(
            permuted_chart, x[:, order], (g + 2048.0)[:, order], eta=eta, response=s[:, order],
        ).shares
        torch.testing.assert_close(changed, y[:, order], atol=2e-13, rtol=0)

    def test_budget_does_not_accumulate_drift_across_steps(self):
        chart = make_chart([[0.06, 0.17, 0.15, 0.12]], cap_ratio=4.0)
        x = tensor([[0.2, 0.3, 0.22, 0.28]])
        for t in range(48):
            result = material_mirror_step(chart, x, tensor([[2.0, -0.5, -1.0, 1.0]]).roll(t, -1), eta=0.4)
            chart.require_feasible(result.shares, atol=1e-13)
            x = result.shares


if __name__ == "__main__":
    unittest.main()
