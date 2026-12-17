"""Structural tests for the shared material chart; no optimizer or physics solver."""

import unittest

import torch

from src.material_coordinates import MaterialCoordinates


def make_chart(**options):
    fields = dict(
        lengths=torch.tensor([[2.0, 1.0, float("nan")], [3.0, 2.0, 5.0]], dtype=torch.float64),
        budget=torch.tensor([8.0, 20.0], dtype=torch.float64),
        edge_mask=torch.tensor([[True, True, False], [True, True, True]]),
        exponent=2.0,
        coefficient=2.0,
        native_min=0.5,
        native_max=2.0,
    )
    fields.update(options)
    return MaterialCoordinates(**fields)


class MaterialCoordinatesTests(unittest.TestCase):
    def test_material_round_trip_ignores_padding(self):
        chart = make_chart()
        shares = torch.tensor([[0.5, 0.5, 0.0], [0.3, 0.2, 0.5]], dtype=torch.float64)
        native = chart.to_native(shares)
        torch.testing.assert_close(native[1], torch.ones(3, dtype=torch.float64))
        native[0, 2] = float("nan")
        torch.testing.assert_close(chart.to_shares(native), shares, atol=1e-14, rtol=0)
        chart.require_feasible(shares)
        self.assertEqual(native.dtype, torch.float64)

    def test_bounds_convert_without_renormalizing(self):
        chart = make_chart()
        torch.testing.assert_close(
            chart.lower, torch.tensor([[0.125, 0.0625, 0], [0.075, 0.05, 0.125]], dtype=torch.float64),
        )
        torch.testing.assert_close(chart.upper, 16.0 * chart.lower)
        original = chart.to_shares(torch.ones_like(chart.lower))
        self.assertAlmostEqual(float(original[0].sum()), 0.75)
        with self.assertRaisesRegex(ValueError, "budget"):
            chart.require_feasible(original)

    def test_share_benefit_matches_coordinate_chain_rule(self):
        chart = make_chart()
        shares = torch.tensor([[0.5, 0.5, 0.0], [0.3, 0.2, 0.5]], dtype=torch.float64, requires_grad=True)
        native = chart.to_native(shares)
        beta = torch.tensor([[1.0, -1.0, 1.0], [0.1, 2.0, 1.0]], dtype=torch.float64)
        objective = (beta * native).sum()
        native_grad, share_grad = torch.autograd.grad(objective, (native, shares))
        safe_native = torch.where(chart.edge_mask, native.detach(), 1.0)
        safe_length = torch.where(chart.edge_mask, chart.lengths, 1.0)
        unit_benefit = -native_grad / (4.0 * safe_native * safe_length)
        converted = chart.to_unit_benefit(native, native_grad)
        torch.testing.assert_close(converted[chart.edge_mask], unit_benefit[chart.edge_mask])
        torch.testing.assert_close(chart.to_share_benefit(converted), -share_grad, atol=1e-13, rtol=1e-13)

    def test_rejects_invalid_metadata(self):
        invalid = [
            {"lengths": torch.zeros(2, 3)},
            {"budget": torch.tensor([8.0, 0.0])},
            {"budget": torch.tensor([0.1, 20.0])},
            {"budget": torch.tensor([800.0, 20.0])},
            {"edge_mask": torch.zeros((2, 3), dtype=torch.bool)},
            {"exponent": 0.0},
            {"native_max": 0.1},
        ]
        for values in invalid:
            with self.subTest(values=values), self.assertRaises(ValueError):
                make_chart(**values)

    def test_rejects_invalid_designs_instead_of_repairing_them(self):
        chart = make_chart()
        valid = torch.tensor([[0.5, 0.5, 0.0], [0.3, 0.2, 0.5]], dtype=torch.float64)
        for index, replacement, message in [
            ((0, 1), float("nan"), "finite"),
            ((0, 1), 0.0, "positive"),
            ((0, 2), 0.01, "padding"),
            ((1, 0), 0.01, "budget"),
        ]:
            invalid = valid.clone()
            invalid[index] = replacement
            with self.subTest(value=replacement), self.assertRaisesRegex(ValueError, message):
                chart.require_feasible(invalid)
        invalid = valid.clone()
        invalid[1] = torch.tensor([0.95, 0.01, 0.04], dtype=torch.float64)
        with self.assertRaisesRegex(ValueError, "bounds"):
            chart.require_feasible(invalid)


if __name__ == "__main__":
    unittest.main()
