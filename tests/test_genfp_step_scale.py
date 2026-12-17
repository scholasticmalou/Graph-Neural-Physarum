"""Structural and end-to-end verification tests for shared initial step scale (`active_cap8` / `span`)."""

import argparse
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]

from src.datasets import generate_delaunay_dataset
from src.determinism import enable_strict_determinism
from src.genfp_exchange import run_exchange_genfp
from src.genfp_rollout import Backtracking, compute_initial_step_scale, run_genfp
from src.hanoi_hydraulics import generate_synthetic_water_dataset
from src.material_coordinates import MaterialCoordinates
from src.transport_feedback import HydraulicTransportFeedback, LinearTransportFeedback


DEVICE = torch.device("cpu")
DTYPE = torch.float64


def _chart(lo_vals, hi_vals, mask_vals=None):
    lo = torch.tensor([lo_vals], dtype=DTYPE, device=DEVICE)
    hi = torch.tensor([hi_vals], dtype=DTYPE, device=DEVICE)
    mask = torch.ones_like(lo, dtype=torch.bool) if mask_vals is None else torch.tensor([mask_vals], dtype=torch.bool, device=DEVICE)
    lengths = torch.where(mask, torch.ones_like(lo), torch.zeros_like(lo))
    c = MaterialCoordinates(
        lengths=lengths,
        budget=torch.tensor([1.0], dtype=DTYPE, device=DEVICE),
        edge_mask=mask,
        exponent=1.0,
        native_min=1e-4,
        native_max=1.0,
    )
    object.__setattr__(c, "lower", torch.where(mask, lo, torch.zeros_like(lo)))
    object.__setattr__(c, "upper", torch.where(mask, hi, torch.zeros_like(hi)))
    return c


class StepScaleTests(unittest.TestCase):
    def test_s1_constant_benefit(self):
        c = _chart([0.05] * 4, [0.9] * 4)
        x = torch.tensor([[0.25] * 4], dtype=DTYPE, device=DEVICE)
        g = torch.tensor([[3.5] * 4], dtype=DTYPE, device=DEVICE)
        for mode in ("span", "active_cap4", "active_cap8", "active_cap16"):
            self.assertEqual(compute_initial_step_scale(c, x, g, initial_scale=1.5, mode=mode), 1.5)

    def test_s2_empty_movable_set_and_single_free_edge(self):
        # All edges fixed (lo == hi): empty movable set -> safe bounded fallback R / 8
        c_fix = _chart([0.25, 0.25, 0.50], [0.25, 0.25, 0.50])
        x_fix = torch.tensor([[0.25, 0.25, 0.50]], dtype=DTYPE, device=DEVICE)
        g = torch.tensor([[10.0, 2.0, 0.0]], dtype=DTYPE, device=DEVICE)
        self.assertAlmostEqual(compute_initial_step_scale(c_fix, x_fix, g, mode="active_cap8"), 8.0 / 10.0, places=12)

        # Single free edge: e0 fixed at 0.3, e2 fixed at 0.3, e1 strictly interior at 0.4
        # Delta_move = max(0, g_r[1] - g_l[1]) == 0 -> safe bounded fallback R / 8
        c_one = _chart([0.3, 0.1, 0.3], [0.3, 0.8, 0.3])
        x_one = torch.tensor([[0.3, 0.4, 0.3]], dtype=DTYPE, device=DEVICE)
        self.assertAlmostEqual(compute_initial_step_scale(c_one, x_one, g, mode="active_cap8"), 8.0 / 10.0, places=12)

    def test_s3_upper_and_lower_boundary_exclusion_and_release(self):
        # e0 pinned at upper bound u0=0.4 with huge g=100; e1,e2 interior with g=3,1; e3 pinned at lower l3=0.1 with g=-50
        c = _chart([0.05, 0.05, 0.05, 0.10], [0.40, 0.80, 0.80, 0.80])
        x = torch.tensor([[0.40, 0.25, 0.25, 0.10]], dtype=DTYPE, device=DEVICE)
        g = torch.tensor([[100.0, 3.0, 1.0, -50.0]], dtype=DTYPE, device=DEVICE)
        # Full span R = 150. Movable E_inc={1,2,3} max g=3; E_dec={0,1,2} min g=1 -> Delta_move = 2.
        # Bounded by R / 8 = 18.75 -> denom = 18.75.
        eta_span = compute_initial_step_scale(c, x, g, mode="span")
        eta_ac8 = compute_initial_step_scale(c, x, g, mode="active_cap8")
        self.assertAlmostEqual(eta_span, 1.0 / 150.0, places=14)
        self.assertAlmostEqual(eta_ac8, 8.0 / 150.0, places=14)

        # Boundary release case: e0 at upper bound u0=0.4 has SMALL g=0 (wants to decrease -> IS in E_dec!)
        # e3 at lower bound l3=0.1 has LARGE g=10 (wants to increase -> IS in E_inc!)
        # Delta_move = g[3] - g[0] = 10 == R -> active_cap8 equals span identically!
        g_rel = torch.tensor([[0.0, 4.0, 6.0, 10.0]], dtype=DTYPE, device=DEVICE)
        self.assertAlmostEqual(
            compute_initial_step_scale(c, x, g_rel, mode="active_cap8"),
            compute_initial_step_scale(c, x, g_rel, mode="span"),
            places=14,
        )

    def test_s4_one_sided_kink_benefit(self):
        # Full span R = max(g_left) - min(g_right); Delta_move = max(0, max_{inc} g_right - min_{dec} g_left)
        c = _chart([0.05, 0.05, 0.05], [0.90, 0.90, 0.90])
        x = torch.tensor([[0.30, 0.35, 0.35]], dtype=DTYPE, device=DEVICE)
        g_r = torch.tensor([[4.0, 1.0, 0.0]], dtype=DTYPE, device=DEVICE)
        g_l = torch.tensor([[16.0, 2.0, 0.0]], dtype=DTYPE, device=DEVICE)
        # R = 16 - 0 = 16; Delta_move = max(0, 4 - 0) = 4; max(4, 16/8=2) = 4 -> eta0 = 1/4 = 0.25
        self.assertAlmostEqual(compute_initial_step_scale(c, x, g_r, g_l, mode="span"), 1.0 / 16.0, places=14)
        self.assertAlmostEqual(compute_initial_step_scale(c, x, g_r, g_l, mode="active_cap8"), 1.0 / 4.0, places=14)

    def test_s5_padding_permutation_shift_and_scale_equivariance(self):
        c = _chart([0.05, 0.05, 0.05, 0.0], [0.40, 0.90, 0.90, 0.0], [True, True, True, False])
        x = torch.tensor([[0.40, 0.35, 0.25, 0.0]], dtype=DTYPE, device=DEVICE)
        g = torch.tensor([[20.0, 5.0, 1.0, float("nan")]], dtype=DTYPE, device=DEVICE)
        g_l = torch.tensor([[25.0, 6.0, 1.0, float("inf")]], dtype=DTYPE, device=DEVICE)
        eta_ref = compute_initial_step_scale(c, x, g, g_l, mode="active_cap8")

        # Permutation (moving padded NaN slot into the middle)
        perm = torch.tensor([2, 3, 0, 1], device=DEVICE)
        c_p = _chart(c.lower[0, perm].tolist(), c.upper[0, perm].tolist(), c.edge_mask[0, perm].tolist())
        eta_perm = compute_initial_step_scale(c_p, x[:, perm], g[:, perm], g_l[:, perm], mode="active_cap8")
        self.assertAlmostEqual(eta_perm, eta_ref, places=14)

        # Common benefit shift invariance: g -> g + 123.456
        shift = 123.456
        g_sh = torch.where(c.edge_mask, g + shift, g)
        gl_sh = torch.where(c.edge_mask, g_l + shift, g_l)
        self.assertAlmostEqual(compute_initial_step_scale(c, x, g_sh, gl_sh, mode="active_cap8"), eta_ref, places=13)

        # Positive scale equivariance: g -> 7.5 * g => eta0 -> eta0 / 7.5
        lam = 7.5
        g_sc = torch.where(c.edge_mask, g * lam, g)
        gl_sc = torch.where(c.edge_mask, g_l * lam, g_l)
        self.assertAlmostEqual(compute_initial_step_scale(c, x, g_sc, gl_sc, mode="active_cap8"), eta_ref / lam, places=14)

    def test_s6_end_to_end_mirror_and_exchange_rollouts(self):
        enable_strict_determinism(0)
        lin_g = generate_delaunay_dataset(
            1, 8, 8, regime="multicommodity_fullcover", seed=5533, dtype=DTYPE, num_scenarios=8,
        ).to(DEVICE)
        lin_adp = LinearTransportFeedback(gamma=0.5, lambda_fail=0.5)
        lc = lin_adp.coordinates(lin_g)
        lin_init = torch.where(lc.edge_mask, lc.to_shares(lc.lengths.new_ones(lc.lengths.shape)), 0.0)
        lin_init = lin_init / lin_init.sum(dim=-1, keepdim=True)
        r_m = run_genfp(lin_adp, lin_g, lin_init, steps=5, step_scale_mode="active_cap8")
        r_e = run_exchange_genfp(lin_adp, lin_g, lin_init, steps=5, alpha_0=1.5, step_scale_mode="active_cap8")
        self.assertLess(r_m.last.feedback.objective.item(), r_m.initial.feedback.objective.item())
        self.assertLess(r_e.last.feedback.objective.item(), r_e.initial.feedback.objective.item())
        self.assertLessEqual(abs(r_m.last.shares.sum().item() - 1.0), 1e-10)
        self.assertLessEqual(abs(r_e.last.shares.sum().item() - 1.0), 1e-10)

        wat_g = generate_synthetic_water_dataset(1, 16, 16, seed=7701, num_scenarios=2, dtype=DTYPE).to(DEVICE)
        wat_adp = HydraulicTransportFeedback(lambda_fail=0.5)
        wc = wat_adp.coordinates(wat_g)
        wat_init = torch.where(wc.edge_mask, wc.to_shares(wc.lengths.new_ones(wc.lengths.shape)), 0.0)
        wat_init = wat_init / wat_init.sum(dim=-1, keepdim=True)
        r_w = run_genfp(wat_adp, wat_g, wat_init, steps=5, service_tol_m=1e-4, step_scale_mode="active_cap8")
        self.assertLess(r_w.last.feedback.objective.item(), r_w.initial.feedback.objective.item())
        self.assertLessEqual(abs(r_w.last.shares.sum().item() - 1.0), 1e-10)


def main():
    global DEVICE
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    args, _ = parser.parse_known_args()
    DEVICE = torch.device(args.device)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(StepScaleTests)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    if not res.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
