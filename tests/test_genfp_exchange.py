"""Verification gates E1-E6 for Exchange-Law GenFP (src/genfp_exchange.py)."""

import argparse
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]

from src.datasets import generate_delaunay_dataset
from src.determinism import enable_strict_determinism
from src.genfp_exchange import (
    ExchangeStrengthGNN,
    LineGraphAdjacency,
    attach_exchange_gradient,
    build_exchange_laplacian,
    material_exchange_step,
    run_exchange_genfp,
)
from src.genfp_policy import terminal_objective
from src.genfp_rollout import Backtracking
from src.hanoi_hydraulics import generate_synthetic_water_dataset
from src.material_coordinates import MaterialCoordinates
from src.transport_feedback import HydraulicTransportFeedback, LinearTransportFeedback


DEVICE = torch.device("cpu")
DTYPE = torch.float64


def _make_chart(lo_vals, hi_vals, mask_vals=None):
    lo = torch.tensor([lo_vals], dtype=DTYPE, device=DEVICE)
    hi = torch.tensor([hi_vals], dtype=DTYPE, device=DEVICE)
    if mask_vals is None:
        mask = torch.ones_like(lo, dtype=torch.bool)
    else:
        mask = torch.tensor([mask_vals], dtype=torch.bool, device=DEVICE)
    lengths = torch.where(mask, torch.ones_like(lo), torch.zeros_like(lo))
    chart = MaterialCoordinates(
        lengths=lengths,
        budget=torch.tensor([1.0], dtype=DTYPE, device=DEVICE),
        edge_mask=mask,
        exponent=1.0,
        native_min=1e-4,
        native_max=1.0,
    )
    object.__setattr__(chart, "lower", torch.where(mask, lo, torch.zeros_like(lo)))
    object.__setattr__(chart, "upper", torch.where(mask, hi, torch.zeros_like(hi)))
    return chart


class ExchangeLawGenFPTests(unittest.TestCase):
    def test_e1_zero_init_recovers_analytical_global_pool(self):
        # 4-edge graph with padding slot 4
        edges = torch.tensor([[[0, 1, 2, 0, -9], [1, 2, 3, 2, -9]]], device=DEVICE)
        nodes = torch.tensor([[True, True, True, True, False]], device=DEVICE)
        mask = torch.tensor([[True, True, True, True, False]], device=DEVICE)
        graph = SimpleNamespace(edge_index=edges, node_mask=nodes, edge_mask=mask)
        chart = _make_chart([0.05, 0.05, 0.05, 0.05, 0.0], [0.9, 0.9, 0.9, 0.9, 0.0], [True, True, True, True, False])
        shares = torch.tensor([[0.15, 0.25, 0.35, 0.25, 0.0]], dtype=DTYPE, device=DEVICE)
        g = torch.tensor([[1.2, 0.4, 2.0, -0.3, 0.0]], dtype=DTYPE, device=DEVICE)
        feats = torch.randn((1, 5, 7), dtype=DTYPE, device=DEVICE)
        feats[0, 4, :] = float("nan")

        model = ExchangeStrengthGNN(width=16, alpha_0=1.5, kappa=2.0).to(device=DEVICE, dtype=DTYPE)
        lg = LineGraphAdjacency(graph)
        W = model.exchange_matrix(chart, shares, feats, lg)

        x_v = shares[0, :4]
        W_expected = 1.5 * (x_v[:, None] * x_v[None, :])
        W_expected.fill_diagonal_(0.0)
        torch.testing.assert_close(W, W_expected, atol=1e-15, rtol=0.0)

        # Verify exact §4.1 continuous flow tangent: L_{W_ref} g == alpha_0 * x_i * (g_i - nu_x)
        L_W = build_exchange_laplacian(W)
        g_v = g[0, :4]
        nu_x = (x_v * g_v).sum()
        ode_rhs = 1.5 * x_v * (g_v - nu_x)
        torch.testing.assert_close(L_W @ g_v, ode_rhs, atol=1e-14, rtol=0.0)

        # Verify discrete step matches analytical tangent for interior small eta
        eta = 1e-3
        cand = material_exchange_step(chart, shares, g, W, eta=eta)
        torch.testing.assert_close((cand.shares[0, :4] - x_v) / eta, ode_rhs, atol=1e-12, rtol=0.0)

    def test_e2_conservation_box_and_lyapunov_descent(self):
        torch.manual_seed(7)
        M = 10
        chart = _make_chart([0.03] * M, [0.35] * M)
        x = torch.linspace(0.05, 0.15, M, dtype=DTYPE, device=DEVICE)
        x = (x / x.sum()).unsqueeze(0)
        g = torch.randn((1, M), dtype=DTYPE, device=DEVICE)
        A = torch.rand((M, M), dtype=DTYPE, device=DEVICE) + 0.05
        W = 0.5 * (A + A.T)
        W.fill_diagonal_(0.0)

        for eta in (1e-3, 0.1, 2.0, 20.0):
            cand = material_exchange_step(chart, x, g, W, eta=eta)
            y = cand.shares
            self.assertLessEqual(abs(float(y.sum().item()) - 1.0), 1e-12)
            self.assertTrue((y >= chart.lower - 1e-12).all().item())
            self.assertTrue((y <= chart.upper + 1e-12).all().item())
            descent = float((g * (y - x)).sum().item())
            self.assertGreater(descent, 0.0)

    def test_e3_exact_boundary_release_and_stationarity(self):
        chart = _make_chart([0.2, 0.2], [0.8, 0.8])
        x = torch.tensor([[0.2, 0.8]], dtype=DTYPE, device=DEVICE)
        W = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=DTYPE, device=DEVICE)

        # Case 1: g = (1, 0) -> lower-bound edge wants to increase, upper-bound edge wants to decrease -> MUST release!
        g_release = torch.tensor([[1.0, 0.0]], dtype=DTYPE, device=DEVICE)
        cand_rel = material_exchange_step(chart, x, g_release, W, eta=0.2)
        self.assertGreater(cand_rel.shares[0, 0].item(), 0.2 + 1e-3)
        self.assertLess(cand_rel.shares[0, 1].item(), 0.8 - 1e-3)
        self.assertAlmostEqual(cand_rel.shares.sum().item(), 1.0, places=12)
        self.assertGreater((g_release * (cand_rel.shares - x)).sum().item(), 0.0)

        # Case 2: g = (0, 1) -> lower-bound edge wants to decrease, upper-bound wants to increase -> MUST stay stationary!
        g_stay = torch.tensor([[0.0, 1.0]], dtype=DTYPE, device=DEVICE)
        cand_stay = material_exchange_step(chart, x, g_stay, W, eta=0.2)
        torch.testing.assert_close(cand_stay.shares, x, atol=1e-12, rtol=0.0)

    def test_e4a_counterexample_disconnected_components(self):
        # Two disconnected components: Comp A edges {0, 1} on nodes {0,1,2}; Comp B edges {2, 3} on nodes {3,4,5}.
        edges = torch.tensor([[[0, 1, 3, 4], [1, 2, 4, 5]]], device=DEVICE)
        nodes = torch.tensor([[True] * 6], device=DEVICE)
        mask = torch.tensor([[True] * 4], device=DEVICE)
        graph = SimpleNamespace(edge_index=edges, node_mask=nodes, edge_mask=mask)
        chart = _make_chart([0.05] * 4, [0.45] * 4)
        x = torch.tensor([[0.25, 0.25, 0.25, 0.25]], dtype=DTYPE, device=DEVICE)
        g = torch.tensor([[1.0, 1.0, 0.0, 0.0]], dtype=DTYPE, device=DEVICE)

        lg = LineGraphAdjacency(graph)
        # Purely local exchange matrix (zero between components) stalls at FALSE equilibrium!
        W_local = lg.adj_matrix.double()
        cand_local = material_exchange_step(chart, x, g, W_local, eta=0.5, allow_disconnected=True)
        torch.testing.assert_close(cand_local.shares, x, atol=1e-12, rtol=0.0)

        # Hybrid ExchangeStrengthGNN (even with nonzero random weights!) MUST transfer across components!
        torch.manual_seed(11)
        model = ExchangeStrengthGNN(width=16, alpha_0=1.0, kappa=2.0).to(device=DEVICE, dtype=DTYPE)
        with torch.no_grad():
            model.pair_head[-1].weight.normal_(0.0, 0.5)
        feats = torch.randn((1, 4, 7), dtype=DTYPE, device=DEVICE)
        W_hybrid = model.exchange_matrix(chart, x, feats, lg)
        cand_hybrid = material_exchange_step(chart, x, g, W_hybrid, eta=0.5)
        self.assertGreater(cand_hybrid.shares[0, :2].sum().item(), 0.5 + 1e-3)
        self.assertLess(cand_hybrid.shares[0, 2:].sum().item(), 0.5 - 1e-3)
        self.assertGreater((g * (cand_hybrid.shares - x)).sum().item(), 1e-3)

    def test_e4b_counterexample_connected_graph_with_pinned_bridge(self):
        # Connected 3-edge chain: e0=(0,1), e1=(1,2) [pinned thin bridge at lower bound], e2=(2,3).
        edges = torch.tensor([[[0, 1, 2], [1, 2, 3]]], device=DEVICE)
        nodes = torch.tensor([[True] * 4], device=DEVICE)
        mask = torch.tensor([[True] * 3], device=DEVICE)
        graph = SimpleNamespace(edge_index=edges, node_mask=nodes, edge_mask=mask)
        eps_bridge = 1e-4
        chart = _make_chart([0.05, eps_bridge, 0.05], [0.95, 0.95, 0.95])
        x = torch.tensor([[0.49995, eps_bridge, 0.49995]], dtype=DTYPE, device=DEVICE)
        g = torch.tensor([[1.0, 0.0, 0.2]], dtype=DTYPE, device=DEVICE)

        lg = LineGraphAdjacency(graph)
        x_v = x[0]
        # 1) Purely local x_i*x_j exchange (zero non-adjacent weight) is choked by the thin bridge (O(eps_bridge))
        W_local = lg.adj_matrix.double() * (x_v[:, None] * x_v[None, :])
        cand_local = material_exchange_step(chart, x, g, W_local, eta=0.5, allow_disconnected=False)
        local_transfer = float((cand_local.shares[0, 0] - x[0, 0]).item())
        self.assertLess(local_transfer, 5e-4)

        # 2) Hybrid ExchangeStrengthGNN bypasses the pinned thin bridge directly via w_{02} = alpha_0 * x_0 * x_2!
        model = ExchangeStrengthGNN(width=16, alpha_0=1.0, kappa=2.0).to(device=DEVICE, dtype=DTYPE)
        feats = torch.randn((1, 3, 7), dtype=DTYPE, device=DEVICE)
        W_hybrid = model.exchange_matrix(chart, x, feats, lg)
        cand_hybrid = material_exchange_step(chart, x, g, W_hybrid, eta=0.5)
        hybrid_transfer = float((cand_hybrid.shares[0, 0] - x[0, 0]).item())
        self.assertGreater(hybrid_transfer, 0.05)
        self.assertGreater(hybrid_transfer, 100.0 * max(local_transfer, 1e-12))
        self.assertAlmostEqual(cand_hybrid.shares[0, 1].item(), eps_bridge, places=11)
        self.assertGreater((g * (cand_hybrid.shares - x)).sum().item(), 0.04)

    def test_e5_implicit_vjp_gradcheck_interior_and_boundary(self):
        # Test exact implicit VJP against finite differences (torch.autograd.gradcheck)
        # Parameterize x on the simplex via x_in = z / z.sum() so finite-diff perturbations preserve sum(x)==1.
        for name, lo_v, hi_v, x_v, g_v, eta in (
            (
                "interior",
                [0.02, 0.02, 0.02, 0.02, 0.02],
                [0.80, 0.80, 0.80, 0.80, 0.80],
                [0.20, 0.20, 0.20, 0.20, 0.20],
                [1.1, 0.6, 0.1, -0.3, -0.8],
                0.05,
            ),
            (
                "boundary_active",
                [0.05, 0.05, 0.05, 0.05, 0.05],
                [0.32, 0.50, 0.50, 0.50, 0.50],
                [0.29, 0.25, 0.22, 0.16, 0.08],
                [2.5, 0.4, 0.1, -0.2, -2.5],
                0.25,
            ),
        ):
            with self.subTest(case=name):
                chart = _make_chart(lo_v, hi_v)
                z0 = torch.tensor([x_v], dtype=DTYPE, device=DEVICE, requires_grad=True)
                g = torch.tensor([g_v], dtype=DTYPE, device=DEVICE)
                M = len(x_v)
                torch.manual_seed(19)
                raw = (torch.rand((M, M), dtype=DTYPE, device=DEVICE) * 0.5 + 0.2).requires_grad_(True)

                def fn(z_in, raw_in):
                    x_in = z_in / z_in.sum(dim=-1, keepdim=True)
                    W_sym = 0.5 * (raw_in + raw_in.T)
                    W_sym = W_sym - torch.diag(torch.diag(W_sym))
                    cand = material_exchange_step(chart, x_in.detach(), g, W_sym.detach(), eta=eta)
                    return attach_exchange_gradient(chart, x_in, W_sym, cand, g, eta=eta)

                # Confirm boundary_active really hits bounds while having free edges
                W_test = 0.5 * (raw.detach() + raw.detach().T)
                W_test.fill_diagonal_(0.0)
                c_test = material_exchange_step(chart, z0.detach(), g, W_test, eta=eta)
                if name == "boundary_active":
                    self.assertTrue((~c_test.free_mask[0]).any().item())
                    self.assertGreaterEqual(int(c_test.free_mask[0].sum().item()), 2)

                self.assertTrue(
                    torch.autograd.gradcheck(fn, (z0, raw), eps=1e-6, atol=1e-4, rtol=1e-3)
                )

    def test_e6_invariance_and_end_to_end_linear_and_water_rollouts(self):
        # 1. Permutation, endpoint flip, node relabeling, and padding invariance
        edges = torch.tensor([[[0, 1, 3, 0, -123], [1, 2, 4, 2, -123]]], device=DEVICE)
        nodes = torch.tensor([[True] * 5 + [False]], device=DEVICE)
        mask = torch.tensor([[True] * 4 + [False]], device=DEVICE)
        graph = SimpleNamespace(edge_index=edges, node_mask=nodes, edge_mask=mask)
        chart = _make_chart([0.05] * 4 + [0.0], [0.9] * 4 + [0.0], [True] * 4 + [False])
        shares = torch.tensor([[0.15, 0.30, 0.25, 0.30, 0.0]], dtype=DTYPE, device=DEVICE)
        torch.manual_seed(23)
        feats = torch.randn((1, 5, 7), dtype=DTYPE, device=DEVICE)
        feats[0, 4, :] = float("nan")

        model = ExchangeStrengthGNN(width=16, alpha_0=1.2, kappa=2.0).to(device=DEVICE, dtype=DTYPE)
        with torch.no_grad():
            model.pair_head[-1].weight.normal_(0.0, 0.4)
            model.pair_head[-1].bias.fill_(0.05)

        W_orig = model.exchange_matrix(chart, shares, feats, LineGraphAdjacency(graph))

        perm = torch.tensor([3, 4, 1, 2, 0], device=DEVICE)
        relabel = torch.tensor([4, 2, 0, 3, 1, 5], device=DEVICE)
        perm_mask = mask[:, perm]
        padded = edges.flip(1)[:, :, perm]
        padded = torch.where(perm_mask[:, None], relabel[padded.clamp_min(0)], -456)
        permuted = SimpleNamespace(edge_index=padded, node_mask=nodes, edge_mask=perm_mask)
        chart_p = _make_chart(
            chart.lower[0, perm].tolist(), chart.upper[0, perm].tolist(), perm_mask[0].tolist()
        )
        W_perm = model.exchange_matrix(chart_p, shares[:, perm], feats[:, perm], LineGraphAdjacency(permuted))

        # Map original valid indices 0..3 into their positions inside valid indices of permuted graph
        valid_perm_orig_idx = perm[perm_mask[0]]  # tensor([3, 1, 2, 0])
        W_expected_perm = W_orig[valid_perm_orig_idx][:, valid_perm_orig_idx]
        torch.testing.assert_close(W_perm, W_expected_perm, atol=1e-13, rtol=0.0)

        # 2. End-to-end 15-step Linear rollout + gradient flow
        enable_strict_determinism(0)
        lin_graph = generate_delaunay_dataset(
            1, 8, 8, regime="multicommodity_fullcover", seed=5533, dtype=DTYPE, num_scenarios=8,
        ).to(DEVICE)
        lin_adapter = LinearTransportFeedback(gamma=0.5, lambda_fail=0.5)
        lin_chart = lin_adapter.coordinates(lin_graph)
        lin_init = lin_chart.to_shares(lin_chart.lengths.new_ones(lin_chart.lengths.shape))
        lin_init = torch.where(lin_chart.edge_mask, lin_init, 0.0)
        lin_init = lin_init / lin_init.sum(dim=-1, keepdim=True)

        with torch.no_grad():
            ref = run_exchange_genfp(lin_adapter, lin_graph, lin_init, steps=15, alpha_0=1.5, warm_start=True)
            zero_model = ExchangeStrengthGNN(width=16, alpha_0=1.5, kappa=2.0).to(device=DEVICE, dtype=DTYPE)
            zero_res = run_exchange_genfp(
                lin_adapter, lin_graph, lin_init, steps=15,
                exchange_policy=zero_model.bind_rollout(lin_graph), warm_start=True,
            )
            torch.testing.assert_close(ref.last.shares, zero_res.last.shares, atol=1e-13, rtol=0.0)
            self.assertEqual(ref.trace, zero_res.trace)

        opt = torch.optim.Adam(zero_model.parameters(), lr=0.005)
        for it in range(2):
            opt.zero_grad()
            reg = []
            res = run_exchange_genfp(
                lin_adapter, lin_graph, lin_init, steps=15,
                exchange_policy=zero_model.bind_rollout(lin_graph, log_var_sink=reg), warm_start=True,
            )
            self.assertGreater(len(res.trace), 0)
            self.assertLessEqual(abs(res.last.shares.sum().item() - 1.0), 1e-10)
            loss = terminal_objective(res.last) / ref.last.feedback.objective.detach().abs().clamp_min(1e-12)
            loss = loss.mean() + 0.02 * torch.stack(reg).mean()
            loss.backward()
            readout_grad = zero_model.pair_head[-1].weight.grad
            self.assertTrue(torch.isfinite(readout_grad).all().item())
            self.assertGreater(readout_grad.abs().sum().item(), 0.0)
            if it == 1:
                enc_grad = zero_model.edge_encoder[0].weight.grad
                self.assertTrue(torch.isfinite(enc_grad).all().item())
                self.assertGreater(enc_grad.abs().sum().item(), 0.0)
                self.assertFalse(torch.equal(res.last.shares, ref.last.shares))
            opt.step()

        # 3. End-to-end 15-step Water rollout + gradient flow
        water_graph = generate_synthetic_water_dataset(
            1, 16, 16, seed=7701, num_scenarios=2, dtype=DTYPE,
        ).to(DEVICE)
        water_adapter = HydraulicTransportFeedback(lambda_fail=0.5)
        w_chart = water_adapter.coordinates(water_graph)
        water_init = w_chart.to_shares(w_chart.lengths.new_ones(w_chart.lengths.shape))
        water_init = torch.where(w_chart.edge_mask, water_init, 0.0)
        water_init = water_init / water_init.sum(dim=-1, keepdim=True)
        w_model = ExchangeStrengthGNN(width=16, alpha_0=1.5, kappa=2.0).to(device=DEVICE, dtype=DTYPE)
        with torch.no_grad():
            w_ref = run_exchange_genfp(
                water_adapter, water_graph, water_init, steps=15, alpha_0=1.5,
                service_tol_m=1e-4, warm_start=True,
            )
            w_zero = run_exchange_genfp(
                water_adapter, water_graph, water_init, steps=15,
                exchange_policy=w_model.bind_rollout(water_graph),
                service_tol_m=1e-4, warm_start=True,
            )
            torch.testing.assert_close(w_ref.last.shares, w_zero.last.shares, atol=1e-13, rtol=0.0)
        reg_w = []
        w_res = run_exchange_genfp(
            water_adapter, water_graph, water_init, steps=15,
            exchange_policy=w_model.bind_rollout(water_graph, log_var_sink=reg_w),
            service_tol_m=1e-4, warm_start=True,
        )
        loss_w = (terminal_objective(w_res.last) / w_ref.last.feedback.objective.detach().abs().clamp_min(1e-12)).mean()
        loss_w = loss_w + 0.02 * torch.stack(reg_w).mean()
        loss_w.backward()
        self.assertTrue(torch.isfinite(w_model.pair_head[-1].weight.grad).all().item())
        self.assertGreater(w_model.pair_head[-1].weight.grad.abs().sum().item(), 0.0)

    def test_e7_one_sided_kink_counterexample_and_exact_directional_qp(self):
        # 1) Counterexample where midpoint fails with NEGATIVE directional gain at a stationary kink:
        #    x=(0.5, 0.5), g_r=(1.0, 0.9), g_l=(1.0, 2.0).
        #    True directional residual = max(0, 1.0-2.0, 0.9-1.0) = 0 -> x is a strict local optimum!
        chart2 = _make_chart([0.1, 0.1], [0.9, 0.9])
        x2 = torch.tensor([[0.5, 0.5]], dtype=DTYPE, device=DEVICE)
        g_r = torch.tensor([[1.0, 0.9]], dtype=DTYPE, device=DEVICE)
        g_l = torch.tensor([[1.0, 2.0]], dtype=DTYPE, device=DEVICE)
        W2 = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=DTYPE, device=DEVICE)

        # Confirm naive midpoint produces a false step with negative directional gain!
        g_mid = 0.5 * (g_r + g_l)
        cand_mid = material_exchange_step(chart2, x2, g_mid, W2, eta=0.1)
        d_mid = cand_mid.shares - x2
        gain_mid = float(torch.where(d_mid < 0.0, g_l, g_r).mul(d_mid).sum().item())
        self.assertLess(gain_mid, -1e-3)

        # Exact one-sided directional solver MUST stay stationary at x!
        cand_exact = material_exchange_step(chart2, x2, g_r, W2, left_share_benefit=g_l, eta=0.1)
        torch.testing.assert_close(cand_exact.shares, x2, atol=1e-12, rtol=0.0)

        # 2) Active kink move uses exact right slope (1.5), NOT midpoint (1.75):
        g_r2 = torch.tensor([[1.0, 1.5]], dtype=DTYPE, device=DEVICE)
        cand_move = material_exchange_step(chart2, x2, g_r2, W2, left_share_benefit=g_l, eta=0.1)
        expected_y = torch.tensor([[0.45, 0.55]], dtype=DTYPE, device=DEVICE)
        torch.testing.assert_close(cand_move.shares, expected_y, atol=1e-12, rtol=0.0)
        d_move = cand_move.shares - x2
        gain_move = float(torch.where(d_move < 0.0, g_l, g_r2).mul(d_move).sum().item())
        self.assertGreater(gain_move, 0.02)

        # 3) 3-edge mixed case: e0 free increasing, e1 pinned at kink (g_r=0.5, g_l=2.5), e2 free decreasing
        #    + exact implicit VJP gradcheck wrt W across the kink!
        chart3 = _make_chart([0.05, 0.05, 0.05], [0.90, 0.90, 0.90])
        x3 = torch.tensor([[0.30, 0.35, 0.35]], dtype=DTYPE, device=DEVICE)
        gr3 = torch.tensor([[2.0, 0.5, 0.0]], dtype=DTYPE, device=DEVICE)
        gl3 = torch.tensor([[2.0, 2.5, 0.0]], dtype=DTYPE, device=DEVICE)
        raw3 = torch.tensor(
            [[0.0, 0.4, 0.6], [0.4, 0.0, 0.5], [0.6, 0.5, 0.0]],
            dtype=DTYPE, device=DEVICE, requires_grad=True,
        )
        cand3 = material_exchange_step(chart3, x3, gr3, raw3.detach(), left_share_benefit=gl3, eta=0.05)
        self.assertAlmostEqual(cand3.shares[0, 1].item(), 0.35, places=11)  # e1 stays pinned at kink!
        self.assertGreater(cand3.shares[0, 0].item(), 0.30 + 1e-3)
        self.assertLess(cand3.shares[0, 2].item(), 0.35 - 1e-3)
        self.assertFalse(bool(cand3.free_mask[0, 1].item()))
        self.assertTrue(bool(cand3.free_mask[0, 0].item()) and bool(cand3.free_mask[0, 2].item()))

        def fn_kink(z_in, raw_in):
            x_in = z_in / z_in.sum(dim=-1, keepdim=True)
            W_sym = 0.5 * (raw_in + raw_in.T)
            W_sym = W_sym - torch.diag(torch.diag(W_sym))
            c = material_exchange_step(chart3, x_in.detach(), gr3, W_sym.detach(), left_share_benefit=gl3, eta=0.05)
            return attach_exchange_gradient(chart3, x_in, W_sym, c, gr3, eta=0.05, left_share_benefit=gl3)

        # Exact joint (x, W) gradcheck on mixed F + K (reproduces GENFP_AB_REVIEW P1 counterexample!)
        z3 = x3.clone().detach().requires_grad_(True)
        self.assertTrue(torch.autograd.gradcheck(fn_kink, (z3, raw3), eps=1e-6, atol=1e-4, rtol=1e-3))

        # 4) All-kink-pinned identity on budget tangent (F empty, B empty, K == E):
        #    Both edges pinned at kink -> y == x locally -> exact identity state gradient & zero W gradient!
        z2_allk = x2.clone().detach().requires_grad_(True)
        gr2_allk = torch.tensor([[0.5, 0.6]], dtype=DTYPE, device=DEVICE)
        gl2_allk = torch.tensor([[2.0, 2.2]], dtype=DTYPE, device=DEVICE)
        raw2 = torch.tensor([[0.0, 0.8], [0.8, 0.0]], dtype=DTYPE, device=DEVICE, requires_grad=True)

        def fn_all_kink(z_in, raw_in):
            x_in = z_in / z_in.sum(dim=-1, keepdim=True)
            W_sym = 0.5 * (raw_in + raw_in.T)
            W_sym = W_sym - torch.diag(torch.diag(W_sym))
            c = material_exchange_step(chart2, x_in.detach(), gr2_allk, W_sym.detach(), left_share_benefit=gl2_allk, eta=0.1)
            return attach_exchange_gradient(chart2, x_in, W_sym, c, gr2_allk, eta=0.1, left_share_benefit=gl2_allk)

        self.assertTrue(torch.autograd.gradcheck(fn_all_kink, (z2_allk, raw2), eps=1e-6, atol=1e-4, rtol=1e-3))

        # 5) 4-edge mixed F + B + K (e0 free inc, e1 kink-pinned K, e2 box-lower-pinned B, e3 free dec)
        #    + 2-step chained gradient through a kink!
        chart4 = _make_chart([0.05, 0.05, 0.10, 0.05], [0.85, 0.85, 0.85, 0.85])
        z4 = torch.tensor([[0.30, 0.25, 0.12, 0.33]], dtype=DTYPE, device=DEVICE, requires_grad=True)
        gr4 = torch.tensor([[2.5, 0.4, -4.0, 0.0]], dtype=DTYPE, device=DEVICE)
        gl4 = torch.tensor([[2.5, 2.8, -4.0, 0.0]], dtype=DTYPE, device=DEVICE)
        torch.manual_seed(31)
        raw4 = (torch.rand((4, 4), dtype=DTYPE, device=DEVICE) * 0.4 + 0.3).requires_grad_(True)
        W4_t = 0.5 * (raw4.detach() + raw4.detach().T)
        W4_t.fill_diagonal_(0.0)
        c4_t = material_exchange_step(chart4, z4.detach(), gr4, W4_t, left_share_benefit=gl4, eta=0.05)
        self.assertTrue(bool(c4_t.kink_active_mask[0, 1].item()))
        self.assertTrue(bool(c4_t.box_active_mask[0, 2].item()))
        self.assertTrue(bool(c4_t.free_mask[0, 0].item()) and bool(c4_t.free_mask[0, 3].item()))

        def fn_mixed_fbk(z_in, raw_in):
            x_in = z_in / z_in.sum(dim=-1, keepdim=True)
            W_sym = 0.5 * (raw_in + raw_in.T)
            W_sym = W_sym - torch.diag(torch.diag(W_sym))
            c = material_exchange_step(chart4, x_in.detach(), gr4, W_sym.detach(), left_share_benefit=gl4, eta=0.05)
            return attach_exchange_gradient(chart4, x_in, W_sym, c, gr4, eta=0.05, left_share_benefit=gl4)

        self.assertTrue(torch.autograd.gradcheck(fn_mixed_fbk, (z4, raw4), eps=1e-6, atol=1e-4, rtol=1e-3))

        # 2-step chained gradient through a kink (fixed feedback per step, testing chain dx_1 -> x_2)
        def fn_two_step_kink(z_in, raw_in):
            x0 = z_in / z_in.sum(dim=-1, keepdim=True)
            W_sym = 0.5 * (raw_in + raw_in.T)
            W_sym = W_sym - torch.diag(torch.diag(W_sym))
            c1 = material_exchange_step(chart3, x0.detach(), gr3, W_sym.detach(), left_share_benefit=gl3, eta=0.02)
            x1 = attach_exchange_gradient(chart3, x0, W_sym, c1, gr3, eta=0.02, left_share_benefit=gl3)
            c2 = material_exchange_step(chart3, x1.detach(), gr3, W_sym.detach(), left_share_benefit=gl3, eta=0.02)
            return attach_exchange_gradient(chart3, x1, W_sym, c2, gr3, eta=0.02, left_share_benefit=gl3)

        self.assertTrue(torch.autograd.gradcheck(fn_two_step_kink, (z3, raw3), eps=1e-6, atol=1e-4, rtol=1e-3))

    def test_e8_material_share_weighted_participation_norm(self):
        # Verify x_lse_conserved: zero-init recovery, positivity/symmetry, exact W' = W / Z^2,
        # pre-shift regularization parity (no +(log Z)^2), and permutation/padding invariance!
        edges = torch.tensor([[[0, 1, 2, 0, -9], [1, 2, 3, 2, -9]]], device=DEVICE)
        nodes = torch.tensor([[True] * 4 + [False]], device=DEVICE)
        mask = torch.tensor([[True] * 4 + [False]], device=DEVICE)
        graph = SimpleNamespace(edge_index=edges, node_mask=nodes, edge_mask=mask)
        chart = _make_chart([0.05] * 4 + [0.0], [0.9] * 4 + [0.0], [True] * 4 + [False])
        shares = torch.tensor([[0.55, 0.25, 0.15, 0.05, 0.0]], dtype=DTYPE, device=DEVICE)
        torch.manual_seed(43)
        feats = torch.randn((1, 5, 7), dtype=DTYPE, device=DEVICE)
        feats[0, 4, :] = float("nan")
        lg = LineGraphAdjacency(graph)

        m_old = ExchangeStrengthGNN(
            width=16, alpha_0=1.5, kappa=2.0, use_node_participation=True,
            node_log_bound=0.5, max_local_log=1.0, participation_norm="unweighted",
        ).to(device=DEVICE, dtype=DTYPE)
        m_new = ExchangeStrengthGNN(
            width=16, alpha_0=1.5, kappa=2.0, use_node_participation=True,
            node_log_bound=0.5, max_local_log=1.0, participation_norm="x_lse_conserved",
        ).to(device=DEVICE, dtype=DTYPE)
        m_new.load_state_dict(m_old.state_dict())

        # Zero-init recovery
        W_zero = m_new.exchange_matrix(chart, shares, feats, lg)
        x_v = shares[0, :4]
        W_ref = 1.5 * (x_v[:, None] * x_v[None, :])
        W_ref.fill_diagonal_(0.0)
        torch.testing.assert_close(W_zero, W_ref, atol=1e-15, rtol=0.0)

        # Nonzero weights: verify exact W_new == W_old / Z^2 AND identical pre-shift regularization!
        with torch.no_grad():
            m_old.part_head.weight.normal_(0.0, 0.6)
            m_old.pair_head[-1].weight.normal_(0.0, 0.4)
            m_new.load_state_dict(m_old.state_dict())
        reg_old, reg_new = [], []
        W_old = m_old.exchange_matrix(chart, shares, feats, lg, log_var_sink=reg_old)
        W_new = m_new.exchange_matrix(chart, shares, feats, lg, log_var_sink=reg_new)

        # Compute exact Z = sum_i x_i exp(s_c[i])
        with torch.no_grad():
            h = m_old.edge_encoder(feats[0, :4])
            raw_s = m_old.part_head(h).flatten().double()
            s_c = 0.5 * (raw_s - raw_s.mean()).tanh()
            s_c = s_c - s_c.mean()
            Z = float((x_v * s_c.exp()).sum().item())
        self.assertGreater(abs(Z - 1.0), 1e-3)
        torch.testing.assert_close(W_new, W_old / (Z * Z), atol=1e-13, rtol=0.0)
        torch.testing.assert_close(W_new, W_new.T, atol=1e-15, rtol=0.0)
        self.assertTrue((W_new[~torch.eye(4, dtype=torch.bool, device=DEVICE)] > 0.0).all().item())
        # Regularization parity (exact same pre-shift mean(s_c^2) + mean(log_loc^2))
        torch.testing.assert_close(reg_new[0], reg_old[0], atol=1e-15, rtol=0.0)
        torch.testing.assert_close(reg_new[1], reg_old[1], atol=1e-15, rtol=0.0)

        # Permutation & padding invariance
        perm = torch.tensor([3, 4, 1, 2, 0], device=DEVICE)
        perm_mask = mask[:, perm]
        padded = torch.where(perm_mask[:, None], edges[:, :, perm].clamp_min(0), -99)
        g_p = SimpleNamespace(edge_index=padded, node_mask=nodes, edge_mask=perm_mask)
        c_p = _make_chart(chart.lower[0, perm].tolist(), chart.upper[0, perm].tolist(), perm_mask[0].tolist())
        W_p = m_new.exchange_matrix(c_p, shares[:, perm], feats[:, perm], LineGraphAdjacency(g_p))
        vp = perm[perm_mask[0]]
        torch.testing.assert_close(W_p, W_new[vp][:, vp], atol=1e-13, rtol=0.0)


def main():
    global DEVICE
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    args, rest = parser.parse_known_args()
    DEVICE = torch.device(args.device)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ExchangeLawGenFPTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
