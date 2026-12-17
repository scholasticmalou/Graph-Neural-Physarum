"""Negative and end-to-end gates for the Dyn7 neighborhood response."""

import argparse
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]

from analyze_genfp_factorized import _compare
from run_genfp_factorized import _run_graph
from run_genfp_factorized_water import _run_water_graph
from src.datasets import generate_delaunay_dataset
from src.determinism import enable_strict_determinism
from src.genfp_factorized import ConstantGlobalScalePolicy, FactorizedResponsePolicy, _EdgeIncidence
from src.genfp_policy import terminal_objective
from src.hanoi_hydraulics import generate_synthetic_water_dataset
from src.transport_feedback import HydraulicTransportFeedback


DEVICE = torch.device("cpu")
FAST_CUDA = False
DTYPE = torch.float64


def _policy(mode):
    return FactorizedResponsePolicy(
        ConstantGlobalScalePolicy(1.5), rel_width=8,
        feature_mode="universal_dyn7", relative_head_mode=mode,
    ).to(device=DEVICE, dtype=DTYPE)


def _synthetic_incidence():
    edges = torch.tensor([[[0, 1, 3, 5, -123], [1, 2, 4, 6, -123]]], device=DEVICE)
    nodes = torch.tensor([[True] * 7 + [False]], device=DEVICE)
    mask = torch.tensor([[True] * 4 + [False]], device=DEVICE)
    obs = torch.zeros((1, 5, 7), device=DEVICE, dtype=DTYPE)
    obs[0, :, 0] = torch.tensor([0.0, 1.0, 3.0, 2.0, float("nan")], device=DEVICE, dtype=DTYPE)
    return SimpleNamespace(edge_index=edges, node_mask=nodes, edge_mask=mask), obs


class NeighborhoodTests(unittest.TestCase):
    def test_paired_validation_uses_graph_identity(self):
        rows = [
            dict(density=density, size="small", index=i, total=score, tries=[1],
                 inputs_sha256=f"{density}-{i}")
            for density in ("dense", "sparse") for i, score in enumerate((10.0, 20.0))
        ]
        self.assertEqual(_compare([rows], [rows[::-1]])["all"]["mean_rel_pct"], 0.0)
        wrong = [{**rows[0], "inputs_sha256": "wrong"}, *rows[1:]]
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            _compare([rows], [wrong])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            _compare([rows], [rows + [rows[0]]])

    def test_rewiring_changes_only_neighborhood_logits(self):
        graph, obs = _synthetic_incidence()
        rewired = SimpleNamespace(**{**vars(graph), "edge_index": graph.edge_index[:, :, [0, 2, 1, 3, 4]]})
        local, graph_head = (_policy(m).relative_head for m in ("capacity", "neighborhood"))
        self.assertEqual(sum(p.numel() for p in local.parameters()), sum(p.numel() for p in graph_head.parameters()))
        with torch.no_grad():
            graph_head.message_encoder[0].weight.zero_()
            graph_head.message_encoder[0].bias.zero_()
            graph_head.message_encoder[0].weight[0, 0] = 1.0
            graph_head.message_readout.weight[0, 0] = 1.0
            graph_head.message_readout.bias.fill_(0.1)
        local.load_state_dict(graph_head.state_dict())
        a, b = _EdgeIncidence(graph), _EdgeIncidence(rewired)
        local_a, local_b = local.raw_logits(graph, obs, a), local.raw_logits(rewired, obs, b)
        torch.testing.assert_close(local_a, local_b, atol=0.0, rtol=0.0)
        g0, g1 = graph_head.raw_logits(graph, obs, a), graph_head.raw_logits(rewired, obs, b)
        positive_features = torch.tensor([1.0, 3.0], device=DEVICE, dtype=DTYPE)
        expected = 0.1 + 0.5 * torch.nn.functional.silu(positive_features)
        torch.testing.assert_close(torch.stack((g0[0], g1[0])), expected)
        self.assertEqual(g0[3].item(), 0.0)
        self.assertEqual(g1[3].item(), 0.0)

        # Reverse endpoints, relabel nodes, and move padding between valid graph rows.
        perm = torch.tensor([3, 4, 1, 2, 0], device=DEVICE)
        relabel = torch.tensor([5, 2, 4, 6, 0, 3, 1, 7], device=DEVICE)
        padded = graph.edge_index.flip(1)[:, :, perm]
        perm_mask = graph.edge_mask[:, perm]
        padded = torch.where(perm_mask[:, None], relabel[padded.clamp_min(0)], -456)
        permuted = SimpleNamespace(edge_index=padded, node_mask=graph.node_mask, edge_mask=perm_mask)
        x = torch.zeros_like(obs[..., 0])
        log_r = graph_head.relative_log_response(graph, x, obs, incidence=a)
        mp = graph_head.relative_log_response(permuted, x, obs[:, perm], incidence=_EdgeIncidence(permuted))
        torch.testing.assert_close(mp, log_r[:, perm], atol=2e-15, rtol=0.0)
        self.assertLess(abs(log_r[graph.edge_mask].mean().item()), 2e-15)
        self.assertTrue((log_r.abs() <= graph_head.log_bound).all().item())

    def test_invalid_graph_does_not_fall_back(self):
        graph, _ = _synthetic_incidence()
        policy = _policy("neighborhood")
        with self.assertRaisesRegex(ValueError, "Bind.*graph"):
            policy.bind_rollout()
        for endpoint in (-1, 7, 8, 0):
            edges = graph.edge_index.clone()
            edges[0, 1, 0] = endpoint
            broken = SimpleNamespace(**{**vars(graph), "edge_index": edges})
            with self.assertRaises(ValueError):
                policy.bind_rollout(graph=broken)
        bound = policy.bind_rollout(graph=graph)
        with self.assertRaisesRegex(ValueError, "masks differ"):
            bound(SimpleNamespace(edge_mask=graph.edge_mask.flip(-1)), None, None)

    def test_zero_residual_matches_nonzero_dyn7_and_rng(self):
        graph, obs = _synthetic_incidence()
        torch.manual_seed(62)
        original = _policy("pointwise")
        next_draw = torch.rand(4)
        torch.manual_seed(62)
        new = _policy("neighborhood")
        self.assertTrue(torch.equal(torch.rand(4), next_draw))
        with torch.no_grad():
            original.relative_head.net[-1].weight.fill_(0.15)
        for mode in ("capacity", "neighborhood"):
            policy = _policy(mode)
            missing, unexpected = policy.load_state_dict(original.state_dict(), strict=False)
            self.assertEqual(len(missing), 4)
            self.assertFalse(unexpected)
            a = original.relative_head.raw_logits(graph, obs)
            b = policy.relative_head.raw_logits(graph, obs, _EdgeIncidence(graph))
            torch.testing.assert_close(a, b, atol=0.0, rtol=0.0)

    def _rollout_and_train_gate(self, run):
        with torch.no_grad():
            fixed = run(ConstantGlobalScalePolicy(1.5))
            for mode in ("capacity", "neighborhood"):
                zero = run(_policy(mode))
                self.assertTrue(torch.equal(fixed.last.shares, zero.last.shares))
                self.assertEqual(fixed.trace, zero.trace)

        model = _policy("neighborhood")
        opt = torch.optim.Adam(model.parameters(), lr=0.003)
        for iteration in range(2):
            opt.zero_grad()
            reg = []
            result = run(model, log_var_sink=reg)
            self.assertTrue(all(t.status == "accepted" for t in result.trace))
            self.assertTrue(reg)
            self.assertLessEqual(abs(result.last.shares.sum().item() - 1.0), 1e-10)
            ref = run(None).last.feedback.objective.detach().abs().clamp_min(1e-12)
            loss = (terminal_objective(result.last) / ref).mean() + 0.02 * torch.stack(reg).mean()
            loss.backward()
            readout = model.relative_head.message_readout.weight.grad
            self.assertTrue(torch.isfinite(readout).all().item())
            self.assertGreater(readout.abs().sum().item(), 0.0)
            if iteration:
                encoder = model.relative_head.message_encoder[0].weight.grad
                self.assertTrue(torch.isfinite(encoder).all().item())
                self.assertGreater(encoder.abs().sum().item(), 0.0)
                self.assertFalse(torch.equal(result.last.shares, fixed.last.shares))
            opt.step()

    def test_neighborhood_in_linear_rollout(self):
        graph = generate_delaunay_dataset(
            1, 8, 8, regime="multicommodity_fullcover", seed=5533, dtype=DTYPE, num_scenarios=8,
        ).to(DEVICE)
        self._rollout_and_train_gate(lambda policy, **kw: _run_graph(
            graph, policy, steps=15, fast_cuda=FAST_CUDA, **kw,
        ))

    def test_neighborhood_in_water_rollout(self):
        graph = generate_synthetic_water_dataset(
            1, 16, 16, seed=7701, num_scenarios=2, dtype=DTYPE,
        ).to(DEVICE)
        adapter = HydraulicTransportFeedback(lambda_fail=0.5)
        self._rollout_and_train_gate(lambda policy, **kw: _run_water_graph(
            adapter, graph, policy, steps=15, **kw,
        ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--fast-cuda", action="store_true")
    args, tests = parser.parse_known_args()
    DEVICE = torch.device(args.device)
    FAST_CUDA = args.fast_cuda
    torch.set_num_threads(2)
    enable_strict_determinism(42)
    unittest.main(argv=[sys.argv[0], *tests], verbosity=2)
