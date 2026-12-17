"""Frozen topology and multiplier decomposition checks."""

from pathlib import Path
import sys
import unittest

import networkx as nx
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from diagnose_genfp_history_scale import _paired, multiplier_factors, sparse_view
from src.datasets import generate_delaunay_dataset
from src.material_update import material_mirror_step
from test_material_update import make_chart, tensor


class HistoryScaleTests(unittest.TestCase):
    def test_sparse_graph_keeps_demands_budget_and_connectivity(self):
        dense = generate_delaunay_dataset(1, 24, 24, seed=612061, dtype=torch.float64)
        sparse = sparse_view(dense, 0)
        self.assertEqual(int(sparse.edge_mask.sum()), 36)
        self.assertTrue(torch.equal(sparse.edge_mask, sparse_view(dense, 0).edge_mask))
        self.assertIs(sparse.demands, dense.demands)
        self.assertIs(sparse.budget, dense.budget)
        self.assertTrue((~sparse.edge_mask | dense.edge_mask).all())
        g = nx.Graph()
        g.add_nodes_from(range(24))
        g.add_edges_from(dense.edge_index[0, :, sparse.edge_mask[0]].t().tolist())
        self.assertTrue(nx.is_connected(g))

    def test_scale_is_equivalent_to_scaling_eta_and_padding_is_neutral(self):
        mask = torch.tensor([[True, True, True, False]])
        chart = make_chart([[0.08, 0.06, 0.12, 0.0]], mask=mask)
        x = tensor([[0.21, 0.34, 0.45, 0.0]])
        g = tensor([[0.8, 1.3, -2.0, float("nan")]])
        s = tensor([[0.9, 2.1, 4.0, float("nan")]])
        mu, relative, _, _ = multiplier_factors(s, mask)
        self.assertEqual(relative[~mask].item(), 1.0)
        torch.testing.assert_close(relative[mask].log().mean(), tensor(0.0), atol=1e-15, rtol=0)
        torch.testing.assert_close((relative * mu)[mask], s[mask], atol=1e-15, rtol=0)
        before = material_mirror_step(chart, x, g, response=s, eta=0.7).shares
        after = material_mirror_step(chart, x, g, response=relative, eta=0.7 * mu.item()).shares
        torch.testing.assert_close(before, after, atol=1e-13, rtol=0)

    def test_joint_resampling_preserves_known_paired_effect(self):
        base = np.arange(1, 21).reshape(5, 4)
        result = _paired(0.99 * base, base, np.array(["large", "large", "small", "small"]))
        self.assertAlmostEqual(result["mean_relative_objective_pct"], -1.0)
        self.assertEqual(result["graph_wins"], 4)
        np.testing.assert_allclose(result["graph_seed_bootstrap95_pct"], [-1, -1], rtol=0, atol=1e-12)
