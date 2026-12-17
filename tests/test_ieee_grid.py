"""Unit tests for MATPOWER IEEE DC-Kirchhoff power grid loader and N-1 LODF physics."""

from __future__ import annotations

import torch

from src.ieee_grid import IEEE_BENCHMARK_CASES, load_ieee_grid
from src.physics import compute_n_minus_1_dissipation, solve_kirchhoff, uniform_conductance


def test_all_five_ieee_cases_load_and_solve_exact_kirchhoff():
    expected_nodes = {"case14": 14, "case30": 30, "case57": 57, "case118": 118, "case300": 300}
    for name in IEEE_BENCHMARK_CASES:
        batch, meta = load_ieee_grid(name, num_scenarios=16)
        assert meta["num_nodes"] == expected_nodes[name]
        assert int(batch.node_mask.shape[1]) == expected_nodes[name]
        assert int(batch.lengths.shape[1]) == meta["num_edges"]
        assert batch.demands.shape == (1, meta["num_nodes"], 16)
        # Strict power balance (sum_i p_{i,k} == 0 for every scenario)
        assert meta["max_col_sum_err"] < 1e-10
        assert float(batch.demands.sum(dim=1).abs().max()) < 1e-5

        # Uniform D=1 corresponds to exact MATPOWER DC susceptance proportions b_e = 1 / x_eq_e
        D_unif = uniform_conductance(batch.lengths, batch.budget, gamma=0.5, edge_mask=batch.edge_mask)
        sol = solve_kirchhoff(
            D=D_unif, lengths=batch.lengths, edge_index=batch.edge_index,
            demands=batch.demands, node_mask=batch.node_mask, edge_mask=batch.edge_mask,
            eps_reg=1e-6, compute_resistance=True,
        )
        assert torch.isfinite(sol["total_dissipation"]).all()
        assert float(sol["total_dissipation"].item()) > 0.0

        fault = compute_n_minus_1_dissipation(
            D=D_unif, lengths=batch.lengths, sol=sol, budget=batch.budget, gamma=0.5,
            d_fail_ratio=1e-3, edge_mask=batch.edge_mask, weighting="uniform",
            mode="absolute_floor", edge_index=batch.edge_index, demands=batch.demands,
            node_mask=batch.node_mask, eps_reg=1e-6,
        )
        assert fault["fallback_count"] == 0
        assert torch.isfinite(fault["mean_n1"]).all()
        assert float(fault["mean_n1"].item()) >= float(sol["total_dissipation"].item())
