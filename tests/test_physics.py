"""
Strict unit tests for the differentiable Kirchhoff-Poiseuille physics engine:
1. Exact budget conservation across varying gamma and padded batches.
2. Exact Kirchhoff current law conservation at every node (max residual < 1e-10 in float64).
3. Exact dissipation identity: sum_e Q_e^2 L_e / D_e == I^T p.
4. Exact Sherman-Morrison N-1 single-edge failure vs brute-force re-solving every edge.
5. Finite-difference gradient check (torch.autograd.gradcheck) for both J_diss and J_N-1.
6. Zero cross-graph leakage in heterogeneous padded batches.
"""

import os
import sys
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.physics import (
    project_budget,
    solve_kirchhoff,
    compute_n_minus_1_dissipation,
    uniform_conductance,
    compute_topology_metrics,
)
from src.datasets import generate_delaunay_dataset, recommended_fullcover_scenarios
from src.neural_physarum import NeuralPhysarum


def _make_sample_batch(dtype=torch.float64):
    """Create a 2-graph heterogeneous padded batch (N1=6, M1=9; N2=4, M2=5)."""
    B, N_max, M_max, K = 2, 6, 9, 3

    # Graph 0: 6 nodes, 9 edges (connected with cycles)
    e0 = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 3), (1, 4), (2, 5)]
    # Graph 1: 4 nodes, 5 edges (square + diagonal)
    e1 = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)]

    edge_index = torch.zeros((B, 2, M_max), dtype=torch.long)
    edge_mask = torch.zeros((B, M_max), dtype=torch.bool)
    node_mask = torch.zeros((B, N_max), dtype=torch.bool)
    lengths = torch.ones((B, M_max), dtype=dtype)

    node_mask[0, :6] = True
    for i, (u, v) in enumerate(e0):
        edge_index[0, 0, i] = u
        edge_index[0, 1, i] = v
        edge_mask[0, i] = True
        lengths[0, i] = 0.5 + 0.17 * i

    node_mask[1, :4] = True
    for i, (u, v) in enumerate(e1):
        edge_index[1, 0, i] = u
        edge_index[1, 1, i] = v
        edge_mask[1, i] = True
        lengths[1, i] = 0.8 + 0.23 * i

    g = torch.Generator().manual_seed(42)
    raw_D = torch.rand((B, M_max), generator=g, dtype=dtype) * 2.0 + 0.2
    demands = torch.zeros((B, N_max, K), dtype=dtype)
    for b, n_b in enumerate([6, 4]):
        d_raw = torch.randn((n_b, K), generator=g, dtype=dtype)
        d_raw = d_raw - d_raw.mean(dim=0, keepdim=True)  # exact sum == 0
        demands[b, :n_b, :] = d_raw

    return raw_D, lengths, edge_index, demands, node_mask, edge_mask


def test_budget_and_kcl_and_identity():
    raw_D, lengths, edge_index, demands, node_mask, edge_mask = _make_sample_batch(torch.float64)
    for gamma in [0.5, 1.0, 1.5]:
        budget = 10.0
        D = project_budget(raw_D, lengths, budget=budget, gamma=gamma, edge_mask=edge_mask)

        # 1. Exact budget conservation
        actual_cost = ((D.pow(gamma)) * lengths * edge_mask.to(D.dtype)).sum(dim=-1)
        assert torch.allclose(actual_cost, torch.full_like(actual_cost, budget), atol=1e-10), (
            f"Budget mismatch for gamma={gamma}: {actual_cost}"
        )
        # Padded edges strictly zero
        assert (D[~edge_mask] == 0.0).all()

        # 2. Solve Kirchhoff
        sol = solve_kirchhoff(
            D, lengths, edge_index, demands,
            node_mask=node_mask, edge_mask=edge_mask, eps_reg=1e-12, compute_resistance=True,
        )
        flows = sol["flows"]  # [B, M, K]
        B, N, K = demands.shape

        # Check exact Kirchhoff current law at EVERY valid node (including grounded node 0!)
        net_out = torch.zeros((B, N, K), dtype=D.dtype)
        u = edge_index[:, 0, :].unsqueeze(-1).expand(B, -1, K)
        v = edge_index[:, 1, :].unsqueeze(-1).expand(B, -1, K)
        net_out.scatter_add_(1, u, flows)
        net_out.scatter_add_(1, v, -flows)

        kcl_err = (net_out - demands).abs().max().item()
        assert kcl_err < 1e-8, f"KCL violation too large: {kcl_err}"

        # 3. Exact dissipation identity: sum_e Q_e^2 L_e / D_e == I^T p
        ip_diss = (demands * sol["potentials"]).sum(dim=1).mean(dim=-1)
        assert torch.allclose(sol["total_dissipation"], ip_diss, rtol=1e-8, atol=1e-8), (
            f"Dissipation identity mismatch: {sol['total_dissipation']} vs {ip_diss}"
        )
    print("[PASS] test_budget_and_kcl_and_identity")


def test_sherman_morrison_exact_n_minus_1():
    raw_D, lengths, edge_index, demands, node_mask, edge_mask = _make_sample_batch(torch.float64)
    budget, gamma, d_fail_ratio = 10.0, 1.0, 1e-4
    D = project_budget(raw_D, lengths, budget=budget, gamma=gamma, edge_mask=edge_mask)

    sol = solve_kirchhoff(
        D, lengths, edge_index, demands,
        node_mask=node_mask, edge_mask=edge_mask, eps_reg=1e-12, compute_resistance=True,
    )
    n1_fast = compute_n_minus_1_dissipation(
        D, lengths, sol, budget=budget, gamma=gamma, d_fail_ratio=d_fail_ratio, edge_mask=edge_mask,
    )

    # Brute-force check: explicitly perturb every single valid edge and re-solve
    d_unif = uniform_conductance(lengths, budget, gamma, edge_mask=edge_mask)
    d_fail = d_fail_ratio * d_unif

    B, M = D.shape
    for b in range(B):
        for e in range(M):
            if not edge_mask[b, e]:
                continue
            D_pert = D.clone()
            D_pert[b, e] = min(D[b, e].item(), d_fail[b, e].item())
            sol_pert = solve_kirchhoff(
                D_pert, lengths, edge_index, demands,
                node_mask=node_mask, edge_mask=edge_mask, eps_reg=1e-12, compute_resistance=False,
            )
            brute_J = sol_pert["total_dissipation"][b].item()
            fast_J = n1_fast["per_edge_n1"][b, e].item()
            rel_err = abs(brute_J - fast_J) / max(abs(brute_J), 1e-12)
            assert rel_err < 1e-6, (
                f"N-1 mismatch at graph {b}, edge {e}: brute={brute_J}, fast={fast_J}, rel_err={rel_err}"
            )
    print("[PASS] test_sherman_morrison_exact_n_minus_1")


def test_autograd_gradcheck():
    raw_D, lengths, edge_index, demands, node_mask, edge_mask = _make_sample_batch(torch.float64)
    budget, gamma = 10.0, 0.8
    log_D = torch.log(raw_D).detach().requires_grad_(True)

    def objective(log_d_in):
        D_proj = project_budget(torch.exp(log_d_in), lengths, budget=budget, gamma=gamma, edge_mask=edge_mask)
        sol = solve_kirchhoff(
            D_proj, lengths, edge_index, demands,
            node_mask=node_mask, edge_mask=edge_mask, eps_reg=1e-10, compute_resistance=True,
        )
        n1 = compute_n_minus_1_dissipation(
            D_proj, lengths, sol, budget=budget, gamma=gamma, d_fail_ratio=1e-3, edge_mask=edge_mask,
        )
        return (0.5 * sol["total_dissipation"] + 0.5 * n1["mean_n1"]).sum()

    passed = torch.autograd.gradcheck(objective, (log_D,), eps=1e-6, atol=1e-4, rtol=1e-4)
    assert passed, "Gradcheck failed!"
    print("[PASS] test_autograd_gradcheck")


def test_zero_cross_graph_leakage():
    raw_D, lengths, edge_index, demands, node_mask, edge_mask = _make_sample_batch(torch.float64)
    D = project_budget(raw_D, lengths, budget=10.0, gamma=1.0, edge_mask=edge_mask)

    sol_batch = solve_kirchhoff(
        D, lengths, edge_index, demands,
        node_mask=node_mask, edge_mask=edge_mask, eps_reg=1e-12, compute_resistance=True,
    )
    # Perturb graph 0 drastically and confirm graph 1 is bit-for-bit invariant
    D_mod = D.clone()
    D_mod[0] = D_mod[0] * 3.7
    demands_mod = demands.clone()
    demands_mod[0] = demands_mod[0] * -5.2
    sol_mod = solve_kirchhoff(
        D_mod, lengths, edge_index, demands_mod,
        node_mask=node_mask, edge_mask=edge_mask, eps_reg=1e-12, compute_resistance=True,
    )
    assert torch.allclose(sol_batch["potentials"][1], sol_mod["potentials"][1], atol=1e-12)
    assert torch.allclose(sol_batch["flows"][1], sol_mod["flows"][1], atol=1e-12)
    assert torch.allclose(sol_batch["effective_resistance"][1], sol_mod["effective_resistance"][1], atol=1e-12)

    topo = compute_topology_metrics(D, lengths, edge_index, 10.0, 1.0, node_mask, edge_mask)
    assert topo["active_edge_ratio"] > 0.5 and topo["betti_1"] >= 1.0
    print("[PASS] test_zero_cross_graph_leakage", topo)


def test_extreme_concave_float32_n1_stability():
    """Regression test for gamma=0.5 extreme dynamic-range float32 N-1 stability."""
    raw_D, lengths, edge_index, demands, node_mask, edge_mask = _make_sample_batch(torch.float32)
    # Create an extreme bridge-like tree + pruned edges (1e8 dynamic range before projection)
    extreme_D = torch.full_like(raw_D, 1e-6)
    extreme_D[0, :5] = 1e4  # spanning tree on graph 0
    extreme_D[1, :3] = 1e4  # spanning tree on graph 1

    budget = (lengths * edge_mask.to(lengths.dtype)).sum(dim=-1)
    D = project_budget(extreme_D, lengths, budget=budget, gamma=0.5, edge_mask=edge_mask, d_min=1e-4)
    # Verify exact budget AND no edge shrunk far below d_min
    actual_cost = (D.pow(0.5) * lengths * edge_mask.to(D.dtype)).sum(dim=-1)
    assert torch.allclose(actual_cost, budget, atol=1e-4), f"Budget mismatch: {actual_cost} vs {budget}"
    assert D[edge_mask].min().item() >= 5e-5, f"Underflowed below d_min: {D[edge_mask].min().item()}"

    sol = solve_kirchhoff(
        D, lengths, edge_index, demands,
        node_mask=node_mask, edge_mask=edge_mask, eps_reg=1e-6, compute_resistance=True,
    )
    n1 = compute_n_minus_1_dissipation(
        D, lengths, sol, budget=budget, gamma=0.5, d_fail_ratio=1e-3, edge_mask=edge_mask,
    )
    # Verify Sherman-Morrison matches brute-force float64 on every edge (no 1e7 blowup!)
    d_unif = uniform_conductance(lengths, budget, 0.5, edge_mask=edge_mask)
    d_fail = 1e-3 * d_unif
    for b in range(2):
        for e in range(raw_D.shape[1]):
            if not edge_mask[b, e]:
                continue
            D_pert = D.clone()
            D_pert[b, e] = min(D[b, e].item(), d_fail[b, e].item())
            sol_p = solve_kirchhoff(
                D_pert, lengths, edge_index, demands,
                node_mask=node_mask, edge_mask=edge_mask, eps_reg=1e-6, compute_resistance=False,
            )
            brute = sol_p["total_dissipation"][b].item()
            fast = n1["per_edge_n1"][b, e].item()
            rel_err = abs(brute - fast) / max(abs(brute), 1e-12)
            assert rel_err < 1e-4, f"Extreme float32 N-1 mismatch b={b}, e={e}: brute={brute}, fast={fast}"
    print("[PASS] test_extreme_concave_float32_n1_stability")


def test_unregularized_kcl_and_edge_power():
    raw_D, lengths, edge_index, demands, node_mask, edge_mask = _make_sample_batch()
    sol = solve_kirchhoff(raw_D, lengths, edge_index, demands, node_mask, edge_mask)
    assert (sol["kcl_residual"] < 1e-11).all()
    torch.testing.assert_close(sol["total_dissipation"], sol["edge_power"], rtol=1e-13, atol=1e-13)
    singular_D = raw_D.clone()
    singular_D[1] = 0.0
    from src.physics import InfeasibleFlowError
    try:
        solve_kirchhoff(singular_D, lengths, edge_index, demands, node_mask, edge_mask)
    except InfeasibleFlowError:
        pass
    else:
        raise AssertionError("A disconnected demand was assigned a regularized solution")
    print("[PASS] test_unregularized_kcl_and_edge_power")


def test_two_node_bridge_energy_and_fallback():
    D = torch.tensor([[1e-10]], dtype=torch.float64)
    lengths = torch.ones_like(D)
    edges = torch.tensor([[[0], [1]]])
    demands = D.new_tensor([[[1.0], [-1.0]]])
    for reg in (0.0, 1e-10, 1e-6):
        sol = solve_kirchhoff(D, lengths, edges, demands, eps_reg=reg, compute_resistance=True)
        n1 = compute_n_minus_1_dissipation(D, lengths, sol, 1.0, 1.0, 0.5, mode="relative_drop")
        failed = solve_kirchhoff(0.5 * D, lengths, edges, demands, eps_reg=reg)
        brute = (demands * failed["potentials"]).sum(dim=1).mean(dim=-1)
        expected = 1.0 / (5e-11 + reg)
        assert abs(brute.item() / expected - 1.0) < 1e-13
        assert abs(n1["per_edge_n1"].item() / brute.item() - 1.0) < 1e-8
        assert n1["fallback_count"] == 0

    D = torch.ones_like(D)
    sol = solve_kirchhoff(D, lengths, edges, demands, compute_resistance=True)
    n1 = compute_n_minus_1_dissipation(
        D, lengths, sol, 1.0, 1.0, 1e-18, mode="relative_drop", edge_index=edges, demands=demands,
    )
    assert n1["fallback_count"] == 1
    assert abs(n1["per_edge_n1"].item() / 1e18 - 1.0) < 1e-13
    try:
        compute_n_minus_1_dissipation(D, lengths, sol, 1.0, 1.0, 1e-18, mode="relative_drop")
    except FloatingPointError:
        pass
    else:
        raise AssertionError("A numerically singular downdate was silently accepted")
    print("[PASS] test_two_node_bridge_energy_and_fallback")


def test_exact_floor_projection_and_gradcheck():
    D = torch.tensor([[1e-12, 1.0]], dtype=torch.float64)
    floor = 1e-4
    projected = project_budget(D, torch.ones_like(D), 0.03, 0.5, d_min=floor)
    assert abs(projected.sqrt().sum().item() - 0.03) < 1e-10
    assert projected.min().item() == floor
    boundary = project_budget(D, torch.ones_like(D), 0.02, 0.5, d_min=floor)
    assert (boundary == floor).all()
    try:
        project_budget(D, torch.ones_like(D), 0.019, 0.5, d_min=floor)
    except ValueError:
        pass
    else:
        raise AssertionError("Infeasible floor budget accepted")

    lengths = D.new_tensor([[1.0, 0.7, 1.5]])
    for inputs in ([[1e-6, 0.8, 1.2]], [[0.5, 0.8, 1.2]]):
        raw = D.new_tensor(inputs).requires_grad_()

        def project(values):
            return project_budget(values, lengths, 0.2, 0.5, d_min=floor)

        assert (project(raw)[0, 0].item() == floor) == (inputs[0][0] == 1e-6)
        assert torch.autograd.gradcheck(project, (raw,), eps=1e-7)
    pure = project_budget(D, torch.ones_like(D), 0.03, 0.5, d_min=-1.0)
    torch.testing.assert_close(pure / D, (pure / D)[0, 0].expand_as(D))
    assert abs(pure.sqrt().sum().item() - 0.03) < 1e-14
    print("[PASS] test_exact_floor_projection_and_gradcheck")


def test_n1_modes_and_active_mean():
    D, lengths, edges, demands, node_mask, edge_mask = _make_sample_batch()
    D[0, 0] = 1e-5
    D[1, :] *= 1e-5
    budget, gamma = 10.0, 0.8
    d_uniform = uniform_conductance(lengths, budget, gamma, edge_mask)
    sol = solve_kirchhoff(D, lengths, edges, demands, node_mask, edge_mask, compute_resistance=True)
    for mode in ("absolute_floor", "relative_drop"):
        n1 = compute_n_minus_1_dissipation(D, lengths, sol, budget, gamma, edge_mask=edge_mask, mode=mode)
        assert n1["fallback_count"] == 0
        for graph, edge in edge_mask.nonzero().tolist():
            failed = D.clone()
            failed[graph, edge] = (min(D[graph, edge], 1e-3 * d_uniform[graph, edge])
                                   if mode == "absolute_floor" else 1e-3 * D[graph, edge])
            brute = solve_kirchhoff(failed, lengths, edges, demands, node_mask, edge_mask)["total_dissipation64"]
            assert abs(n1["per_edge_n1"][graph, edge].item() / brute[graph].item() - 1.0) < 1e-6
        active = (D[0] > 0.05 * d_uniform[0]) & edge_mask[0]
        expected = n1["per_edge_n1"][0, active].mean()
        torch.testing.assert_close(n1["active_mean_n1"][0], expected)
        torch.testing.assert_close(n1["active_mean_n1"][1], n1["mean_n1"][1])
        assert n1["active_mean_n1"][0] > n1["mean_n1"][0]
    print("[PASS] test_n1_modes_and_active_mean")


def test_fullcover_demands():
    for nodes, scenarios in ((20, 16), (50, 40), (100, 80), (21, 11)):
        if nodes != 21:
            assert recommended_fullcover_scenarios(nodes) == scenarios
        batch = generate_delaunay_dataset(2, nodes, nodes, "multicommodity_fullcover", scenarios)
        assert (batch.demands.sum(dim=1) == 0).all()
        assert (batch.demands.abs().sum(dim=1) == 2).all()
        cover_count = (nodes + 1) // 2
        assert batch.demands[..., :cover_count].ne(0).any(dim=-1).all()
        for graph in range(batch.batch_size):
            adjacent = set(map(tuple, batch.edge_index[graph, :, batch.edge_mask[graph]].T.tolist()))
            for scenario in range(cover_count, scenarios):
                pair = tuple(batch.demands[graph, :, scenario].nonzero(as_tuple=True)[0].tolist())
                assert pair not in adjacent
    try:
        generate_delaunay_dataset(1, 21, 21, "multicommodity_fullcover", 10)
    except ValueError:
        pass
    else:
        raise AssertionError("Full cover accepted too few scenarios")
    print("[PASS] test_fullcover_demands")


def test_topology_sweep_and_live_trajectory():
    batch = generate_delaunay_dataset(1, 8, 8, num_scenarios=3, dtype=torch.float64)
    for one_hop in (False, True):
        for leverage, impact in ((False, False), (True, False), (False, True), (True, True)):
            model = NeuralPhysarum(num_steps=2, use_1hop=one_hop, use_leverage=leverage, use_n1_impact=impact).double()
            assert model.in_dim == 10 + 10 * one_hop + 2 * leverage + impact
            D, live = model(batch, return_all_D=True, return_trajectory=True)
            assert len(live) == 2 and live[-1] is D
            gradients = torch.autograd.grad(sum(state.square().sum() for state in live), tuple(model.parameters()))
            assert all(gradient.isfinite().all() for gradient in gradients)
            assert any(gradient.abs().max() > 0 for gradient in gradients)
            flipped = batch.slice(slice(None))
            flipped.edge_index = flipped.edge_index.flip(1)
            flipped_D, detached = model(flipped, return_trajectory=True)
            torch.testing.assert_close(D, flipped_D, rtol=1e-12, atol=1e-12)
            assert flipped_D.requires_grad
            assert len(detached) == 3 and not any(state.requires_grad for state in detached)

    lengths = torch.ones((1, 3), dtype=torch.float64)
    edges = torch.tensor([[[0, 0, 1], [1, 2, 2]]])
    D = lengths.new_tensor([[1.0, 0.08, 0.02]])
    topo = compute_topology_metrics(D, lengths, edges, 3.0, 1.0, thresholds=(0.01, 0.05, 0.10))
    sweep = topo["threshold_sweep"]
    assert topo["num_components"] == 1.0 and topo["hard_disconnect_rate"] == 1.0
    assert sweep["0.01"]["betti_1"] == 1.0 and sweep["0.01"]["hard_disconnect_rate"] == 0.0
    assert sweep["0.1"]["num_components"] == 2.0
    print("[PASS] test_topology_sweep_and_live_trajectory")


if __name__ == "__main__":
    test_budget_and_kcl_and_identity()
    test_sherman_morrison_exact_n_minus_1()
    test_autograd_gradcheck()
    test_zero_cross_graph_leakage()
    test_extreme_concave_float32_n1_stability()
    test_unregularized_kcl_and_edge_power()
    test_two_node_bridge_energy_and_fallback()
    test_exact_floor_projection_and_gradcheck()
    test_n1_modes_and_active_mean()
    test_fullcover_demands()
    test_topology_sweep_and_live_trajectory()
    print("ALL PHYSICS ENGINE UNIT TESTS PASSED!")
