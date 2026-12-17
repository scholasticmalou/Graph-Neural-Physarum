"""Negative and structural regression tests for Phase 3 audit findings."""

from unittest.mock import patch

import torch

from scripts.run_phase2_5c_multi_wdn import evaluate_design
from scripts.run_phase3a_mechanism import symbolic_comparison_configs
from scripts.run_phase3b_tokyo import evaluate_tokyo_design
from src import tokyo_rail_bench as tokyo
from src.generalized_physarum import compute_transfer_impedance_quantities
from src.hanoi_hydraulics import HydraulicConvergenceError, load_hanoi_network, solve_hazen_williams
from src.physics import InfeasibleFlowError, compute_n_minus_1_dissipation, solve_kirchhoff


def test_grounded_solver_rejects_unbalanced_injection():
    D = torch.ones((1, 1), dtype=torch.float64)
    edges = torch.tensor([[[0], [1]]])
    demands = D.new_tensor([[[1.0], [0.0]]])
    try:
        solve_kirchhoff(D, D, edges, demands)
    except InfeasibleFlowError:
        pass
    else:
        raise AssertionError("Unbalanced injection was accepted")


def test_full_outage_distinguishes_balanced_islands_and_unserved_demand():
    D = torch.ones((2, 2), dtype=torch.float64)
    edges = torch.tensor([[[0, 1], [1, 2]]]).expand(2, -1, -1)
    demands = D.new_tensor([[[1.0], [-1.0], [0.0]], [[1.0], [0.0], [-1.0]]])
    sol = solve_kirchhoff(D, D, edges, demands, compute_resistance=True)
    fault = compute_n_minus_1_dissipation(
        D, D, sol, 2.0, 1.0, 0.0, mode="relative_drop", edge_index=edges, demands=demands,
    )
    assert fault["infeasible_cases"].tolist() == [[True, False], [True, True]]
    assert torch.isposinf(fault["mean_n1"]).all()
    torch.testing.assert_close(fault["per_edge_n1"][0, 1], D.new_tensor(1.0))
    try:
        compute_transfer_impedance_quantities(D, D, edges, demands, 2.0, 1.0, d_fail_ratio=0.0)
    except InfeasibleFlowError:
        pass
    else:
        raise AssertionError("A finite fault gradient was fabricated for an infeasible objective")


def test_near_singular_fault_gradient_and_hessian_match_direct_solve():
    D = torch.tensor([[1.0]], dtype=torch.float64, requires_grad=True)
    lengths = torch.ones_like(D)
    edges = torch.tensor([[[0], [1]]])
    demands = D.new_tensor([[[1.0], [-1.0]]])
    ratio = 1e-10
    lam = 0.5

    exact = compute_transfer_impedance_quantities(
        D, lengths, edges, demands, 1.0, 1.0, d_fail_ratio=ratio, lambda_fail=lam, mode="relative_drop",
    )
    objective = (1 - lam) / D + lam / (D * ratio)
    gradient, = torch.autograd.grad(objective.sum(), D, create_graph=True)
    diagonal, = torch.autograd.grad(gradient.sum(), D)
    assert exact["direct_failure_solves"].item() == 1
    torch.testing.assert_close(exact["total_obj"], objective.flatten())
    torch.testing.assert_close(exact["grad_D"], gradient)
    torch.testing.assert_close(exact["hess_diag_D"], diagonal)


def test_connected_complete_removals_match_direct_gradient_and_hessian():
    D = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float64, requires_grad=True)
    lengths = torch.ones_like(D)
    edges = torch.tensor([[[0, 1, 2], [1, 2, 0]]])
    demands = D.new_tensor([[[1.0], [0.0], [-1.0]]])
    exact = compute_transfer_impedance_quantities(
        D, lengths, edges, demands, 6.0, 1.0, d_fail_ratio=0.0, lambda_fail=1.0, mode="relative_drop",
    )
    direct = []
    for mask in ~torch.eye(3, dtype=torch.bool):
        direct.append(solve_kirchhoff(D * mask, lengths, edges, demands)["total_dissipation64"])
    objective = torch.stack(direct).mean()
    gradient, = torch.autograd.grad(objective, D, create_graph=True)
    diagonal = torch.stack([torch.autograd.grad(g, D, retain_graph=True)[0][0, i] for i, g in enumerate(gradient[0])])
    assert exact["direct_failure_solves"].item() == 3
    torch.testing.assert_close(exact["total_obj"].squeeze(), objective)
    torch.testing.assert_close(exact["grad_D"], gradient)
    torch.testing.assert_close(exact["hess_diag_D"][0], diagonal)


def test_absolute_floor_gradient_on_each_side_of_kink_matches_evaluator():
    graph = torch.tensor([[[0], [1]]])
    for diameter in (0.49, 0.51):
        d = torch.tensor([[diameter]], dtype=torch.float64, requires_grad=True)
        lengths = torch.ones_like(d)
        demands = d.new_tensor([[[1.0], [-1.0]]])
        nominal = solve_kirchhoff(d, lengths, graph, demands, compute_resistance=True)
        n1 = compute_n_minus_1_dissipation(
            d, lengths, nominal, 1.0, 1.0, 0.5,
            mode="absolute_floor", edge_index=graph, demands=demands,
        )
        ti = compute_transfer_impedance_quantities(
            d, lengths, graph, demands, 1.0, 1.0, d_fail_ratio=0.5, lambda_fail=1.0,
        )
        grad, = torch.autograd.grad(n1["mean_n1"].sum(), d, create_graph=True)
        hessian, = torch.autograd.grad(grad.sum(), d)
        torch.testing.assert_close(ti["total_obj"], n1["mean_n1"])
        torch.testing.assert_close(ti["grad_D"], grad)
        torch.testing.assert_close(ti["hess_diag_D"], hessian)


def test_hydraulic_early_exit_blocks_implicit_backward():
    batch, _ = load_hanoi_network(dtype=torch.float64)
    d = batch.d_ref.clone().requires_grad_(True)
    try:
        solve_hazen_williams(d, batch, max_iter=1)
    except HydraulicConvergenceError:
        pass
    else:
        raise AssertionError("A truncated hydraulic iterate was returned as equilibrium")
    solution = solve_hazen_williams(d, batch)
    grad, = torch.autograd.grad(solution["diss_kw"].sum(), d)
    assert torch.isfinite(grad).all()


def test_wdn_report_distinguishes_unsampled_n1_and_pressure_deficit():
    batch, _ = load_hanoi_network(dtype=torch.float64)
    nominal = evaluate_design(batch.d_ref, batch, lam=0.0)
    assert nominal["nom_pressure_feasible"]
    assert nominal["nom_pressure_feasible_scenarios"] == batch.num_scenarios
    assert nominal["n1_service_rate"] is None
    assert nominal["n1_max_deficit_m"] is None
    faults = evaluate_design(batch.d_ref, batch, lam=0.5)
    assert 0 < faults["n1_service_rate"] < 1
    assert faults["n1_max_deficit_m"] > 0


def test_symbolic_brake_controls_vary_only_brake_within_horizon():
    configs = symbolic_comparison_configs()
    assert len(configs) == 6
    for steps in (15, 30):
        off, sym, asym = [configs[f"Symbolic_{mode}_{steps}"] for mode in ("NoBrake", "SymBrake", "AsymBrake")]
        for field in ("eta_fp", "eta_mom", "beta_mom", "num_steps"):
            assert off[field] == sym[field] == asym[field]
        assert off["c_curv"] == 0 and sym["c_curv"] == asym["c_curv"] > 0
        assert not sym["asymmetric_brake"] and asym["asymmetric_brake"]


def test_tokyo_candidates_are_label_invariant_and_recall_counts_missing_edges():
    batch, meta = tokyo.load_tokyo_rail_network(dtype=torch.float64)
    with patch.object(tokyo, "REAL_JR_EDGES", []):
        no_labels, empty_meta = tokyo.load_tokyo_rail_network(dtype=torch.float64)
    for attr in ("edge_index", "lengths", "budget", "demands"):
        assert torch.equal(getattr(batch, attr), getattr(no_labels, attr))
    assert not any(empty_meta["jr_mask"])
    assert meta["num_edges"] == 96
    assert (meta["num_jr_edges_in_candidates"], meta["num_jr_edges"]) == (42, 46)
    jr = tokyo.make_real_jr_conductance(batch, meta["jr_mask"])
    metrics = evaluate_tokyo_design(jr, batch, meta, 0.5, 0.5)
    assert metrics["jr_top46_hits"] == 42
    assert abs(metrics["jr_top46_full_recall_pct"] - 100 * 42 / 46) < 1e-12
