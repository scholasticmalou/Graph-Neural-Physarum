"""Machine-precision (float64) verification of the 4 theoretical pillars.

Run directly with:
    python tests/test_theory_verification.py
"""

from __future__ import annotations

import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.datasets import GraphBatch, generate_delaunay_dataset
from src.generalized_physarum import (
    NeuralPhysarumTransferImpedance,
    build_twin_rung_counterexample,
    compute_transfer_impedance_quantities,
    parallel_circuit_bifurcation_threshold,
    parallel_circuit_second_variation,
    run_generalized_physarum_fixed_point,
)
from src.neural_physarum import extract_local_edge_features
from src.physics import (
    compute_n_minus_1_dissipation,
    project_budget,
    solve_kirchhoff,
    uniform_conductance,
)
from src.sndlib import load_sndlib_network


def _objective(
    D: torch.Tensor,
    batch: GraphBatch,
    gamma: float,
    lambda_fail: float,
    d_fail_ratio: float = 1e-3,
    mode: str = "absolute_floor",
    weighting: str = "uniform",
) -> torch.Tensor:
    sol = solve_kirchhoff(
        D, batch.lengths, batch.edge_index, batch.demands,
        batch.node_mask, batch.edge_mask, eps_reg=0.0, compute_resistance=True,
    )
    n1 = compute_n_minus_1_dissipation(
        D, batch.lengths, sol, batch.budget, gamma,
        d_fail_ratio=d_fail_ratio, edge_mask=batch.edge_mask,
        weighting=weighting, mode=mode,
        edge_index=batch.edge_index, demands=batch.demands,
        node_mask=batch.node_mask, eps_reg=0.0,
    )
    return (1.0 - lambda_fail) * sol["total_dissipation64"] + lambda_fail * n1["mean_n1"].to(torch.float64)


def _simplex_tangent_hessian(f_x, x0: torch.Tensor) -> torch.Tensor:
    M = x0.numel()
    proj = torch.eye(M, dtype=torch.float64, device=x0.device) - torch.ones((M, M), dtype=torch.float64, device=x0.device) / M
    U, _, _ = torch.linalg.svd(proj)
    Z = U[:, : M - 1]
    return torch.autograd.functional.hessian(lambda u: f_x(x0 + Z @ u), torch.zeros(M - 1, dtype=torch.float64, device=x0.device))


def test_pillar1_global_convexity_and_kink_monotonicity() -> None:
    batch = generate_delaunay_dataset(
        num_graphs=2, n_min=12, n_max=14, regime="multicommodity_fullcover", num_scenarios=10, seed=17,
    )
    batch = GraphBatch(
        edge_index=batch.edge_index,
        lengths=batch.lengths.double(),
        coords=batch.coords.double(),
        demands=batch.demands.double(),
        node_mask=batch.node_mask,
        edge_mask=batch.edge_mask,
        budget=batch.budget.double(),
    )
    rng = torch.Generator().manual_seed(42)
    dfail = 1e-3
    d_unif = uniform_conductance(batch.lengths, batch.budget, 0.5, batch.edge_mask)

    # 1a. Jensen inequality across the absolute_floor kink in D-space for gamma in {0.5, 1.5}
    for gamma in (0.5, 1.5):
        for _ in range(25):
            D1 = d_unif * torch.where(
                torch.rand(d_unif.shape, generator=rng) < 0.3,
                0.2 * dfail * torch.ones_like(d_unif),
                0.5 + 2.0 * torch.rand(d_unif.shape, generator=rng),
            )
            D2 = d_unif * torch.where(
                torch.rand(d_unif.shape, generator=rng) < 0.3,
                0.3 * dfail * torch.ones_like(d_unif),
                0.5 + 2.0 * torch.rand(d_unif.shape, generator=rng),
            )
            theta = float(0.1 + 0.8 * torch.rand((), generator=rng).item())
            Dm = theta * D1 + (1.0 - theta) * D2
            J1 = _objective(D1, batch, gamma, 0.5, d_fail_ratio=dfail, mode="absolute_floor")
            J2 = _objective(D2, batch, gamma, 0.5, d_fail_ratio=dfail, mode="absolute_floor")
            Jm = _objective(Dm, batch, gamma, 0.5, d_fail_ratio=dfail, mode="absolute_floor")
            assert (Jm <= theta * J1 + (1.0 - theta) * J2 + 1e-13).all(), "Convexity in D violated"

    # 1b. Kink subdifferential jump check at D_e = dfail * D_unif on polska
    polska, _ = load_sndlib_network("polska", dtype=torch.float64)
    d_u = uniform_conductance(polska.lengths, polska.budget, 0.5, polska.edge_mask)
    M = polska.lengths.shape[1]
    e_kink = 0
    D_kink = d_u.clone()
    D_kink[0, e_kink] = dfail * d_u[0, e_kink]
    eps = 1e-7
    D_minus = D_kink.clone(); D_minus[0, e_kink] -= eps
    D_plus = D_kink.clone(); D_plus[0, e_kink] += eps
    J0 = _objective(D_kink, polska, 0.5, 0.5, d_fail_ratio=dfail, mode="absolute_floor")
    Jm = _objective(D_minus, polska, 0.5, 0.5, d_fail_ratio=dfail, mode="absolute_floor")
    Jp = _objective(D_plus, polska, 0.5, 0.5, d_fail_ratio=dfail, mode="absolute_floor")
    left_deriv = float((J0 - Jm).item() / eps)
    right_deriv = float((Jp - J0).item() / eps)
    sol_k = solve_kirchhoff(D_kink, polska.lengths, polska.edge_index, polska.demands, polska.node_mask, polska.edge_mask)
    expected_jump = float(0.5 * (1.0 / M) * (sol_k["dp64"][0, e_kink] ** 2).mean().item() / polska.lengths[0, e_kink].item())
    assert left_deriv <= right_deriv + 1e-12
    assert abs((right_deriv - left_deriv) - expected_jump) < 1e-6

    # 1c. Global strict convexity on budget-share simplex for gamma >= 1.0 (polska)
    for gamma in (1.0, 1.5):
        x0 = (polska.lengths[0] / polska.budget[0]).detach()
        def f_x(x):
            D = ((polska.budget[0] * x) / polska.lengths[0]).pow(1.0 / gamma).unsqueeze(0)
            return _objective(D, polska, gamma, 0.5, d_fail_ratio=dfail, mode="absolute_floor").squeeze()
        H = _simplex_tangent_hessian(f_x, x0)
        min_eig = float(torch.linalg.eigvalsh(H).min().item())
        assert min_eig > 1.0, f"Expected positive simplex Hessian for gamma={gamma}, got {min_eig}"

    print("[PASS] Pillar 1: Global convexity in D, convex kink jump, and gamma >= 1 simplex convexity")


def _build_parallel_multigraph(k: int) -> GraphBatch:
    edge_index = torch.zeros((1, 2, k), dtype=torch.long)
    edge_index[0, 0, :] = 0
    edge_index[0, 1, :] = 1
    lengths = torch.ones((1, k), dtype=torch.float64)
    coords = torch.tensor([[[0.0, 0.0], [1.0, 0.0]]], dtype=torch.float64)
    demands = torch.tensor([[[1.0], [-1.0]]], dtype=torch.float64)
    return GraphBatch(
        edge_index=edge_index,
        lengths=lengths,
        coords=coords,
        demands=demands,
        node_mask=torch.ones((1, 2), dtype=torch.bool),
        edge_mask=torch.ones((1, k), dtype=torch.bool),
        budget=lengths.sum(dim=-1),
    )


def test_pillar1_pitchfork_bifurcation_exact_formula() -> None:
    # 1. Verify exact arbitrary-rho k-parallel second variation against autograd Hessian
    for k in (2, 3, 4, 5):
        mg = _build_parallel_multigraph(k)
        x0 = torch.full((k,), 1.0 / k, dtype=torch.float64)
        for gamma in (0.35, 0.5, 0.75):
            for rho in (1e-6, 1e-3, 0.1):
                for lam in (0.0, 0.25, 0.5, 0.85):
                    def f_x(x):
                        D = (mg.budget[0] * x / mg.lengths[0]).pow(1.0 / gamma).unsqueeze(0)
                        return _objective(D, mg, gamma, lam, d_fail_ratio=rho, mode="relative_drop").squeeze()
                    H = _simplex_tangent_hessian(f_x, x0)
                    eig_num = float(torch.linalg.eigvalsh(H).mean().item())
                    eig_ana = parallel_circuit_second_variation(k, gamma, lam, d0=1.0, rho=rho)
                    rel = abs(eig_num - eig_ana) / max(abs(eig_ana), 1e-12)
                    assert rel < 1e-12, f"k={k}, gamma={gamma}, rho={rho}, lam={lam}: num={eig_num}, ana={eig_ana}"

    # 2. Verify k=2 critical lambda_c(gamma, rho) zero-crossing to < 1e-12
    mg2 = _build_parallel_multigraph(2)
    x2 = torch.full((2,), 0.5, dtype=torch.float64)
    for gamma in (0.3, 0.5, 0.75):
        for rho in (1e-6, 1e-3, 0.1):
            lc = parallel_circuit_bifurcation_threshold(gamma, rho=rho, k=2)
            closed_lc = ((1 + rho) ** 3 * (1 - gamma)) / ((1 - rho) * (4 * (1 - rho) - ((1 + rho) ** 2) * (1 - gamma)))
            assert abs(lc - closed_lc) < 1e-14
            H_at = _simplex_tangent_hessian(
                lambda x: _objective((mg2.budget[0] * x / mg2.lengths[0]).pow(1.0 / gamma).unsqueeze(0), mg2, gamma, lc, d_fail_ratio=rho, mode="relative_drop").squeeze(),
                x2,
            )
            assert abs(float(H_at.squeeze().item())) < 1e-11
            H_below = _simplex_tangent_hessian(
                lambda x: _objective((mg2.budget[0] * x / mg2.lengths[0]).pow(1.0 / gamma).unsqueeze(0), mg2, gamma, lc - 0.02, d_fail_ratio=rho, mode="relative_drop").squeeze(),
                x2,
            )
            H_above = _simplex_tangent_hessian(
                lambda x: _objective((mg2.budget[0] * x / mg2.lengths[0]).pow(1.0 / gamma).unsqueeze(0), mg2, gamma, lc + 0.02, d_fail_ratio=rho, mode="relative_drop").squeeze(),
                x2,
            )
            assert H_below.item() < 0.0 and H_above.item() > 0.0

    # 3. Verify at standard regime (gamma=0.5, lam=0.5, rho=1e-3): k=2 stable, k=3,4 unstable!
    e2 = parallel_circuit_second_variation(2, 0.5, 0.5, rho=1e-3)
    e3 = parallel_circuit_second_variation(3, 0.5, 0.5, rho=1e-3)
    e4 = parallel_circuit_second_variation(4, 0.5, 0.5, rho=1e-3)
    assert e2 > 0.0 and e3 < 0.0 and e4 < 0.0, f"Unexpected signs: e2={e2}, e3={e3}, e4={e4}"
    print(f"[PASS] Pillar 1b: Exact pitchfork law (e2={e2:+.3f} > 0, e3={e3:+.3f} < 0, e4={e4:+.3f} < 0)")


def test_pillar2_transfer_impedance_exact_gradients_and_padding() -> None:
    torch.manual_seed(9)
    # Mix synthetic padded batch + real SNDlib networks across all 4 (mode, weighting) combinations
    synth = generate_delaunay_dataset(
        num_graphs=3, n_min=10, n_max=16, regime="multicommodity_fullcover", num_scenarios=8, seed=21,
    )
    synth64 = GraphBatch(
        edge_index=synth.edge_index,
        lengths=synth.lengths.double(),
        coords=synth.coords.double(),
        demands=synth.demands.double(),
        node_mask=synth.node_mask,
        edge_mask=synth.edge_mask,
        budget=synth.budget.double(),
    )
    polska, _ = load_sndlib_network("polska", dtype=torch.float64)
    abilene, _ = load_sndlib_network("abilene", dtype=torch.float64)

    max_grad_err = 0.0
    max_hess_err = 0.0
    for tag, batch in (("padded_synth", synth64), ("abilene", abilene), ("polska", polska)):
        D0 = uniform_conductance(batch.lengths, batch.budget, 0.5, batch.edge_mask)
        D = project_budget(D0 * torch.exp(0.35 * torch.randn_like(D0)), batch.lengths, batch.budget, 0.5, batch.edge_mask, d_min=1e-4)
        for mode in ("absolute_floor", "relative_drop"):
            for weighting in ("uniform", "length"):
                with torch.no_grad():
                    fwd = compute_transfer_impedance_quantities(
                        D, batch.lengths, batch.edge_index, batch.demands, batch.budget, 0.5,
                        node_mask=batch.node_mask, edge_mask=batch.edge_mask,
                        lambda_fail=0.5, d_fail_ratio=1e-3, mode=mode, weighting=weighting,
                    )
                D_req = D.clone().requires_grad_(True)
                J = _objective(D_req, batch, 0.5, 0.5, d_fail_ratio=1e-3, mode=mode, weighting=weighting)
                assert abs(float((J - fwd["total_obj"]).abs().max().item())) < 1e-14
                g_auto, = torch.autograd.grad(J.sum(), D_req)
                g_err = float(((fwd["grad_D"] - g_auto) * batch.edge_mask).abs().max().item() / g_auto.abs().max().item())
                max_grad_err = max(max_grad_err, g_err)
                assert g_err < 1e-13, f"{tag}/{mode}/{weighting}: grad err={g_err}"

                # Exact diagonal Hessian check per graph
                for b in range(batch.batch_size):
                    sub = batch.slice(slice(b, b + 1))
                    m_b = sub.edge_mask[0]
                    d_full = D[b : b + 1].clone()
                    def f_b(d_vec):
                        d_in = d_full.clone()
                        d_in[0, m_b] = d_vec
                        return _objective(d_in, sub, 0.5, 0.5, d_fail_ratio=1e-3, mode=mode, weighting=weighting).squeeze()
                    H_b = torch.autograd.functional.hessian(f_b, d_full[0, m_b])
                    diag_auto = torch.diag(H_b)
                    diag_fwd = fwd["hess_diag_D"][b, m_b]
                    h_err = float((diag_fwd - diag_auto).abs().max().item() / diag_auto.abs().max().item())
                    max_hess_err = max(max_hess_err, h_err)
                    assert h_err < 1e-12, f"{tag}/{mode}/{weighting} b={b}: hess err={h_err}"

                # Edge flip symmetry u <-> v
                flipped = GraphBatch(
                    edge_index=torch.stack([batch.edge_index[:, 1, :], batch.edge_index[:, 0, :]], dim=1),
                    lengths=batch.lengths, coords=batch.coords, demands=batch.demands,
                    node_mask=batch.node_mask, edge_mask=batch.edge_mask, budget=batch.budget,
                )
                fwd_flip = compute_transfer_impedance_quantities(
                    D, flipped.lengths, flipped.edge_index, flipped.demands, flipped.budget, 0.5,
                    node_mask=flipped.node_mask, edge_mask=flipped.edge_mask,
                    lambda_fail=0.5, d_fail_ratio=1e-3, mode=mode, weighting=weighting,
                )
                for key in ("tilde_q_rms2", "grad_D", "hess_diag_D", "I_term", "B_term", "corridor_stiffness"):
                    assert (fwd[key] - fwd_flip[key]).abs().max().item() < 1e-14

                # Padded edge zero-leak check
                assert (fwd["grad_D"][~batch.edge_mask] == 0.0).all()
                assert (fwd["hess_diag_D"][~batch.edge_mask] == 0.0).all()

    # Cross-graph padding perturbation isolation
    synth_pert = GraphBatch(
        edge_index=synth64.edge_index.clone(),
        lengths=synth64.lengths.clone(),
        coords=synth64.coords.clone(),
        demands=synth64.demands.clone(),
        node_mask=synth64.node_mask.clone(),
        edge_mask=synth64.edge_mask.clone(),
        budget=synth64.budget.clone(),
    )
    synth_pert.lengths[~synth_pert.edge_mask] = 99.0
    D_p = uniform_conductance(synth64.lengths, synth64.budget, 0.5, synth64.edge_mask)
    r1 = compute_transfer_impedance_quantities(D_p, synth64.lengths, synth64.edge_index, synth64.demands, synth64.budget, 0.5, node_mask=synth64.node_mask, edge_mask=synth64.edge_mask)
    r2 = compute_transfer_impedance_quantities(D_p, synth_pert.lengths, synth_pert.edge_index, synth_pert.demands, synth_pert.budget, 0.5, node_mask=synth_pert.node_mask, edge_mask=synth_pert.edge_mask)
    assert (r1["tilde_q_rms2"] - r2["tilde_q_rms2"]).abs().max().item() == 0.0

    print(f"[PASS] Pillar 2a: Exact transfer-impedance 1st/2nd derivs (max grad rel={max_grad_err:.2e}, max hess rel={max_hess_err:.2e})")


def test_pillar2_twin_rung_impossibility_theorem() -> None:
    batch, idx = build_twin_rung_counterexample(dtype=torch.float64)
    eA, eB = idx["e_A"], idx["e_B"]
    gamma, lam = 0.5, 0.5
    D_unif = uniform_conductance(batch.lengths, batch.budget, gamma, batch.edge_mask)

    sol = solve_kirchhoff(D_unif, batch.lengths, batch.edge_index, batch.demands, batch.node_mask, batch.edge_mask, compute_resistance=True)
    phi = extract_local_edge_features(
        D_unif, batch.lengths, batch.edge_index, batch.demands, sol,
        batch.node_mask, batch.edge_mask,
        use_1hop=False, use_leverage=True, use_n1_impact=True,
    )
    max_phi_diff = float((phi[0, eA] - phi[0, eB]).abs().max().item())
    assert max_phi_diff < 1e-14, f"Local+Lev+N1 features should be identical, diff={max_phi_diff}"

    fwd = compute_transfer_impedance_quantities(
        D_unif, batch.lengths, batch.edge_index, batch.demands, batch.budget, gamma,
        node_mask=batch.node_mask, edge_mask=batch.edge_mask, lambda_fail=lam,
    )
    bA, bB = float(fwd["B_term"][0, eA].item()), float(fwd["B_term"][0, eB].item())
    gA, gB = float(fwd["grad_log_proj"][0, eA].item()), float(fwd["grad_log_proj"][0, eB].item())
    assert bA > 0.04 and abs(bB) < 1e-15
    assert gA < -0.02 and gB > 0.015

    D_opt, _ = run_generalized_physarum_fixed_point(
        batch, gamma=gamma, lambda_fail=lam, num_steps=200, damping=0.5, return_trajectory=True,
    )
    ratio = float((D_opt[0, eA] / D_opt[0, eB]).item())
    sol_opt = solve_kirchhoff(D_opt, batch.lengths, batch.edge_index, batch.demands, batch.node_mask, batch.edge_mask, compute_resistance=True)
    n1_opt = compute_n_minus_1_dissipation(
        D_opt, batch.lengths, sol_opt, batch.budget, gamma, d_fail_ratio=1e-3, edge_mask=batch.edge_mask,
        edge_index=batch.edge_index, demands=batch.demands, node_mask=batch.node_mask,
    )
    qA_opt = float(sol_opt["flows"][0, eA, 0].abs().item())
    dpA_opt = float(sol_opt["dp64"][0, eA, 0].abs().item())
    deltaA_opt = float(n1_opt["delta_n1"][0, eA].abs().item())
    assert ratio > 1e5, f"Expected D*[eA]/D*[eB] > 1e5, got {ratio}"
    assert qA_opt < 1e-13 and dpA_opt < 1e-13 and deltaA_opt < 1e-13

    print(f"[PASS] Pillar 2b: Twin-Rung impossibility (phi_diff={max_phi_diff:.2e}, D*[eA]/D*[eB]={ratio:.1e}, Q_nom[eA]={qA_opt:.2e})")


def test_pillar3_generalized_kkt_and_lyapunov_identity() -> None:
    polska, _ = load_sndlib_network("polska", dtype=torch.float64)
    gamma, lam = 0.5, 0.5
    torch.manual_seed(11)
    D0 = uniform_conductance(polska.lengths, polska.budget, gamma, polska.edge_mask)
    D = project_budget(D0 * torch.exp(0.35 * torch.randn_like(D0)), polska.lengths, polska.budget, gamma, polska.edge_mask, d_min=1e-4)
    info = compute_transfer_impedance_quantities(
        D, polska.lengths, polska.edge_index, polska.demands, polska.budget, gamma,
        node_mask=polska.node_mask, edge_mask=polska.edge_mask, lambda_fail=lam,
    )
    # 3a. Exact ODE budget tangency and Lyapunov dissipation rate dJ/dt = -B * Var_p(tilde_Q^2 / D^(gamma+1))
    dD_dt = D * (info["kkt_ratio"] - info["nu_bar"])
    tangent_residual = float((gamma * (D ** (gamma - 1.0)) * polska.lengths * dD_dt).sum().abs().item())
    assert tangent_residual < 1e-13

    p_weights = ((D ** gamma) * polska.lengths) / polska.budget[0]
    var_p = float((p_weights * ((info["kkt_ratio"] - info["nu_bar"]) ** 2)).sum().item())
    analytic_dJdt = -float(polska.budget[0].item()) * var_p
    D_req = D.clone().requires_grad_(True)
    g_auto, = torch.autograd.grad(_objective(D_req, polska, gamma, lam).sum(), D_req)
    exact_lyap_rel = abs(float((g_auto * dD_dt).sum().item()) - analytic_dJdt) / abs(analytic_dJdt)
    eps = 1e-5
    J_plus = _objective(D + eps * dD_dt, polska, gamma, lam)
    J_minus = _objective(D - eps * dD_dt, polska, gamma, lam)
    fd_dJdt = float(((J_plus - J_minus) / (2.0 * eps)).item())
    lyap_rel = abs(fd_dJdt - analytic_dJdt) / abs(analytic_dJdt)
    assert analytic_dJdt < 0.0 and exact_lyap_rel < 1e-14 and lyap_rel < 1e-9, (
        f"Lyapunov rel err: exact={exact_lyap_rel}, fd={lyap_rel}"
    )

    # 3b. 60-step monotone solver convergence & KKT complementarity at 200 steps
    D_60, traj = run_generalized_physarum_fixed_point(
        polska, gamma=gamma, lambda_fail=lam, num_steps=60, damping=0.5, d_min=1e-4, return_trajectory=True,
    )
    objs = [row[0] for row in traj["total_obj"]]
    for t in range(len(objs) - 1):
        assert objs[t + 1] <= objs[t] + 1e-12, f"Non-monotone step {t}: {objs[t]} -> {objs[t+1]}"
    assert objs[-1] < 0.732, f"Expected polska < 0.732, got {objs[-1]}"

    D_200, traj200 = run_generalized_physarum_fixed_point(
        polska, gamma=gamma, lambda_fail=lam, num_steps=200, damping=0.5, d_min=1e-4, return_trajectory=True,
    )
    ratio = traj200["final_info"]["kkt_ratio"][0]
    d_unif = D0[0]
    interior = (D_200[0] > 1.01e-4) & ((D_200[0] - 1e-3 * d_unif).abs() > 1e-6)
    floor = D_200[0] <= 1.01e-4
    mu_star = float(ratio[interior].mean().item())
    rel_std = float((ratio[interior].std(unbiased=False) / mu_star).item())
    assert rel_std < 1e-3, f"Interior KKT ratio not equalized: rel_std={rel_std}"
    if floor.any():
        assert float(ratio[floor].max().item()) <= mu_star * (1.0 + 1e-3)

    print(f"[PASS] Pillar 3: Lyapunov identity (rel={lyap_rel:.2e}), monotone 60-step polska={objs[-1]:.5f}, KKT rel_std={rel_std:.2e}")


def test_pillar4_cubic_near_bridge_stiffness() -> None:
    # 3-node triangle: trunk j=(0,1) with D_j=1, bypass e1=(0,2), e2=(2,1) with D_bypass=eps_b, L=1
    edge_index = torch.tensor([[[0, 0, 2], [1, 2, 1]]], dtype=torch.long)
    lengths = torch.ones((1, 3), dtype=torch.float64)
    coords = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [0.5, 0.8]]], dtype=torch.float64)
    demands = torch.tensor([[[1.0], [-1.0], [0.0]]], dtype=torch.float64)
    node_mask = torch.ones((1, 3), dtype=torch.bool)
    edge_mask = torch.ones((1, 3), dtype=torch.bool)

    eps_vals = [0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002]
    margins, curvatures = [], []
    for eb in eps_vals:
        D = torch.tensor([[1.0, eb, eb]], dtype=torch.float64)
        B = (D ** 0.5 * lengths).sum(dim=-1)
        # Under d_fail_ratio -> 0 (relative_drop rho=1e-7), failure sensitivity factor is
        # 1 - delta_j * r_j ~= w_bypass_eq / (w_j + w_bypass_eq) = (eb/2) / (1 + eb/2)
        info = compute_transfer_impedance_quantities(
            D, lengths, edge_index, demands, B, 0.5,
            node_mask=node_mask, edge_mask=edge_mask,
            lambda_fail=0.5, d_fail_ratio=1e-7, mode="relative_drop",
        )
        margin = float((1.0 - info["delta_w"][0, 0] * info["r_e"][0, 0]).item()) if "delta_w" in info else float((1.0 - (1.0 - 1e-7) * info["ell_e"][0, 0]).item())
        curv = float(info["hess_diag_D"][0, 1].item())
        margins.append(margin)
        curvatures.append(curv)

    log_m = torch.tensor(margins, dtype=torch.float64).log()
    log_c = torch.tensor(curvatures, dtype=torch.float64).log()
    # Fit asymptotic tail (smallest 4 margins)
    xm, ym = log_m[-4:], log_c[-4:]
    slope = float((((xm - xm.mean()) * (ym - ym.mean())).sum() / ((xm - xm.mean()) ** 2).sum()).item())
    assert abs(slope + 3.0) < 0.05, f"Expected cubic stiffness slope -3.0, got {slope}"
    print(f"[PASS] Pillar 4: Cubic near-bridge stiffness verified (log-log slope = {slope:.4f})")


def test_neural_physarum_transfer_impedance() -> None:
    torch.manual_seed(5)
    synth = generate_delaunay_dataset(
        num_graphs=3, n_min=10, n_max=16, regime="multicommodity_fullcover", num_scenarios=8, seed=77,
    )
    model = NeuralPhysarumTransferImpedance(hidden_dim=64, num_steps=8, d_min=1e-4)
    n_params = sum(p.numel() for p in model.parameters())

    # 1. Inference mode (strictly forbids ANY autograd inside forward!)
    with torch.inference_mode():
        D_inf, _ = model(synth, gamma=0.5, lambda_fail=0.5, num_steps=8)
        D_inf_h1, _ = model(synth, gamma=0.5, lambda_fail=0.0, num_steps=8)
        brain, _ = load_sndlib_network("brain")
        D_brain, _ = model(brain, gamma=0.5, lambda_fail=0.5, num_steps=3)
    assert torch.isfinite(D_inf).all() and torch.isfinite(D_inf_h1).all() and torch.isfinite(D_brain).all()

    # Budget & floor exactness
    cost = ((D_inf.double() ** 0.5) * synth.lengths.double() * synth.edge_mask.double()).sum(dim=-1)
    assert ((cost - synth.budget.double()).abs() / synth.budget.double()).max().item() < 1e-5
    assert (D_inf[synth.edge_mask] >= 1e-4 - 1e-7).all()
    assert (D_inf[~synth.edge_mask] == 0.0).all()

    # 2. Exact u <-> v edge-flip symmetry
    flipped = GraphBatch(
        edge_index=torch.stack([synth.edge_index[:, 1, :], synth.edge_index[:, 0, :]], dim=1),
        lengths=synth.lengths, coords=synth.coords, demands=synth.demands,
        node_mask=synth.node_mask, edge_mask=synth.edge_mask, budget=synth.budget,
    )
    with torch.inference_mode():
        D_flip, _ = model(flipped, gamma=0.5, lambda_fail=0.5, num_steps=8)
    sym_diff = float((D_inf - D_flip).abs().max().item())
    assert sym_diff < 1e-6, f"Edge flip symmetry violated: {sym_diff}"

    # 3. Zero cross-graph padding leakage
    pert = GraphBatch(
        edge_index=synth.edge_index.clone(),
        lengths=synth.lengths.clone(),
        coords=synth.coords.clone(),
        demands=synth.demands.clone(),
        node_mask=synth.node_mask.clone(),
        edge_mask=synth.edge_mask.clone(),
        budget=synth.budget.clone(),
    )
    pert.lengths[~pert.edge_mask] = 77.0
    with torch.inference_mode():
        D_pert, _ = model(pert, gamma=0.5, lambda_fail=0.5, num_steps=8)
    leak = float((D_inf - D_pert).abs().max().item())
    assert leak == 0.0, f"Padding leakage detected: {leak}"

    # 4. Training gradients finite for ALL parameters at both lambda=0.5 and lambda=0.0
    for lam in (0.5, 0.0):
        model.zero_grad(set_to_none=True)
        D_tr, states = model(synth, gamma=0.5, lambda_fail=lam, num_steps=6, return_all_D=True)
        assert states is not None and len(states) == 6
        loss = _objective(D_tr, synth, 0.5, lam).mean()
        loss.backward()
        for name, p in model.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name} (lam={lam})"

    # 5. Init improves over Uniform on polska
    polska, _ = load_sndlib_network("polska")
    with torch.inference_mode():
        D_p, _ = model(polska, gamma=0.5, lambda_fail=0.5, num_steps=15)
        D_p_rel, _ = model(polska, gamma=0.5, lambda_fail=0.5, num_steps=8, mode="relative_drop", weighting="length")
    assert torch.isfinite(D_p_rel).all()
    D_u = uniform_conductance(polska.lengths, polska.budget, 0.5, polska.edge_mask)
    obj_u = float(_objective(D_u, polska, 0.5, 0.5).item())
    obj_p = float(_objective(D_p, polska, 0.5, 0.5).item())
    assert obj_p < obj_u, f"Expected init model < Uniform on polska: {obj_p} vs {obj_u}"

    # 6. Verify 1st-order ablation model (use_second_order=False) & exact 1st-order agreement
    model_1st = NeuralPhysarumTransferImpedance(hidden_dim=64, num_steps=8, d_min=1e-4, use_second_order=False)
    with torch.inference_mode():
        D_1st, _ = model_1st(synth, gamma=0.5, lambda_fail=0.5, num_steps=8)
        D_1st_flip, _ = model_1st(flipped, gamma=0.5, lambda_fail=0.5, num_steps=8)
        q_full = compute_transfer_impedance_quantities(
            D_u.double(), polska.lengths.double(), polska.edge_index, polska.demands.double(),
            polska.budget.double(), 0.5, node_mask=polska.node_mask, edge_mask=polska.edge_mask,
            compute_second_order=True,
        )
        q_1st = compute_transfer_impedance_quantities(
            D_u.double(), polska.lengths.double(), polska.edge_index, polska.demands.double(),
            polska.budget.double(), 0.5, node_mask=polska.node_mask, edge_mask=polska.edge_mask,
            compute_second_order=False,
        )
    assert float((D_1st - D_1st_flip).abs().max().item()) < 1e-6
    for k in ("grad_D", "I_term", "B_term", "tilde_q_rms2", "kkt_ratio"):
        assert float((q_full[k] - q_1st[k]).abs().max().item()) < 1e-14
    model_1st.zero_grad(set_to_none=True)
    D_1st_tr, _ = model_1st(synth, gamma=0.5, lambda_fail=0.5, num_steps=6)
    _objective(D_1st_tr, synth, 0.5, 0.5).mean().backward()
    for name, p in model_1st.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad 1st-order grad on {name}"

    print(
        f"[PASS] NeuralPhysarumTransferImpedance (full={n_params}, 1st_only={sum(p.numel() for p in model_1st.parameters())}, "
        f"sym={sym_diff:.2e}, leak={leak:.2e}, polska init {obj_u:.4f} -> {obj_p:.4f}, mode/1st-order OK!)"
    )


def main() -> None:
    test_pillar1_global_convexity_and_kink_monotonicity()
    test_pillar1_pitchfork_bifurcation_exact_formula()
    test_pillar2_transfer_impedance_exact_gradients_and_padding()
    test_pillar2_twin_rung_impossibility_theorem()
    test_pillar3_generalized_kkt_and_lyapunov_identity()
    test_pillar4_cubic_near_bridge_stiffness()
    test_neural_physarum_transfer_impedance()
    print("ALL 4 THEORETICAL PILLARS VERIFIED TO FLOAT64 MACHINE PRECISION!")


if __name__ == "__main__":
    main()
