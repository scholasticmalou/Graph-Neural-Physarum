"""Float64 machine-precision verification for Phase 2.4 nonlinear Hazen-Williams hydraulics."""

from __future__ import annotations

from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.hanoi_hydraulics import (
    HANOI_COST_COEFF,
    HANOI_COST_GAMMA,
    HANOI_D_MAX,
    HANOI_D_MIN,
    HW_ALPHA,
    HW_KAPPA,
    HW_OMEGA_EPANET,
    WATER_GAMMA_KW,
    compute_hanoi_objective,
    compute_head_penalty,
    compute_nonlinear_n1_resilience,
    generate_synthetic_water_dataset,
    load_hanoi_network,
    pipe_cost,
    project_box_budget,
    solve_hazen_williams,
)


def test_hanoi_epanet_exact_physics():
    batch, meta = load_hanoi_network(demand_mode="base", budget_reference="literature_6056", dtype=torch.float64)
    assert meta["num_nodes"] == 32
    assert meta["num_edges"] == 34
    assert meta["num_non_bridges"] == 27
    assert meta["num_bridges"] == 7
    assert abs(meta["total_demand_m3s"] - 5.5389) < 1e-3

    # 1. Verify literature $6.056M commercial Hanoi benchmark solution
    d_sw = meta["d_literature_6056_m"].to(torch.float64).unsqueeze(0)
    sw_cost = pipe_cost(d_sw, batch.lengths).item()
    assert abs(sw_cost - 6_056_370.68) < 10.0, f"Unexpected literature cost: {sw_cost}"

    sol_sw = solve_hazen_williams(d_sw, batch, return_tangent=True)
    max_mass_res = sol_sw["max_mass_residual"].item()
    assert max_mass_res < 1e-12, f"Mass conservation residual too large: {max_mass_res}"

    # Verify exact Hazen-Williams constitutive head-loss law on every pipe
    r = HW_OMEGA_EPANET * batch.lengths / ((batch.roughness ** HW_ALPHA) * (d_sw ** HW_KAPPA))
    Q = sol_sw["Q"]
    dH = sol_sw["dH"]
    dH_constit = r.unsqueeze(1) * (Q.abs() ** (HW_ALPHA - 1.0)) * Q
    max_hl_res = (dH - dH_constit).abs().amax().item()
    assert max_hl_res < 1e-9, f"Constitutive head-loss residual too large: {max_hl_res}"

    # Verify power balance: sum_e Q_e dH_e == sum_i q_i (H_res - H_i)
    power_edges = WATER_GAMMA_KW * (Q * dH).sum().item()
    power_nodes = WATER_GAMMA_KW * (batch.demands * (batch.res_head.view(1, 1, 1) - sol_sw["H"])).sum().item()
    assert abs(power_edges - power_nodes) / max(power_edges, 1.0) < 1e-12

    min_head_sw = sol_sw["min_head"].item()
    assert 28.0 < min_head_sw < 33.0, f"Unexpected literature min head: {min_head_sw}"

    # 2. Verify initial Hanoi.inp diameters too
    d_inp = meta["d_inp_m"].to(torch.float64).unsqueeze(0)
    sol_inp = solve_hazen_williams(d_inp, batch, return_tangent=True)
    assert sol_inp["max_mass_residual"].item() < 1e-12
    print(
        f"[PASS] Hanoi EPANET physics | SW cost=${sw_cost:,.0f}, minH={min_head_sw:.3f}m, "
        f"diss={sol_sw['mean_diss_kw'].item():.1f}kW | inp minH={sol_inp['min_head'].item():.3f}m | "
        f"mass_res={max_mass_res:.2e}, hl_res={max_hl_res:.2e}"
    )


def test_box_budget_projection_exact_and_differentiable():
    batch, meta = load_hanoi_network(demand_mode="base", budget_reference="literature_6056", dtype=torch.float64)
    # Create raw diameters that hit BOTH d_min and d_max bounds simultaneously!
    torch.manual_seed(0)
    raw = torch.exp(torch.randn(1, 34, dtype=torch.float64) * 1.2)
    raw.requires_grad_(True)
    d_proj = project_box_budget(raw, batch.lengths, batch.budget, batch.edge_mask)
    assert d_proj.min().item() >= HANOI_D_MIN - 1e-12
    assert d_proj.max().item() <= HANOI_D_MAX + 1e-12
    rel_cost_err = abs(pipe_cost(d_proj, batch.lengths).item() - batch.budget.item()) / batch.budget.item()
    assert rel_cost_err < 1e-13, f"Budget error too large: {rel_cost_err}"
    assert (d_proj <= HANOI_D_MIN + 1e-9).any() and (d_proj >= HANOI_D_MAX - 1e-9).any(), "Expected both bounds active"

    # Check exact Jacobian of project_box_budget via finite differences
    w = torch.randn_like(d_proj)
    loss = (d_proj * w).sum()
    (g_auto,) = torch.autograd.grad(loss, raw)
    eps = 1e-7
    g_fd = torch.zeros_like(raw)
    with torch.no_grad():
        for e in range(34):
            rp = raw.detach().clone()
            rm = raw.detach().clone()
            rp[0, e] += eps
            rm[0, e] -= eps
            lp = (project_box_budget(rp, batch.lengths, batch.budget, batch.edge_mask) * w).sum()
            lm = (project_box_budget(rm, batch.lengths, batch.budget, batch.edge_mask) * w).sum()
            g_fd[0, e] = (lp - lm) / (2.0 * eps)
    rel_grad_err = (g_auto - g_fd).abs().max().item() / g_fd.abs().max().clamp_min(1e-12).item()
    assert rel_grad_err < 1e-7, f"Box projection grad error: {rel_grad_err}"
    print(f"[PASS] Box-budget projection | rel_budget_err={rel_cost_err:.2e}, grad_rel_err={rel_grad_err:.2e}")


def test_nonlinear_envelope_and_implicit_gradcheck():
    batch, meta = load_hanoi_network(demand_mode="multi_stress", budget_reference="literature_6056", dtype=torch.float64)
    d = (meta["d_literature_6056_m"].to(torch.float64) * 0.95).clamp(HANOI_D_MIN, HANOI_D_MAX).unsqueeze(0).clone().requires_grad_(True)

    # 1. Exact Nonlinear Envelope Theorem for frictional power dissipation:
    #    d P_diss / d d_e == -kappa * 9.81 * mean_k(Q_e * dH_e) / d_e
    sol = solve_hazen_williams(d, batch)
    (g_diss_auto,) = torch.autograd.grad(sol["mean_diss_kw"].sum(), d, retain_graph=True)
    with torch.no_grad():
        g_diss_env = -HW_KAPPA * WATER_GAMMA_KW * (sol["Q"] * sol["dH"]).mean(dim=1) / d
    env_rel = (g_diss_auto - g_diss_env).abs().max().item() / g_diss_env.abs().max().item()
    assert env_rel < 1e-11, f"Nonlinear envelope mismatch: {env_rel}"

    # 2. Full implicit gradcheck on nominal + head penalty + exact N-1 pipe bursts (finite difference check)
    d2 = d.detach().clone().requires_grad_(True)
    out = compute_hanoi_objective(d2, batch, lambda_fail=0.5, nom_head_weight=250.0, n1_head_weight=15.0, d_fail_ratio=0.05, smooth_tau=0.25)
    (g_tot_auto,) = torch.autograd.grad(out["total"].sum(), d2)

    eps = 1e-7
    g_tot_fd = torch.zeros_like(d2)
    with torch.no_grad():
        for e in range(34):
            dp = d2.detach().clone()
            dm = d2.detach().clone()
            dp[0, e] += eps
            dm[0, e] -= eps
            lp = compute_hanoi_objective(dp, batch, lambda_fail=0.5, nom_head_weight=250.0, n1_head_weight=15.0, d_fail_ratio=0.05, smooth_tau=0.25)["total"].item()
            lm = compute_hanoi_objective(dm, batch, lambda_fail=0.5, nom_head_weight=250.0, n1_head_weight=15.0, d_fail_ratio=0.05, smooth_tau=0.25)["total"].item()
            g_tot_fd[0, e] = (lp - lm) / (2.0 * eps)
    tot_rel = (g_tot_auto - g_tot_fd).abs().max().item() / g_tot_fd.abs().max().item()
    assert tot_rel < 1e-7, f"Implicit adjoint N-1 gradcheck failed: {tot_rel}"
    print(f"[PASS] Nonlinear Envelope & Implicit Adjoint | env_rel={env_rel:.2e}, full_N1_grad_rel={tot_rel:.2e}")


def test_padding_invariance_and_edge_flip_symmetry():
    ds = generate_synthetic_water_dataset(4, 16, 24, num_scenarios=2, seed=77, dtype=torch.float64)
    d = project_box_budget(torch.ones((4, ds.num_edges), dtype=torch.float64), ds.lengths, ds.budget, ds.edge_mask)
    sol1 = solve_hazen_williams(d, ds, return_tangent=True)
    assert sol1["max_mass_residual"].item() < 1e-11

    # Flip half of the edges u <-> v: H and diss_kw must be bit-identical, Q flips sign
    ei_flip = ds.edge_index.clone()
    flip_mask = (torch.arange(ds.num_edges) % 2 == 0)
    ei_flip[:, 0, flip_mask] = ds.edge_index[:, 1, flip_mask]
    ei_flip[:, 1, flip_mask] = ds.edge_index[:, 0, flip_mask]
    ds_flip = ds.slice(slice(None))
    ds_flip.edge_index = ei_flip
    sol2 = solve_hazen_williams(d, ds_flip)
    h_diff = (sol1["H"] - sol2["H"]).abs().amax().item()
    assert h_diff < 1e-11, f"Edge flip asymmetry: {h_diff}"

    # Verify padded edges carry zero gradient and zero leakage into graph 0
    d_req = d.clone().requires_grad_(True)
    obj = compute_hanoi_objective(d_req, ds, lambda_fail=0.35)
    (g,) = torch.autograd.grad(obj["total"][0], d_req)
    leak = g[1:].abs().amax().item()
    pad_g = g[0, ~ds.edge_mask[0]].abs().amax().item() if (~ds.edge_mask[0]).any() else 0.0
    assert leak == 0.0 and pad_g == 0.0, f"Cross-graph/pad leak: {leak}, {pad_g}"
    print(f"[PASS] Batched synthetic WDN | mass_res={sol1['max_mass_residual'].item():.2e}, flip_diff={h_diff:.2e}, leak={leak:.2e}")


def audit_tangent_sm_vs_exact_nonlinear_n1():
    """Quantify the EXACT error of linear tangent Sherman-Morrison N-1 vs exact nonlinear GGA N-1 on Hanoi."""
    batch, meta = load_hanoi_network(demand_mode="base", budget_reference="inp_initial", dtype=torch.float64)
    d = meta["d_inp_m"].to(torch.float64).unsqueeze(0)
    sol = solve_hazen_williams(d, batch, return_tangent=True)
    H0 = sol["H"][0, 0]       # [N]
    Q0 = sol["Q"][0, 0]       # [M]
    dH0 = sol["dH"][0, 0]     # [M]
    g_tan = sol["g_tan"][0, 0]  # [M]
    J_tan = sol["J_tan"][0, 0]  # [N, N]
    R_tan = torch.linalg.inv(J_tan)
    R_tan[0, :] = 0.0
    R_tan[:, 0] = 0.0

    # For each non-bridge pipe j, compare 1st-order tangent SM vs exact nonlinear GGA closure
    nb_indices = torch.nonzero(batch.non_bridge_mask[0], as_tuple=False).squeeze(-1).tolist()
    rel_diss_errs = []
    min_h_errs = []
    for j in nb_indices:
        # Exact nonlinear GGA solve with pipe j degraded to 5% diameter (99.99995% conductance drop)
        d_fail = d.clone()
        d_fail[0, j] = d_fail[0, j] * 0.05
        sol_exact = solve_hazen_williams(d_fail, batch)
        exact_diss = sol_exact["mean_diss_kw"].item()
        exact_min_h = sol_exact["min_head"].item()

        # Linear tangent Sherman-Morrison prediction for removing pipe j:
        # Removing flow Q0_j from pipe j in linearized tangent network =>
        # dH_nodes = R_tan * b_j * (-Q0_j / (1 - g_tan_j * r_tan_j))
        u_j, v_j = int(batch.edge_index[0, 0, j]), int(batch.edge_index[0, 1, j])
        b_col = R_tan[:, u_j] - R_tan[:, v_j]
        r_tan_j = (b_col[u_j] - b_col[v_j]).item()
        denom = max(1.0 - g_tan[j].item() * r_tan_j, 1e-6)
        delta_H_sm = b_col * (Q0[j].item() / denom)
        H_sm = H0 + delta_H_sm
        user_mask = sol["user_mask"][0]
        sm_min_h = H_sm[user_mask].amin().item()
        sm_diss = WATER_GAMMA_KW * (batch.demands[0, 0] * (batch.res_head[0] - H_sm)).sum().item()

        rel_diss_errs.append(abs(sm_diss - exact_diss) / max(exact_diss, 1e-9))
        min_h_errs.append(abs(sm_min_h - exact_min_h))

    mean_diss_err = 100.0 * sum(rel_diss_errs) / len(rel_diss_errs)
    max_diss_err = 100.0 * max(rel_diss_errs)
    mean_h_err = sum(min_h_errs) / len(min_h_errs)
    max_h_err = max(min_h_errs)
    print(
        f"[AUDIT] Tangent-SM vs Exact Nonlinear GGA N-1 across 27 Hanoi pipes:\n"
        f"        Diss rel err: mean={mean_diss_err:.2f}%, max={max_diss_err:.2f}% | "
        f"Min-Head err: mean={mean_h_err:.2f}m, max={max_h_err:.2f}m"
    )


if __name__ == "__main__":
    test_hanoi_epanet_exact_physics()
    test_box_budget_projection_exact_and_differentiable()
    test_nonlinear_envelope_and_implicit_gradcheck()
    test_padding_invariance_and_edge_flip_symmetry()
    audit_tangent_sm_vs_exact_nonlinear_n1()
    print("ALL PHASE 2.4 NONLINEAR HYDRAULICS VERIFICATION TESTS PASSED!")
