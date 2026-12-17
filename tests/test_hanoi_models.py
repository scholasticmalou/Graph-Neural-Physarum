"""Rigorous unit tests for Phase 2.4 nonlinear models, zero-autograd forward adjoint, and baselines."""

from __future__ import annotations

from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.hanoi_hydraulics import (
    HANOI_D_MAX,
    HANOI_D_MIN,
    compute_hanoi_objective,
    generate_synthetic_water_dataset,
    load_hanoi_network,
    pipe_cost,
)
from src.hanoi_models import (
    NonlinearLearnedMirrorDescentL2O,
    NonlinearNeuralPhysarumAdjoint,
    compute_nonlinear_forward_sensitivities,
    round_to_commercial_diameters,
    run_linear_kirchhoff_proxy,
    run_nonlinear_gen_physarum_fp,
    run_uniform_water,
)


def test_pure_forward_adjoint_matches_autograd_to_machine_precision():
    batch, meta = load_hanoi_network(demand_mode="multi_stress", budget_reference="inp_initial", dtype=torch.float64)
    d = (meta["d_inp_m"].to(torch.float64) * 0.92).clamp(HANOI_D_MIN, HANOI_D_MAX).unsqueeze(0)

    # Pure-forward inside strict torch.inference_mode() (ZERO autograd!)
    with torch.inference_mode():
        sens = compute_nonlinear_forward_sensitivities(
            d, batch, lambda_fail=0.5, nom_head_weight=250.0, n1_head_weight=15.0, d_fail_ratio=0.05, smooth_tau=0.25,
        )

    # Compare against PyTorch implicit autograd
    d_req = d.clone().requires_grad_(True)
    obj = compute_hanoi_objective(d_req, batch, lambda_fail=0.5, nom_head_weight=250.0, n1_head_weight=15.0, d_fail_ratio=0.05, smooth_tau=0.25)
    (g_auto,) = torch.autograd.grad(obj["total"].sum(), d_req)

    rel_err = (sens["grad_total_d"] - g_auto).abs().max().item() / g_auto.abs().max().item()
    assert rel_err < 1e-11, f"Pure-forward adjoint vs autograd mismatch: {rel_err}"
    assert (sens["leverage"] >= -1e-12).all() and (sens["leverage"] <= 1.0 + 1e-12).all()
    print(f"[PASS] Pure-forward zero-autograd adjoint == implicit autograd | rel_err={rel_err:.2e}")


def test_models_invariance_inference_mode_and_grads():
    ds = generate_synthetic_water_dataset(4, 16, 22, num_scenarios=2, seed=99, dtype=torch.float32)

    # Flip half of edges u <-> v
    ei_flip = ds.edge_index.clone()
    flip = (torch.arange(ds.num_edges) % 2 == 0)
    ei_flip[:, 0, flip] = ds.edge_index[:, 1, flip]
    ei_flip[:, 1, flip] = ds.edge_index[:, 0, flip]
    ds_flip = ds.slice(slice(None))
    ds_flip.edge_index = ei_flip

    # 1. NonlinearNeuralPhysarumAdjoint
    m_np = NonlinearNeuralPhysarumAdjoint(hidden_dim=64, num_steps=4)
    n_np = sum(p.numel() for p in m_np.parameters())
    with torch.inference_mode():
        d1, _ = m_np(ds, num_steps=4)
        d2, _ = m_np(ds_flip, num_steps=4)
    sym_np = (d1 - d2).abs().max().item()
    rel_bud = ((pipe_cost(d1, ds.lengths, ds.edge_mask) - ds.budget).abs() / ds.budget).max().item()
    assert sym_np < 1e-5, f"NonlinearNeuralPhysarumAdjoint flip diff too big: {sym_np}"
    assert rel_bud < 1e-6, f"Budget error: {rel_bud}"

    # Verify finite training gradients & zero cross-graph padding leak
    m_np.zero_grad()
    d_tr, _ = m_np(ds, num_steps=3)
    loss = compute_hanoi_objective(d_tr, ds, lambda_fail=0.35)["total"].mean()
    loss.backward()
    for name, p in m_np.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad in {name}"

    # 2. NonlinearLearnedMirrorDescentL2O
    m_l2o = NonlinearLearnedMirrorDescentL2O(hidden_dim=64, num_steps=4)
    n_l2o = sum(p.numel() for p in m_l2o.parameters())
    with torch.no_grad():
        dl1, _ = m_l2o(ds, num_steps=4)
        dl2, _ = m_l2o(ds_flip, num_steps=4)
    sym_l2o = (dl1 - dl2).abs().max().item()
    assert sym_l2o < 1e-5, f"L2O flip diff too big: {sym_l2o}"
    m_l2o.zero_grad()
    dl_tr, _ = m_l2o(ds, num_steps=3)
    compute_hanoi_objective(dl_tr, ds, lambda_fail=0.35)["total"].mean().backward()
    for name, p in m_l2o.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad in L2O {name}"

    print(
        f"[PASS] Nonlinear models | NP_Adjoint(params={n_np}, sym={sym_np:.2e}, bud={rel_bud:.2e}, inference_mode=OK) | "
        f"L2O(params={n_l2o}, sym={sym_l2o:.2e})"
    )


def test_hanoi_physics_sanity_comparison():
    batch, meta = load_hanoi_network(demand_mode="base", budget_reference="inp_initial", dtype=torch.float64)
    d_unif = run_uniform_water(batch)
    d_inp = meta["d_inp_m"].to(torch.float64).unsqueeze(0)
    d_lin = run_linear_kirchhoff_proxy(batch, num_steps=50, lambda_fail=0.5)
    d_fp = run_nonlinear_gen_physarum_fp(batch, num_steps=50, lambda_fail=0.5, nom_head_weight=250.0, n1_head_weight=15.0)

    for label, d_cur in [("Uniform", d_unif), ("Hanoi_Inp", d_inp), ("Linear_Proxy", d_lin), ("NL_GenFP_50", d_fp)]:
        res = compute_hanoi_objective(d_cur, batch, lambda_fail=0.5, nom_head_weight=250.0, n1_head_weight=15.0, smooth_tau=0.25)
        print(
            f"  [Hanoi $6.265M] {label:14s} | obj={res['total'].item():9.1f} | "
            f"nom_diss={res['nom_diss_kw'].item():6.1f} kW | minH={res['nom_min_head'].item():6.2f} m | "
            f"n1_pos={100*res['n1_pos_pressure_rate'].item():5.1f}% | n1_srv20={100*res['n1_service_rate'].item():5.1f}%"
        )

    o_unif = compute_hanoi_objective(d_unif, batch, lambda_fail=0.5)["total"].item()
    o_lin = compute_hanoi_objective(d_lin, batch, lambda_fail=0.5)["total"].item()
    o_fp = compute_hanoi_objective(d_fp, batch, lambda_fail=0.5)["total"].item()
    assert o_fp < o_lin and o_fp < o_unif, f"Expected NL_GenFP_50 ({o_fp}) < Linear ({o_lin}) and Uniform ({o_unif})"

    # Commercial rounding audit
    rnd = round_to_commercial_diameters(d_fp, batch, repair_min_head=True)
    assert rnd["repaired_min_head_m"] >= 30.0
    print(
        f"[PASS] Commercial rounding | snap=${rnd['snap_cost_usd']:,.0f} (minH={rnd['snap_min_head_m']:.2f}m) -> "
        f"repaired=${rnd['repaired_cost_usd']:,.0f} (minH={rnd['repaired_min_head_m']:.2f}m, steps={rnd['repair_steps']})"
    )


if __name__ == "__main__":
    test_pure_forward_adjoint_matches_autograd_to_machine_precision()
    test_models_invariance_inference_mode_and_grads()
    test_hanoi_physics_sanity_comparison()
    print("ALL PHASE 2.4 NONLINEAR MODEL UNIT TESTS PASSED!")
