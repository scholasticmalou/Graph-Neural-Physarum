"""Unit tests for multi-reservoir real EPANET WDN physics, implicit adjoint, and zero-autograd sensitivities."""

from __future__ import annotations

import torch

from src.hanoi_hydraulics import (
    EPANET_MULTI_WDN_SPECS,
    compute_hanoi_objective,
    load_epanet_wdn,
    load_hanoi_network,
    solve_hazen_williams,
)
from src.hanoi_models import compute_nonlinear_forward_sensitivities


def test_all_five_epanet_wdns_exact_gga_and_hanoi_parity():
    # 1. Exact parity between legacy load_hanoi_network and general load_epanet_wdn("hanoi")
    b_old, m_old = load_hanoi_network(dtype=torch.float64)
    b_new, m_new = load_epanet_wdn("hanoi", dtype=torch.float64)
    sol_old = solve_hazen_williams(b_old.d_ref, b_old, return_tangent=True)
    sol_new = solve_hazen_williams(b_new.d_ref, b_new, return_tangent=True)
    assert float((sol_old["H"] - sol_new["H"]).abs().max()) < 1e-12
    assert float((sol_old["Q"] - sol_new["Q"]).abs().max()) < 1e-12
    assert float((sol_old["diss_kw"] - sol_new["diss_kw"]).abs().max()) < 1e-11

    # 2. All 5 pure-gravity SI Hazen-Williams municipal WDNs solve to < 1e-12 residual
    for name in ("hanoi", "pescara", "zhijiang", "modena", "balerma"):
        batch, meta = load_epanet_wdn(name, dtype=torch.float64)
        sol = solve_hazen_williams(batch.d_ref, batch, return_tangent=True)
        mass_res = float(sol["max_mass_residual"].item())
        hl_res = float(sol["max_hl_residual"].item())
        min_p = float(sol["min_pressure"].amin().item())
        diss = float(sol["mean_diss_kw"].item())
        scale_hl = float(sol["dH"].abs().amax().clamp_min(1.0).item())
        rel_hl_res = hl_res / scale_hl
        print(
            f"  [{name:8s}] N={meta['num_nodes']:3d} (R={meta['num_reservoirs']}), M={meta['num_edges']:3d} "
            f"(NB={meta['num_non_bridges']:3d}), Q_tot={meta['total_demand_m3s']:.3f} m3/s | "
            f"P_inp={diss:7.2f} kW, minH={float(sol['min_head'].amin().item()):6.2f} m, minP={min_p:6.2f} m | "
            f"mass_res={mass_res:.2e}, rel_hl={rel_hl_res:.2e}",
            flush=True,
        )
        assert mass_res < 1e-12, f"{name} mass residual too large: {mass_res}"
        assert rel_hl_res < 1e-11, f"{name} relative headloss residual too large: {rel_hl_res}"
        assert torch.isfinite(sol["H"]).all() and torch.isfinite(sol["Q"]).all()


def test_multireservoir_unequal_head_adjoint_and_zero_autograd_parity():
    """Verify on Pescara (3 reservoirs: 57.00, 53.08, 55.00 m; non-zero elevations) that:
      1. Pure-forward zero-autograd sensitivity matches implicit autograd to < 1e-10 (BOTH lam=0 and lam=0.5).
      2. Implicit autograd matches central finite differences to < 1e-5.
    """
    for name in ("hanoi", "pescara", "modena"):
        batch, meta = load_epanet_wdn(name, dtype=torch.float64)
        d0 = batch.d_ref.clone()
        d_lo, d_hi = meta["d_box_m"]

        for lam in (0.0, 0.5):
            # Only test N-1 on hanoi & pescara (modena has 270 non-bridges, fast on GPU but keep CPU test snappy)
            if name == "modena" and lam > 0.0:
                continue
            d_var = d0.clone().detach().requires_grad_(True)
            obj = compute_hanoi_objective(d_var, batch, lambda_fail=lam, nom_head_weight=500.0)["total"].sum()
            (grad_ag,) = torch.autograd.grad(obj, d_var)

            with torch.inference_mode():
                sens = compute_nonlinear_forward_sensitivities(
                    d0, batch, lambda_fail=lam, nom_head_weight=500.0, d_min=d_lo, d_max=d_hi,
                )
            rel_err = float((sens["grad_total_d"] - grad_ag).abs().max() / grad_ag.abs().max().clamp_min(1e-12))
            print(f"  [Adjoint Parity] {name:8s} (lam={lam:.1f}): max_rel_err(zero_autograd vs autograd) = {rel_err:.2e}", flush=True)
            assert rel_err < 1e-10, f"{name} lam={lam} parity failed: {rel_err}"

    # Finite-difference check on Pescara (3 unequal reservoirs, lam=0.0) on 5 representative pipes
    batch, _ = load_epanet_wdn("pescara", dtype=torch.float64)
    d_var = batch.d_ref.clone().detach().requires_grad_(True)
    obj = compute_hanoi_objective(d_var, batch, lambda_fail=0.0, nom_head_weight=500.0)["total"].sum()
    (grad_ag,) = torch.autograd.grad(obj, d_var)
    eps = 1e-6
    max_fd_err = 0.0
    for ei in (0, 10, 25, 50, 80):
        dp = batch.d_ref.clone()
        dm = batch.d_ref.clone()
        dp[0, ei] += eps
        dm[0, ei] -= eps
        with torch.no_grad():
            fp = compute_hanoi_objective(dp, batch, lambda_fail=0.0, nom_head_weight=500.0)["total"].item()
            fm = compute_hanoi_objective(dm, batch, lambda_fail=0.0, nom_head_weight=500.0)["total"].item()
        fd = (fp - fm) / (2.0 * eps)
        ag = float(grad_ag[0, ei].item())
        err = abs(fd - ag) / max(abs(ag), 1.0)
        max_fd_err = max(max_fd_err, err)
    print(f"  [FD Check] pescara (3 unequal reservoirs): max_rel_err(autograd vs FD) = {max_fd_err:.2e}", flush=True)
    assert max_fd_err < 1e-5, f"Pescara FD check failed: {max_fd_err}"


if __name__ == "__main__":
    test_all_five_epanet_wdns_exact_gga_and_hanoi_parity()
    test_multireservoir_unequal_head_adjoint_and_zero_autograd_parity()
    print("ALL MULTI-WDN EPANET TESTS PASSED!", flush=True)
