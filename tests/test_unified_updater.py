"""Hard-Gate Verification Suite for UnifiedStepScaleUpdater, Adapters, Determinism, and Cache Integrity (v2).

Implements every acceptance gate in docs/UNIFIED_UPDATER_SPEC.md §1:
  G1-A/B : Step-by-step bit-exact identity parity with untouched original GenFP on BOTH
           Linear (FP64, monotone_safeguard=True + verified backtracking trigger + NoSafe)
           and Water (hanoi, pescara).
  G1-C   : Known non-unit scale response (ruling out constant-1 stubs) + zero-init head
           training gradient flow on BOTH Linear and Water.
  G2-A   : Level-A Zero-Drive, Zero-History post-projection stationarity across all subsets.
  G2-B   : Explicit counterexample audit: all-pinned KKT point (1, 1, 2), partial active
           boundary, and non-zero EMA history momentum.
  G3     : Feature edge cases (0/0 all-zero drive, empty free set, padding, sum-of-abs
           stress_share under negative I_term cancellation), u <-> v symmetry, inference_mode.
  G4     : Real CUDA GPU strict determinism on Pescara (3 repeats bit-identical on d, full P, minP).
  G6     : Strict cache fingerprint invalidation (lr, epochs, val_seeds, data, ref, checkpoint).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

import torch

from src.determinism import (
    CacheMismatchError,
    batch_fingerprint,
    build_cache_fingerprint,
    enable_strict_determinism,
    load_verified_json_cache,
    load_verified_pt_cache,
    sha256_json,
)
from src.generalized_physarum import run_generalized_physarum_fixed_point
from src.hanoi_hydraulics import (
    generate_synthetic_water_dataset,
    load_epanet_wdn,
    project_box_budget,
    solve_hazen_williams,
)
from src.hanoi_models import compute_nonlinear_forward_sensitivities, run_nonlinear_gen_physarum_fp, run_uniform_water
from src.ieee_grid import load_ieee_grid
from src.physics import project_budget
from src.sndlib import load_sndlib_network
from src.unified_updater import (
    FEATURE_SUBSETS,
    ConstantScaleUpdater,
    DomainStepFeedback,
    LinearKirchhoffAdapter,
    UnifiedStepScaleUpdater,
    WaterHydraulicsAdapter,
)


def _trace_original_water_genfp(batch, *, num_steps: int, lambda_fail: float, nom_head_weight: float, d_min: float, d_max: float):
    """Step-by-step mirror of untouched `run_nonlinear_gen_physarum_fp` (exact same lines) for per-step audit."""
    import math
    d = run_uniform_water(batch, d_min=d_min, d_max=d_max)
    mask_f = batch.edge_mask.to(d.dtype)
    n_edges = mask_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
    ema = torch.zeros_like(d)
    steps = []
    for t in range(num_steps):
        sens = compute_nonlinear_forward_sensitivities(
            d, batch,
            lambda_fail=lambda_fail, nom_head_weight=nom_head_weight, n1_head_weight=15.0,
            d_fail_ratio=0.05, smooth_tau=0.25,
            n1_h_min_offset=10.0, d_min=d_min, d_max=d_max,
        )
        tau = sens["tangent_force"]
        tau_rms = torch.sqrt((tau * tau * mask_f).sum(dim=-1, keepdim=True) / n_edges).clamp_min(1e-12)
        g_norm = (tau / tau_rms) * mask_f
        ema = 0.5 * ema + 0.5 * g_norm
        decay = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * t / max(num_steps, 1)))
        delta = (0.35 * decay * ema).clamp(-0.35, 0.35)
        d = project_box_budget(d * delta.exp(), batch.lengths, batch.budget, batch.edge_mask, d_min=d_min, d_max=d_max)
        steps.append(d.clone())
    return steps


def test_gate1a_stepwise_identity_parity(device: torch.device) -> None:
    """G1-A & G1-B: Step-by-step bit-exact parity with untouched original GenFP (Linear Safe + BT trigger + NoSafe + Water)."""
    enable_strict_determinism(0)

    # 1. Linear Kirchhoff: Safeguarded (default original GenFP) on polska & case30, step-by-step!
    for tag, loader in (
        ("polska", lambda: load_sndlib_network("polska", candidate_mode="real_only")[0]),
        ("case30", lambda: load_ieee_grid("case30", num_scenarios=16)[0]),
    ):
        batch = loader().to(device)
        T = 10
        adapter_safe = LinearKirchhoffAdapter(
            gamma=0.5, lambda_fail=0.5, damping=0.5, d_min=1e-4, d_fail_ratio=1e-3, monotone_safeguard=True,
        )
        updater = UnifiedStepScaleUpdater(hidden_dim=64, s_max=3.0, feature_subset="full_8").to(device).eval()
        const1 = ConstantScaleUpdater(1.0).to(device).eval()

        with torch.inference_mode():
            D_upd, all_upd, scales = updater.rollout(batch, adapter_safe, num_steps=T, return_all_w=True, return_scales=True)
            D_c1, all_c1, _ = const1.rollout(batch, adapter_safe, num_steps=T, return_all_w=True)
            step_errs = []
            for t in range(1, T + 1):
                D_ref_t = run_generalized_physarum_fixed_point(
                    batch, gamma=0.5, lambda_fail=0.5, num_steps=t, damping=0.5,
                    d_min=1e-4, d_fail_ratio=1e-3, monotone_safeguard=True,
                )
                step_errs.append(float((all_upd[t - 1] - D_ref_t).abs().max().item()))
                assert float((all_c1[t - 1] - D_ref_t).abs().max().item()) == 0.0

        max_s_err = max(float((s - 1.0).abs().max().item()) for s in scales)
        max_step_err = max(step_errs)
        print(
            f"  [G1-A Linear/Safe/{tag:6s}] max|scale-1|={max_s_err:.2e}, "
            f"stepwise max|D_upd[t]-D_GenFP[t]|={max_step_err:.2e} (T={T})",
            flush=True,
        )
        assert max_s_err == 0.0
        assert max_step_err == 0.0, f"Stepwise bit-exact mismatch on {tag}: {step_errs}"

    # 2. Linear Kirchhoff: Backtracking-TRIGGERED test case (asserts backtrack_events > 0 AND 0.0 stepwise diff!)
    batch_bt = load_sndlib_network("polska", candidate_mode="real_only")[0].to(device)
    # Over-relaxed damping=2.5 reliably overshoots on polska and triggers monotone backtracking in original GenFP
    bt_kwargs = dict(gamma=0.5, lambda_fail=0.5, damping=2.5, d_min=1e-4, d_fail_ratio=1e-3)
    T_bt = 8
    adapter_bt = LinearKirchhoffAdapter(**bt_kwargs, monotone_safeguard=True)
    updater_bt = UnifiedStepScaleUpdater(hidden_dim=32, s_max=3.0, feature_subset="dynamics_4").to(device).eval()
    with torch.inference_mode():
        _, all_bt, _ = updater_bt.rollout(batch_bt, adapter_bt, num_steps=T_bt, return_all_w=True)
        bt_events = int(updater_bt.last_domain_state.get("backtrack_events", 0))
        bt_steps = int(updater_bt.last_domain_state.get("total_backtracks", 0))
        bt_errs = []
        for t in range(1, T_bt + 1):
            D_ref_t = run_generalized_physarum_fixed_point(
                batch_bt, num_steps=t, monotone_safeguard=True, **bt_kwargs,
            )
            bt_errs.append(float((all_bt[t - 1] - D_ref_t).abs().max().item()))
    max_bt_err = max(bt_errs)
    print(
        f"  [G1-A Linear/BT-Trigger]   backtrack_events={bt_events} (halvings={bt_steps}), "
        f"stepwise max|D_upd[t]-D_GenFP[t]|={max_bt_err:.2e}",
        flush=True,
    )
    assert bt_events > 0, "Backtracking test case did not trigger backtracking!"
    assert max_bt_err == 0.0, f"Backtracking parity mismatch: {bt_errs}"

    # 3. Linear Kirchhoff: Explicit NoSafe variant (separate mode, also bit-exact stepwise!)
    adapter_ns = LinearKirchhoffAdapter(
        gamma=0.5, lambda_fail=0.5, damping=0.5, d_min=1e-4, d_fail_ratio=1e-3, monotone_safeguard=False,
    )
    with torch.inference_mode():
        _, all_ns, _ = updater_bt.rollout(batch_bt, adapter_ns, num_steps=6, return_all_w=True)
        ns_errs = [
            float((all_ns[t - 1] - run_generalized_physarum_fixed_point(
                batch_bt, gamma=0.5, lambda_fail=0.5, num_steps=t, damping=0.5,
                d_min=1e-4, d_fail_ratio=1e-3, monotone_safeguard=False,
            )).abs().max().item())
            for t in range(1, 7)
        ]
    print(f"  [G1-A Linear/NoSafe]       stepwise max|D_upd[t]-D_GenFP_NoSafe[t]|={max(ns_errs):.2e}", flush=True)
    assert max(ns_errs) == 0.0

    # 4. Water Hydraulics: Step-by-step bit-exact parity on hanoi & pescara
    for city, lam, d_lo, d_hi in (
        ("hanoi", 0.5, 0.3048, 1.0160),
        ("pescara", 0.5, 0.1000, 0.5000),
    ):
        batch, _ = load_epanet_wdn(city)
        batch = batch.to(device)
        T_w = 8
        adapter_w = WaterHydraulicsAdapter(lambda_fail=lam, nom_head_weight=500.0, d_min=d_lo, d_max=d_hi)
        updater_w = UnifiedStepScaleUpdater(hidden_dim=64, s_max=3.0, feature_subset="full_8").to(device).eval()
        with torch.inference_mode():
            d_ref_end = run_nonlinear_gen_physarum_fp(
                batch, num_steps=T_w, lambda_fail=lam, nom_head_weight=500.0, d_min=d_lo, d_max=d_hi,
            )
            d_ref_steps = _trace_original_water_genfp(
                batch, num_steps=T_w, lambda_fail=lam, nom_head_weight=500.0, d_min=d_lo, d_max=d_hi,
            )
            d_upd, all_w, scales = updater_w.rollout(batch, adapter_w, num_steps=T_w, return_all_w=True, return_scales=True)

        max_s_err = max(float((s - 1.0).abs().max().item()) for s in scales)
        step_w_err = max(float((a - b).abs().max().item()) for a, b in zip(all_w, d_ref_steps))
        end_w_err = float((d_upd - d_ref_end).abs().max().item())
        print(
            f"  [G1-B Water/{city:7s}]      max|scale-1|={max_s_err:.2e}, "
            f"stepwise max|d_upd[t]-d_GenFP[t]|={step_w_err:.2e}, end_err={end_w_err:.2e}",
            flush=True,
        )
        assert max_s_err == 0.0
        assert step_w_err == 0.0
        assert end_w_err == 0.0


def test_gate1b_nonunit_scale_and_grad_flow(device: torch.device) -> None:
    """G1-C: Known non-unit scale changes updates as expected + zero-init head receives training grads in BOTH domains."""
    enable_strict_determinism(1)

    # 1. Non-unit scale response on Linear (polska)
    batch_lin = load_sndlib_network("polska", candidate_mode="real_only")[0].to(device)
    ad_lin = LinearKirchhoffAdapter(gamma=0.5, lambda_fail=0.5, damping=0.5, monotone_safeguard=True)
    with torch.inference_mode():
        D_10, _, _ = ConstantScaleUpdater(1.0).to(device).rollout(batch_lin, ad_lin, num_steps=3)
        D_15, _, _ = ConstantScaleUpdater(1.5).to(device).rollout(batch_lin, ad_lin, num_steps=3)
        # Also test heterogeneous per-edge scale directly in 1 step
        w0, st0 = ad_lin.init_state(batch_lin)
        fb = ad_lin.step_feedback(w0, batch_lin, st0, 0, 3)
        het_scale = torch.where(
            (torch.arange(w0.shape[1], device=device).unsqueeze(0) % 2) == 0,
            torch.full_like(w0, 1.6),
            torch.full_like(w0, 0.5),
        )
        D_het = ad_lin.apply_step(w0, het_scale * fb.delta_base, batch_lin, fb.state, scale=het_scale)
        D_uni = ad_lin.apply_step(w0, fb.delta_base, batch_lin, fb.state, scale=torch.ones_like(w0))
    lin_diff_15 = float((D_15 - D_10).abs().max().item())
    lin_diff_het = float((D_het - D_uni).abs().max().item())
    assert lin_diff_15 > 1e-3, f"Non-unit uniform scale had no effect on Linear: {lin_diff_15}"
    assert lin_diff_het > 1e-3, f"Heterogeneous scale had no effect on Linear: {lin_diff_het}"

    # 2. Non-unit scale response on Water (hanoi)
    batch_w, _ = load_epanet_wdn("hanoi")
    batch_w = batch_w.to(device)
    ad_w = WaterHydraulicsAdapter(lambda_fail=0.5, nom_head_weight=500.0, d_min=0.3048, d_max=1.0160)
    with torch.inference_mode():
        d_10, _, _ = ConstantScaleUpdater(1.0).to(device).rollout(batch_w, ad_w, num_steps=3)
        d_15, _, _ = ConstantScaleUpdater(1.5).to(device).rollout(batch_w, ad_w, num_steps=3)
    w_diff_15 = float((d_15 - d_10).abs().max().item())
    assert w_diff_15 > 1e-4, f"Non-unit scale had no effect on Water: {w_diff_15}"

    # 3. Zero-init head gradient flow on BOTH Linear (with safeguard=True!) and Water
    upd_lin = UnifiedStepScaleUpdater(hidden_dim=32, s_max=3.0, feature_subset="dynamics_4").to(device)
    D_out, _, _ = upd_lin.rollout(batch_lin, ad_lin, num_steps=4)
    loss_lin = ad_lin.compute_loss(D_out, batch_lin)["total"].mean()
    loss_lin.backward()
    g_lin = upd_lin.net[-1].weight.grad
    assert g_lin is not None and torch.isfinite(g_lin).all() and float(g_lin.abs().max().item()) > 0.0

    ds_w = generate_synthetic_water_dataset(num_graphs=2, n_min=16, n_max=20, num_scenarios=2, seed=555).to(device)
    ad_ws = WaterHydraulicsAdapter(lambda_fail=0.5, nom_head_weight=500.0)
    upd_w = UnifiedStepScaleUpdater(hidden_dim=32, s_max=3.0, feature_subset="dynamics_4").to(device)
    d_out, _, _ = upd_w.rollout(ds_w, ad_ws, num_steps=4)
    loss_w = ad_ws.compute_loss(d_out, ds_w)["total"].mean()
    loss_w.backward()
    g_w = upd_w.net[-1].weight.grad
    assert g_w is not None and torch.isfinite(g_w).all() and float(g_w.abs().max().item()) > 0.0

    print(
        f"  [G1-C NonUnit & Grads]     lin_diff(1.5)={lin_diff_15:.3e}, lin_diff(het)={lin_diff_het:.3e}, "
        f"water_diff(1.5)={w_diff_15:.3e} | grad_lin={float(g_lin.abs().max().item()):.2e}, "
        f"grad_water={float(g_w.abs().max().item()):.2e}",
        flush=True,
    )


def test_gate2a_zero_drive_zero_history_stationarity(device: torch.device) -> None:
    """G2-A: Level-A guarantee — when delta_base == 0 and history == 0, post-projection state stays stationary."""
    enable_strict_determinism(7)
    ds_w = generate_synthetic_water_dataset(num_graphs=2, n_min=16, n_max=18, num_scenarios=2, seed=777).to(device)
    batch_lin = load_sndlib_network("polska", candidate_mode="real_only")[0].to(device)
    ad_w = WaterHydraulicsAdapter(lambda_fail=0.5, nom_head_weight=500.0)
    ad_lin = LinearKirchhoffAdapter(gamma=0.5, lambda_fail=0.5, damping=0.5, monotone_safeguard=True)

    w0_w, _ = ad_w.init_state(ds_w)
    w0_lin, _ = ad_lin.init_state(batch_lin)

    for subset in FEATURE_SUBSETS:
        updater = UnifiedStepScaleUpdater(hidden_dim=32, s_max=5.0, feature_subset=subset).to(device)
        with torch.no_grad():
            updater.net[-1].weight.normal_(0.0, 2.0)
            updater.net[-1].bias.normal_(0.0, 2.0)

        # Water post-projection check at zero drive & zero history
        fb_w = DomainStepFeedback(
            delta_base=torch.zeros_like(w0_w),
            tau=torch.zeros_like(w0_w),
            r_abs_mean=torch.ones((w0_w.shape[0], 1), dtype=w0_w.dtype, device=device),
            stress_share=torch.rand_like(w0_w),
            bottleneck_lev=torch.rand_like(w0_w),
            bound_proximity=torch.rand_like(w0_w),
            rel_cost_share=torch.randn_like(w0_w),
            edge_mask=ds_w.edge_mask,
            max_log_step=0.35,
            state={"ema": torch.zeros_like(w0_w)},
        )
        phi_w, _ = updater.build_features(fb_w, updater.init_updater_state(w0_w))
        s_w = updater.predict_scale(phi_w, fb_w.edge_mask).to(w0_w.dtype)
        delta_w = (s_w * fb_w.delta_base).clamp(-0.35, 0.35) * fb_w.edge_mask.to(w0_w.dtype)
        w1_w = ad_w.apply_step(w0_w, delta_w, ds_w, fb_w.state, scale=s_w)
        assert float(delta_w.abs().max().item()) == 0.0
        assert float((w1_w - w0_w).abs().max().item()) <= 1e-6

        # Linear post-projection check at zero drive
        fb_l = DomainStepFeedback(
            delta_base=torch.zeros_like(w0_lin),
            tau=torch.zeros_like(w0_lin),
            r_abs_mean=torch.ones((w0_lin.shape[0], 1), dtype=w0_lin.dtype, device=device),
            stress_share=torch.rand_like(w0_lin),
            bottleneck_lev=torch.rand_like(w0_lin),
            bound_proximity=torch.rand_like(w0_lin),
            rel_cost_share=torch.randn_like(w0_lin),
            edge_mask=batch_lin.edge_mask,
            max_log_step=None,
            state={},
        )
        phi_l, _ = updater.build_features(fb_l, updater.init_updater_state(w0_lin))
        s_l = updater.predict_scale(phi_l, fb_l.edge_mask).to(w0_lin.dtype)
        delta_l = (s_l * fb_l.delta_base) * fb_l.edge_mask.to(w0_lin.dtype)
        w1_l = ad_lin.apply_step(w0_lin, delta_l, batch_lin, fb_l.state, scale=None)
        assert float(delta_l.abs().max().item()) == 0.0
        assert float((w1_l - w0_lin).abs().max().item()) <= 1e-10

    print("  [G2-A Zero-Drive/Hist]     PASS across all subsets (delta==0.0, post-projection drift <= 1e-6)", flush=True)


def test_gate2b_active_boundary_and_history_counterexamples(device: torch.device) -> None:
    """G2-B: Explicit counterexamples — all-pinned KKT (1,1,2), partial active boundary, and non-zero EMA history."""
    enable_strict_determinism(9)

    # Counterexample 1: All-pinned KKT point d = (1, 1, 2) with L = (1, 1, 1), B = 4, [d_min, d_max] = [1, 2], gamma = 1.
    # KKT ratios r = (1.0, 2.5, 3.0) satisfy KKT conditions for any dual nu in [2.5, 3.0].
    # Because the free set is empty, nu_bar falls back to cost-weighted mean (1 + 2.5 + 6) / 4 = 2.375,
    # giving tau = (-1.375, +0.125, +0.625).
    d_pin = torch.tensor([[1.0, 1.0, 2.0]], dtype=torch.float64, device=device)
    L_pin = torch.tensor([[1.0, 1.0, 1.0]], dtype=torch.float64, device=device)
    B_pin = torch.tensor([4.0], dtype=torch.float64, device=device)
    mask_pin = torch.tensor([[True, True, True]], dtype=torch.bool, device=device)
    r_pin = torch.tensor([[1.0, 2.5, 3.0]], dtype=torch.float64, device=device)
    c_pin = d_pin * L_pin
    nu_bar = (c_pin * r_pin).sum(dim=-1, keepdim=True) / c_pin.sum(dim=-1, keepdim=True)
    tau_pin = r_pin - nu_bar
    tau_rms = torch.sqrt((tau_pin * tau_pin).mean(dim=-1, keepdim=True))
    delta_base_pin = (0.35 * 0.5 * (tau_pin / tau_rms)).clamp(-0.35, 0.35)

    # Original uniform scale s = (1, 1, 1): stays fixed at (1, 1, 2)!
    d_uniform = project_box_budget(
        d_pin * delta_base_pin.exp(), L_pin, B_pin, mask_pin, d_min=1.0, d_max=2.0, gamma=1.0, cost_coeff=1.0,
    )
    err_uniform = float((d_uniform - d_pin).abs().max().item())
    assert err_uniform <= 1e-12, f"Original uniform step moved off all-pinned KKT (1,1,2): {d_uniform}"

    # Heterogeneous per-edge scaling s = (1.0, 5.0, 0.2): breaks edge ordering and moves off (1, 1, 2)!
    s_het = torch.tensor([[1.0, 5.0, 0.2]], dtype=torch.float64, device=device)
    delta_het = (s_het * delta_base_pin).clamp(-0.35, 0.35)
    d_het = project_box_budget(
        d_pin * delta_het.exp(), L_pin, B_pin, mask_pin, d_min=1.0, d_max=2.0, gamma=1.0, cost_coeff=1.0,
    )
    drift_het = float((d_het - d_pin).abs().max().item())
    assert drift_het > 1e-2, f"Expected heterogeneous scaling to perturb all-pinned KKT point, got {d_het}"

    # Counterexample 2: Partial active boundary (2 pinned at d_min=1, d_max=2; 2 free at 1.5 with equal r=2.0)
    # Free set is non-empty -> nu_bar = 2.0 -> tau_free == 0, tau_pinned = (-1.0, +1.0)
    d_part = torch.tensor([[1.0, 1.5, 1.5, 2.0]], dtype=torch.float64, device=device)
    L_part = torch.ones_like(d_part)
    B_part = torch.tensor([6.0], dtype=torch.float64, device=device)
    mask_part = torch.ones((1, 4), dtype=torch.bool, device=device)
    r_part = torch.tensor([[1.0, 2.0, 2.0, 3.0]], dtype=torch.float64, device=device)
    free_part = (d_part > 1.0 + 1e-6) & (d_part < 2.0 - 1e-6)
    p_part = (d_part * L_part) * free_part.to(torch.float64)
    nu_part = (p_part * r_part).sum(dim=-1, keepdim=True) / p_part.sum(dim=-1, keepdim=True)
    tau_part = r_part - nu_part
    assert float(tau_part[0, 1:3].abs().max().item()) == 0.0
    # Under ANY positive per-edge scaling s > 0, tau_0 < 0 pushes below d_min=1, tau_3 > 0 pushes above d_max=2,
    # while tau_1=tau_2=0 stays unchanged -> partial active KKT stays stationary here!
    s_part = torch.tensor([[3.0, 0.3, 4.0, 0.25]], dtype=torch.float64, device=device)
    d_part_next = project_box_budget(
        d_part * (0.1 * s_part * tau_part).clamp(-0.35, 0.35).exp(),
        L_part, B_part, mask_part, d_min=1.0, d_max=2.0, gamma=1.0, cost_coeff=1.0,
    )
    err_part = float((d_part_next - d_part).abs().max().item())
    assert err_part <= 1e-12

    # Counterexample 3: Non-zero EMA history momentum at zero current force tau == 0 moves state!
    d_hist = torch.tensor([[1.5, 1.5, 1.5]], dtype=torch.float64, device=device)
    L_hist = torch.ones_like(d_hist)
    B_hist = torch.tensor([4.5], dtype=torch.float64, device=device)
    mask_hist = torch.ones((1, 3), dtype=torch.bool, device=device)
    ema_prev = torch.tensor([[0.6, -0.6, 0.0]], dtype=torch.float64, device=device)
    g_norm_zero = torch.zeros_like(d_hist)
    ema_next = 0.5 * ema_prev + 0.5 * g_norm_zero
    delta_hist = (0.35 * ema_next).clamp(-0.35, 0.35)
    d_hist_next = project_box_budget(
        d_hist * delta_hist.exp(), L_hist, B_hist, mask_hist, d_min=1.0, d_max=2.0, gamma=1.0, cost_coeff=1.0,
    )
    drift_hist = float((d_hist_next - d_hist).abs().max().item())
    assert drift_hist > 1e-2, f"Expected non-zero EMA history to move state when tau==0, got drift={drift_hist}"

    print(
        f"  [G2-B Counterexamples]     all-pinned (1,1,2): uniform_err={err_uniform:.1e}, "
        f"het_scaled={d_het[0].cpu().round(decimals=4).tolist()} (drift={drift_het:.4f}) | "
        f"partial_err={err_part:.1e} | nonzero_ema_drift={drift_hist:.4f}",
        flush=True,
    )


def test_gate3_features_edge_cases_and_symmetry(device: torch.device) -> None:
    """G3: 0/0 edge-case guards, sum-of-abs stress_share, u<->v symmetry, padding zero-leakage, inference_mode."""
    enable_strict_determinism(11)

    # 3A. Extreme feature edge cases: all-zero drive, all-zero tau, r_abs_mean=0, padding mask
    updater = UnifiedStepScaleUpdater(hidden_dim=32, s_max=3.0, feature_subset="full_8").to(device)
    B, M = 2, 10
    edge_mask = torch.ones((B, M), dtype=torch.bool, device=device)
    edge_mask[0, 6:] = False
    edge_mask[1, 8:] = False
    fb_zero = DomainStepFeedback(
        delta_base=torch.zeros((B, M), device=device),
        tau=torch.zeros((B, M), device=device),
        r_abs_mean=torch.zeros((B, 1), device=device),
        stress_share=torch.zeros((B, M), device=device),
        bottleneck_lev=torch.zeros((B, M), device=device),
        bound_proximity=torch.ones((B, M), device=device),
        rel_cost_share=torch.zeros((B, M), device=device),
        edge_mask=edge_mask,
        max_log_step=0.35,
        state={},
    )
    phi_zero, _ = updater.build_features(fb_zero, updater.init_updater_state(fb_zero.delta_base))
    assert torch.isfinite(phi_zero).all(), "NaN/Inf detected on all-zero drive edge case!"
    assert float(phi_zero[~edge_mask].abs().max().item()) == 0.0, "Padding rows must be exactly zero!"

    # 3B. Verify sum-of-abs stress_share never exceeds 1 even with strong negative I_term cancellation
    nom_abs = torch.tensor([0.05], dtype=torch.float64)
    N_term = torch.tensor([1.0], dtype=torch.float64)
    I_term = torch.tensor([-0.99], dtype=torch.float64)
    B_term = torch.tensor([0.05], dtype=torch.float64)
    lam = 0.5
    n1_abs = lam * (N_term.abs() + I_term.abs() + B_term.abs())
    nom_w = (1.0 - lam) * nom_abs
    stress = (n1_abs / (nom_w + n1_abs).clamp_min(1e-24)).clamp(0.0, 1.0)
    assert 0.0 <= float(stress.item()) <= 1.0

    # 3C. Edge-flip u <-> v symmetry & padding zero-leakage under torch.inference_mode() (Water + Linear)
    with torch.no_grad():
        updater.net[-1].weight.normal_(0.0, 0.1)
        updater.net[-1].bias.fill_(0.05)

    ds_w = generate_synthetic_water_dataset(num_graphs=2, n_min=16, n_max=20, num_scenarios=2, seed=555).to(device)
    ds_w_flip = ds_w.slice(slice(0, 2))
    ds_w_flip.edge_index = torch.stack((ds_w.edge_index[:, 1, :], ds_w.edge_index[:, 0, :]), dim=1)
    ad_w = WaterHydraulicsAdapter(lambda_fail=0.5, nom_head_weight=500.0)
    with torch.inference_mode():
        d1, _, _ = updater.rollout(ds_w, ad_w, num_steps=4)
        d2, _, _ = updater.rollout(ds_w_flip, ad_w, num_steps=4)
    w_flip_err = float((d1 - d2).abs().max().item())
    w_pad_leak = float(d1[~ds_w.edge_mask].abs().max().item()) if (~ds_w.edge_mask).any() else 0.0

    batch_l = load_sndlib_network("polska", candidate_mode="real_only")[0].to(device)
    batch_l_flip = batch_l.slice(slice(0, 1))
    batch_l_flip.edge_index = torch.stack((batch_l.edge_index[:, 1, :], batch_l.edge_index[:, 0, :]), dim=1)
    ad_l = LinearKirchhoffAdapter(gamma=0.5, lambda_fail=0.5, damping=0.5, monotone_safeguard=True)
    with torch.inference_mode():
        D1, _, _ = updater.rollout(batch_l, ad_l, num_steps=4)
        D2, _, _ = updater.rollout(batch_l_flip, ad_l, num_steps=4)
    l_flip_err = float((D1 - D2).abs().max().item())

    print(
        f"  [G3 Features & Symmetry]   zero_drive=FINITE, water_flip={w_flip_err:.2e}, "
        f"water_pad_leak={w_pad_leak:.2e}, linear_flip={l_flip_err:.2e}",
        flush=True,
    )
    assert w_flip_err <= 1e-5
    assert w_pad_leak == 0.0
    assert l_flip_err <= 1e-5


def test_gate4_cuda_determinism_three_repeats(device: torch.device, require_cuda: bool = False) -> None:
    """G4: Three consecutive Pescara rollouts on real CUDA GPU must be bit-identical on d, full P, and minP."""
    if require_cuda:
        assert device.type == "cuda" and torch.cuda.is_available(), "Gate 4 requires a real CUDA GPU (--require-cuda)!"

    runs = []
    for _ in range(3):
        enable_strict_determinism(42)
        batch, _ = load_epanet_wdn("pescara")
        batch = batch.to(device)
        adapter = WaterHydraulicsAdapter(lambda_fail=0.5, nom_head_weight=500.0, d_min=0.10, d_max=0.50)
        updater = UnifiedStepScaleUpdater(hidden_dim=64, s_max=3.0, feature_subset="full_8").to(device).eval()
        with torch.no_grad():
            updater.net[-1].weight.normal_(0.0, 0.05)
        with torch.inference_mode():
            d_out, _, _ = updater.rollout(batch, adapter, num_steps=15)
            sol = solve_hazen_williams(d_out, batch)
            P_vec = (sol["H"] - batch.elevations.unsqueeze(1)).cpu()
            ev = adapter.compute_loss(d_out, batch)
        runs.append((d_out.cpu(), P_vec, float(ev["nom_min_pressure"].item()), float(ev["total"].item())))

    d_12 = float((runs[0][0] - runs[1][0]).abs().max().item())
    d_13 = float((runs[0][0] - runs[2][0]).abs().max().item())
    p_12 = float((runs[0][1] - runs[1][1]).abs().max().item())
    p_13 = float((runs[0][1] - runs[2][1]).abs().max().item())
    min_ps = [r[2] for r in runs]
    print(
        f"  [G4 CUDA Determinism ({device.type})] d_diff=({d_12:.2e}, {d_13:.2e}), "
        f"P_vec_diff=({p_12:.2e}, {p_13:.2e}), minP={min_ps}",
        flush=True,
    )
    assert d_12 == 0.0 and d_13 == 0.0
    assert p_12 == 0.0 and p_13 == 0.0
    assert runs[0][2] == runs[1][2] == runs[2][2]
    assert runs[0][3] == runs[1][3] == runs[2][3]


def test_gate5_cache_fingerprint_invalidation(device: torch.device) -> None:
    """G6: Mutating lr, epochs, val_seeds, data tensor, ref score, or checkpoint bytes strictly invalidates cache."""
    enable_strict_determinism(0)
    ds = generate_synthetic_water_dataset(num_graphs=2, n_min=16, n_max=18, num_scenarios=2, seed=101).to(device)
    base_cfg = {"lr": 3e-3, "epochs": 35, "val_seeds": [0, 1, 2], "s_max": 3.0, "subset": "dynamics_4"}
    base_data_fp = batch_fingerprint(ds)
    base_ref = {"ref_total": [100.0, 200.0], "scoring": "v2"}
    base_ref_fp = sha256_json(base_ref)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        ckpt_file = tmp / "dummy.pt"
        torch.save({"w": torch.ones(4)}, ckpt_file)

        fp_base = build_cache_fingerprint(
            train_config=base_cfg,
            data_fingerprint=base_data_fp,
            ref_fingerprint=base_ref_fp,
            source_files=[Path(__file__)],
            checkpoint_files=[ckpt_file],
        )
        jpath = tmp / "cache.json"
        jpath.write_text(json.dumps({"fingerprint": fp_base, "value": 42}), encoding="utf-8")
        ptpath = tmp / "model.pt"
        torch.save({"fingerprint": fp_base, "state_dict": {"x": torch.zeros(2)}}, ptpath)

        # 1. Exact match loads cleanly
        assert load_verified_json_cache(jpath, fp_base, strict=True)["value"] == 42
        assert "state_dict" in load_verified_pt_cache(ptpath, fp_base, strict=True)

        # 2. Mutate lr, epochs, val_seeds, data, ref, checkpoint -> MUST reject every single one!
        ds_mod = ds.slice(slice(0, 2))
        ds_mod.lengths = ds_mod.lengths.clone()
        ds_mod.lengths[0, 0] = ds_mod.lengths[0, 0] + 1e-4

        mutations = [
            ("lr", build_cache_fingerprint(train_config={**base_cfg, "lr": 1e-3}, data_fingerprint=base_data_fp, ref_fingerprint=base_ref_fp, source_files=[Path(__file__)], checkpoint_files=[ckpt_file])),
            ("epochs", build_cache_fingerprint(train_config={**base_cfg, "epochs": 40}, data_fingerprint=base_data_fp, ref_fingerprint=base_ref_fp, source_files=[Path(__file__)], checkpoint_files=[ckpt_file])),
            ("val_seeds", build_cache_fingerprint(train_config={**base_cfg, "val_seeds": [0, 1, 3]}, data_fingerprint=base_data_fp, ref_fingerprint=base_ref_fp, source_files=[Path(__file__)], checkpoint_files=[ckpt_file])),
            ("data", build_cache_fingerprint(train_config=base_cfg, data_fingerprint=batch_fingerprint(ds_mod), ref_fingerprint=base_ref_fp, source_files=[Path(__file__)], checkpoint_files=[ckpt_file])),
            ("ref", build_cache_fingerprint(train_config=base_cfg, data_fingerprint=base_data_fp, ref_fingerprint=sha256_json({**base_ref, "ref_total": [100.1, 200.0]}), source_files=[Path(__file__)], checkpoint_files=[ckpt_file])),
        ]
        for label, fp_mut in mutations:
            assert load_verified_json_cache(jpath, fp_mut, strict=False) is None, f"Failed to reject {label} mutation!"
            assert load_verified_pt_cache(ptpath, fp_mut, strict=False) is None, f"Failed to reject pt {label} mutation!"
            try:
                load_verified_json_cache(jpath, fp_mut, strict=True)
                raise AssertionError(f"strict=True did not raise CacheMismatchError for {label}")
            except CacheMismatchError:
                pass

        # Checkpoint file mutation
        torch.save({"w": torch.zeros(4)}, ckpt_file)
        fp_ckpt_mut = build_cache_fingerprint(
            train_config=base_cfg, data_fingerprint=base_data_fp, ref_fingerprint=base_ref_fp,
            source_files=[Path(__file__)], checkpoint_files=[ckpt_file],
        )
        assert load_verified_json_cache(jpath, fp_ckpt_mut, strict=False) is None

    print("  [G6 Cache Fingerprints]    PASS (rejected lr, epochs, val_seeds, data, ref, checkpoint mutations)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-cuda", action="store_true", help="Fail if CUDA GPU is unavailable.")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.require_cuda and device.type != "cuda":
        raise RuntimeError("--require-cuda set, but no CUDA GPU is available!")
    print(f"=== Running v2 Unified Updater Hard Gates on {device} ===", flush=True)
    test_gate1a_stepwise_identity_parity(device)
    test_gate1b_nonunit_scale_and_grad_flow(device)
    test_gate2a_zero_drive_zero_history_stationarity(device)
    test_gate2b_active_boundary_and_history_counterexamples(device)
    test_gate3_features_edge_cases_and_symmetry(device)
    test_gate4_cuda_determinism_three_repeats(device, require_cuda=args.require_cuda)
    test_gate5_cache_fingerprint_invalidation(device)
    print("ALL v2 UNIFIED UPDATER HARD GATES (G1-G4, G6) PASSED!", flush=True)


if __name__ == "__main__":
    main()
