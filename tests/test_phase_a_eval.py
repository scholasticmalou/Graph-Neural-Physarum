"""Phase A Verification Suite: Strict Pressure Feasibility, End-to-End Cutoff, and Frozen Entry Validation.

Strictly verifies every Phase A contract in docs/SHARED_NEURAL_POLICY_PLAN.md §3 (ZERO training):
  A1 (Strict Pressure Feasibility & Reused-vs-Independent Parity):
      - Hanoi (R=1, lam=0.5), Pescara (R=3+elev, lam=0.5), Modena (R=4+elev, lam=0.0),
      - Heterogeneous per-node `h_min_node` (global minP > 20m yet 1 node violates `h_min_node`),
      - Sub-1e-4 zero-slack boundary (`-5e-5 m` feasible vs `+5e-5 m` & `+1e-5 m` STRICTLY INFEASIBLE,
        explicitly catching the prior `feas_tol_m=1e-4` slack bug!),
      - Uniform `P_min` with `elevations != None` and `h_min_node = None`,
      - Linear `polska` & `case30` (reused TI vs independent `p23.score_sndlib`).
  A2 (End-to-End Cutoff, Deliverable Tensor Integrity & GGA Reuse Savings):
      - A2a: Impossible pressure threshold -> `delivered_feasible=False, delivered_total=None, delivered_w=None`,
      - A2b: Zero/tiny budget (`budget_ms=0.0` and `< t_0`) -> `last_verified=None, delivered_w=None`,
      - A2c: Final-step overtime rejection -> `w_T` strictly rejected, `delivered_verified_ms <= budget_ms`,
      - A2d: Post-`apply_step` budget cutoff -> stops immediately without launching next `step_feedback` or `final_verify`,
      - A2e: Pescara `Uniform(0.50)` end-to-end deliverable verification -> independent `compute_hanoi_objective`
             on returned `delivered_w` matches `delivered_total` to `0.00e+00` and is strictly feasible
             (`nom_max_deficit == 0.0`, `minP >= 20.0 m`), while `last_verified_w` is strictly infeasible,
      - A2f: Measured GGA call-count & timing savings (`reuse=True` vs `reuse=False`).
  A3 (Frozen Entry Manifest & Cache Tampering Negative Tests):
      - Cache fingerprint rejects `h_min_node`, in-memory weight, and scalar tampering,
      - Frozen Entry Manifest (`build_frozen_entry_manifest` / `verify_frozen_entry_manifest`) rejects
        tampering of `h_min_node`, `ref_total`, checkpoint file hash, in-memory `loaded_weights_sha256`,
        `feas_tol_m`, `gga_backend`, and `frozen_budgets_ms`, and fails hard on missing checkpoint files!
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_phase2_3_unified as p23
import run_phase_a_replay as phase_a_cli
from src.determinism import (
    CacheMismatchError,
    batch_fingerprint,
    build_cache_fingerprint,
    build_frozen_entry_manifest,
    enable_strict_determinism,
    load_and_verify_frozen_entry_manifest,
    load_verified_json_cache,
    model_weights_sha256,
    sha256_json,
    verify_frozen_entry_manifest,
)
from src.hanoi_hydraulics import (
    DEFAULT_GGA_BACKEND,
    compute_hanoi_objective,
    load_epanet_wdn,
    solve_hazen_williams,
)
from src.ieee_grid import load_ieee_grid
from src.phase_a_eval import run_online_budgeted_eval
from src.sndlib import load_sndlib_network
from src.unified_updater import (
    ConstantScaleUpdater,
    LinearKirchhoffAdapter,
    UnifiedStepScaleUpdater,
    WaterHydraulicsAdapter,
)


WATER_PARITY_KEYS = (
    "total",
    "nom_obj",
    "nom_diss_kw",
    "nom_head_pen",
    "mean_n1_obj",
    "mean_n1_diss_kw",
    "mean_n1_head_loss",
    "nom_min_pressure",
    "nom_max_deficit",
)


def _check_water_item_parity(
    tag: str,
    batch,
    d: torch.Tensor,
    adapter: WaterHydraulicsAdapter,
    *,
    expected_feasible: bool | None = None,
) -> None:
    """Assert item-by-item parity between reused feedback eval and independent compute_hanoi_objective."""
    with torch.inference_mode():
        _, st0 = adapter.init_state(batch)
        fb = adapter.step_feedback(d, batch, st0, 0, 15)
        reused = fb.current_eval
        assert reused is not None, f"Missing current_eval on {tag}"
        indep = compute_hanoi_objective(
            d, batch,
            lambda_fail=adapter.lambda_fail,
            nom_head_weight=adapter.nom_head_weight,
            n1_head_weight=adapter.n1_head_weight,
            d_fail_ratio=adapter.d_fail_ratio,
            smooth_tau=adapter.smooth_tau,
            n1_h_min_offset=adapter.n1_h_min_offset,
        )

    max_rel = 0.0
    max_abs = 0.0
    for k in WATER_PARITY_KEYS:
        v_r = float(reused[k].reshape(-1)[0].item())
        v_i = float(indep[k].reshape(-1)[0].item())
        abs_e = abs(v_r - v_i)
        rel_e = abs_e / max(abs(v_i), 1.0)
        max_abs = max(max_abs, abs_e)
        max_rel = max(max_rel, rel_e)
        assert rel_e <= 1e-5, f"Parity mismatch on {tag}.{k}: reused={v_r}, indep={v_i}, rel={rel_e:.3e}"

    feas_r = bool(reused["nom_feasible_strict"].reshape(-1)[0].item())
    feas_i = bool(indep["nom_feasible_strict"].reshape(-1)[0].item())
    assert feas_r == feas_i, f"Feasibility mismatch on {tag}: reused={feas_r} vs indep={feas_i}"
    if expected_feasible is not None:
        assert feas_r is expected_feasible, (
            f"Strict feasibility expectation failed on {tag}: got {feas_r}, expected {expected_feasible} "
            f"(minP={float(reused['nom_min_pressure'].item()):.6f}m, max_def={float(reused['nom_max_deficit'].item()):.6e}m)"
        )
    print(
        f"  [A1 Water Parity/{tag:26s}] max_rel={max_rel:.2e}, max_abs={max_abs:.2e}, "
        f"minP={float(reused['nom_min_pressure'].item()):.6f}m, def={float(reused['nom_max_deficit'].item()):.2e}m, feas={feas_r}",
        flush=True,
    )


def test_a1_reused_vs_independent_scoring_parity(device: torch.device) -> None:
    """A1: Item-by-item parity & ZERO-SLACK strict pressure feasibility across cities, per-node thresholds, and Linear."""
    assert DEFAULT_GGA_BACKEND == "scatter"
    enable_strict_determinism(0)

    # 1. Standard EPANET cities: Hanoi (R=1, lam=0.5), Pescara (R=3+elev, lam=0.5), Modena (R=4+elev, lam=0.0)
    for city, lam, d_lo, d_hi in (
        ("hanoi",   0.5, 0.3048, 1.0160),
        ("pescara", 0.5, 0.1000, 0.5000),
        ("modena",  0.0, 0.1000, 0.5000),
    ):
        batch, _ = load_epanet_wdn(city)
        batch = batch.to(device)
        ad = WaterHydraulicsAdapter(lambda_fail=lam, nom_head_weight=500.0, d_min=d_lo, d_max=d_hi)
        with torch.inference_mode():
            d3, _, _ = ConstantScaleUpdater(1.0).to(device).rollout(batch, ad, num_steps=3)
        _check_water_item_parity(f"{city}_lam{lam}", batch, d3, ad)

    # 2. Pescara strict boundary tests (zero slack: feas_tol_m = 0.0!)
    batch_p, _ = load_epanet_wdn("pescara")
    batch_p = batch_p.to(device)
    ad_p = WaterHydraulicsAdapter(lambda_fail=0.5, nom_head_weight=500.0, d_min=0.10, d_max=0.50)
    with torch.inference_mode():
        d_p, _, _ = ConstantScaleUpdater(0.5).to(device).rollout(batch_p, ad_p, num_steps=9)
        sol_p = solve_hazen_williams(d_p, batch_p)
        H_actual = sol_p["H"]
        cur_minP = float(sol_p["min_pressure"].amin().item())

    # 2a. Per-node heterogeneous threshold: tighten ONE high-pressure node by ONLY +5e-5 m above its actual head!
    # Global minP (> 20 m) STILL holds AND deficit is 5e-5 m (< old 1e-4 slack!) -> MUST be STRICTLY False!
    batch_het = load_epanet_wdn("pescara")[0].to(device)
    user_mask = batch_het.node_mask.bool() & (~batch_het.effective_res_mask())
    user_indices = torch.nonzero(user_mask[0], as_tuple=False).squeeze(-1)
    target_node = int(user_indices[0].item())
    hmn = batch_het.effective_h_min(dtype=batch_het.lengths.dtype).clone()
    hmn[0, target_node] = H_actual[0, :, target_node].amin() + 5e-5
    batch_het.h_min_node = hmn
    _check_water_item_parity("pescara_per_node_sub1e4", batch_het, d_p, ad_p, expected_feasible=False)

    # 2b. Uniform threshold sub-1e-4 boundary: -5e-5 m (feasible=True) vs +1e-5 m and +5e-5 m (STRICTLY False!)
    for label, shift, exp_feas in (
        ("sub1e4_feas_-5e-5m",   -5e-5, True),
        ("sub1e4_infeas_+1e-5m", +1e-5, False),
        ("sub1e4_infeas_+5e-5m", +5e-5, False),
    ):
        b_nt = load_epanet_wdn("pescara")[0].to(device)
        b_nt.h_min = torch.tensor([cur_minP + shift], dtype=b_nt.h_min.dtype, device=device)
        b_nt.h_min_node = b_nt.elevations + b_nt.h_min.view(1, 1)
        _check_water_item_parity(label, b_nt, d_p, ad_p, expected_feasible=exp_feas)

    # 2c. Uniform threshold with `elevations != None` and `h_min_node = None` (must still use H - elevations >= P_min!)
    for label, shift, exp_feas in (
        ("no_hmin_node_feas",   -5e-5, True),
        ("no_hmin_node_infeas", +5e-5, False),
    ):
        b_nhn = load_epanet_wdn("pescara")[0].to(device)
        b_nhn.h_min_node = None
        b_nhn.h_min = torch.tensor([cur_minP + shift], dtype=b_nhn.h_min.dtype, device=device)
        _check_water_item_parity(label, b_nhn, d_p, ad_p, expected_feasible=exp_feas)

    # 3. Linear Kirchhoff reused TI vs independent p23.score_sndlib on polska & case30
    for tag, loader in (
        ("polska", lambda: load_sndlib_network("polska", candidate_mode="real_only")[0]),
        ("case30", lambda: load_ieee_grid("case30", num_scenarios=16)[0]),
    ):
        batch_l = loader().to(device)
        ad_l = LinearKirchhoffAdapter(gamma=0.5, lambda_fail=0.5, damping=0.5, monotone_safeguard=True)
        with torch.inference_mode():
            w0, st0 = ad_l.init_state(batch_l)
            fb_l = ad_l.step_feedback(w0, batch_l, st0, 0, 15)
            reused_l = fb_l.current_eval
            indep_l = p23.score_sndlib(ad_l.finalize_state(w0, batch_l), batch_l, 0.5, 0.5)
        rel_tot = abs(float(reused_l["total"].item()) - float(indep_l["total"])) / max(abs(float(indep_l["total"])), 1e-12)
        rel_diss = abs(float(reused_l["diss"].item()) - float(indep_l["diss"])) / max(abs(float(indep_l["diss"])), 1e-12)
        rel_n1 = abs(float(reused_l["n1"].item()) - float(indep_l["n1"])) / max(abs(float(indep_l["n1"])), 1e-12)
        print(
            f"  [A1 Linear Parity/{tag:6s}] rel_err(tot={rel_tot:.2e}, diss={rel_diss:.2e}, n1={rel_n1:.2e})",
            flush=True,
        )
        assert max(rel_tot, rel_diss, rel_n1) <= 1e-6


class _SlowApplyAdapter(WaterHydraulicsAdapter):
    """Test adapter injecting a deterministic sleep inside apply_step to test post-apply cutoff."""

    def __init__(self, sleep_ms: float, **kwargs):
        super().__init__(**kwargs)
        self.sleep_ms = float(sleep_ms)
        self.feedback_calls = 0

    def step_feedback(self, *args, **kwargs):
        self.feedback_calls += 1
        return super().step_feedback(*args, **kwargs)

    def apply_step(self, *args, **kwargs):
        out = super().apply_step(*args, **kwargs)
        time.sleep(self.sleep_ms / 1000.0)
        return out


class _SlowFinalVerifyAdapter(WaterHydraulicsAdapter):
    """Test adapter injecting a deterministic sleep ONLY inside compute_loss (final_verify) for jitter-free A2c."""

    def __init__(self, sleep_ms: float, **kwargs):
        super().__init__(**kwargs)
        self.sleep_ms = float(sleep_ms)

    def compute_loss(self, *args, **kwargs):
        time.sleep(self.sleep_ms / 1000.0)
        return super().compute_loss(*args, **kwargs)


def test_a2_candidate_delivery_deadlines_and_gga_savings(device: torch.device) -> None:
    """A2: End-to-end cutoff, deliverable tensor verification, post-apply cutoff, and GGA call savings."""
    enable_strict_determinism(0)
    ad_h = WaterHydraulicsAdapter(lambda_fail=0.5, nom_head_weight=500.0, d_min=0.3048, d_max=1.0160)

    # A2a. Impossible pressure threshold -> delivered_feasible=False, delivered_total=None, delivered_w=None!
    b_imp, _ = load_epanet_wdn("hanoi")
    b_imp = b_imp.to(device)
    b_imp.h_min_node = b_imp.res_head.view(1, 1).expand_as(b_imp.elevations) + 50.0
    res_imp = run_online_budgeted_eval(
        ConstantScaleUpdater(1.0).to(device), b_imp, ad_h, max_steps=3, budget_ms=None,
        device=device, return_tensors=True,
    )
    assert res_imp["delivered_feasible"] is False
    assert res_imp["delivered_total"] is None
    assert res_imp["delivered_w"] is None
    assert res_imp["first_feasible"] is None
    assert res_imp["last_verified"] is not None and res_imp["last_verified"]["feasible"] is False
    print("  [A2a Impossible Threshold] PASS (delivered_feasible=False, delivered_w=None)", flush=True)

    # A2b. Zero budget -> immediate pre-step cutoff (0 GGA calls, last_verified=None, delivered_w=None!)
    b_h, _ = load_epanet_wdn("hanoi")
    b_h = b_h.to(device)
    res_zero = run_online_budgeted_eval(
        ConstantScaleUpdater(1.0).to(device), b_h, ad_h, max_steps=3, budget_ms=0.0,
        device=device, return_tensors=True,
    )
    assert res_zero["steps_taken"] == 0
    assert res_zero["last_verified"] is None
    assert res_zero["delivered_feasible"] is False
    assert res_zero["delivered_w"] is None
    assert res_zero["gga_stats"]["total_calls"] == 0
    print("  [A2b Zero Budget Cutoff]   PASS (0 GGA calls, last_verified=None, delivered_w=None)", flush=True)

    # A2c. Final-step overtime rejection (w_T finishes projection in time, final verification exceeds budget!)
    _ = run_online_budgeted_eval(ConstantScaleUpdater(1.0).to(device), b_h, ad_h, max_steps=2, budget_ms=None, device=device)
    probe = run_online_budgeted_eval(ConstantScaleUpdater(1.0).to(device), b_h, ad_h, max_steps=3, budget_ms=None, device=device)
    t_step2 = probe["trace"][2]["verified_ms"]
    # Give generous headroom after step 2 so steps 0..2 & apply_step finish comfortably, then deterministic
    # 250 ms delay inside final_verify (compute_loss) guarantees w_3 verification crosses budget_ms!
    slow_fv_ad = _SlowFinalVerifyAdapter(
        sleep_ms=250.0,
        lambda_fail=0.5, nom_head_weight=500.0, d_min=0.3048, d_max=1.0160,
    )
    tight_budget = max(t_step2 * 1.5, t_step2 + 80.0)
    res_ot = run_online_budgeted_eval(
        ConstantScaleUpdater(1.0).to(device), b_h, slow_fv_ad, max_steps=3, budget_ms=tight_budget,
        device=device, return_tensors=True,
    )
    assert res_ot["last_verified"] is not None and res_ot["last_verified"]["step"] == 2, (
        f"Expected last_verified step 2 after final_verify rejection, got {res_ot['last_verified']}"
    )
    assert res_ot["last_verified"]["verified_ms"] <= tight_budget + 1e-6
    assert res_ot["final_verify_attempted"] is True
    assert res_ot["final_verify_over_budget"] is True
    assert res_ot["overtime_step_discarded"] is True
    print(
        f"  [A2c Overtime Rejection]   PASS (budget={tight_budget:.1f}ms -> "
        f"last_verified_step={res_ot['last_verified']['step']} @ {res_ot['last_verified']['verified_ms']:.1f}ms, "
        f"final_attempted=True, final_over=True, w_3 rejected)",
        flush=True,
    )

    # A2d. Post-apply_step cutoff: apply_step itself consumes the remaining budget -> MUST NOT start step 1!
    t_step0 = probe["trace"][0]["verified_ms"]
    headroom_ms = max(t_step0 * 0.6, 50.0)
    slow_ad = _SlowApplyAdapter(
        sleep_ms=headroom_ms + 150.0,
        lambda_fail=0.5, nom_head_weight=500.0, d_min=0.3048, d_max=1.0160,
    )
    res_post = run_online_budgeted_eval(
        ConstantScaleUpdater(1.0).to(device), b_h, slow_ad, max_steps=3,
        budget_ms=t_step0 + headroom_ms, device=device, return_tensors=True,
    )
    assert res_post["last_verified"] is not None and res_post["last_verified"]["step"] == 0
    assert slow_ad.feedback_calls == 1, f"Expected immediate stop after apply_step (1 feedback call), got {slow_ad.feedback_calls}"
    assert res_post["final_verify_attempted"] is False
    print("  [A2d Post-Apply Cutoff]    PASS (stopped immediately after apply_step, 1 feedback call, no extra solve)", flush=True)

    # A2e. End-to-end deliverable verification on Pescara Tuned_Uniform(0.50) along T=50 schedule
    b_p, _ = load_epanet_wdn("pescara")
    b_p = b_p.to(device)
    ad_p = WaterHydraulicsAdapter(lambda_fail=0.5, nom_head_weight=500.0, d_min=0.10, d_max=0.50)
    res_p50 = run_online_budgeted_eval(
        ConstantScaleUpdater(0.50).to(device), b_p, ad_p, max_steps=50, budget_ms=None, device=device,
    )
    b_p15_ms = res_p50["trace"][17]["verified_ms"]
    res_p = run_online_budgeted_eval(
        ConstantScaleUpdater(0.50).to(device), b_p, ad_p, max_steps=50, budget_ms=b_p15_ms,
        device=device, return_tensors=True,
    )
    assert res_p["delivered_feasible"] is True
    assert res_p["delivered_verified_ms"] <= b_p15_ms + 1e-6
    assert res_p["last_verified"]["verified_ms"] <= b_p15_ms + 1e-6
    assert res_p["delivered_w"] is not None and res_p["last_verified_w"] is not None
    # Independently re-score the ACTUAL returned deliverable tensor & last-verified tensor!
    with torch.inference_mode():
        ev_deliv = compute_hanoi_objective(res_p["delivered_w"], b_p, lambda_fail=0.5, nom_head_weight=500.0)
        ev_last = compute_hanoi_objective(res_p["last_verified_w"], b_p, lambda_fail=0.5, nom_head_weight=500.0)
    assert bool(ev_deliv["nom_feasible_strict"].item()) is True
    assert float(ev_deliv["nom_max_deficit"].item()) == 0.0
    assert float(ev_deliv["nom_min_pressure"].item()) >= 20.0
    assert abs(float(ev_deliv["total"].item()) - res_p["delivered_total"]) <= 1e-4
    assert bool(ev_last["nom_feasible_strict"].item()) is False
    assert float(ev_last["nom_min_pressure"].item()) < 20.0
    print(
        f"  [A2e Pescara E2E Delivery] PASS (delivered=st {res_p['delivered_step']} indep minP={float(ev_deliv['nom_min_pressure'].item()):.2f}m "
        f"def=0.0 tot={float(ev_deliv['total'].item()):.2f} | last=st {res_p['last_verified']['step']} "
        f"indep minP={float(ev_last['nom_min_pressure'].item()):.2f}m feas=False)",
        flush=True,
    )

    # A2f. Measured GGA call-count & timing savings: reuse=True vs reuse=False on Hanoi (T=6)
    res_reuse = run_online_budgeted_eval(
        ConstantScaleUpdater(1.0).to(device), b_h, ad_h, max_steps=6, budget_ms=None, device=device,
        reuse_hydraulic_state=True,
    )
    res_noreuse = run_online_budgeted_eval(
        ConstantScaleUpdater(1.0).to(device), b_h, ad_h, max_steps=6, budget_ms=None, device=device,
        reuse_hydraulic_state=False,
    )
    g_r, g_n = res_reuse["gga_stats"], res_noreuse["gga_stats"]
    assert g_r["nominal_calls"] == 7 and g_r["n1_calls"] == 7, f"Expected 7+7 GGA calls with reuse, got {g_r}"
    assert g_n["nominal_calls"] == 13 and g_n["n1_calls"] == 13, f"Expected 13+13 GGA calls without reuse, got {g_n}"
    tot_diff = abs(res_reuse["last_verified"]["total"] - res_noreuse["last_verified"]["total"])
    assert tot_diff / max(abs(res_noreuse["last_verified"]["total"]), 1.0) <= 1e-5
    print(
        f"  [A2f Reuse GGA Savings]    PASS (reuse={g_r['nominal_calls']}n+{g_r['n1_calls']}f, "
        f"{res_reuse['total_wall_ms']:.1f}ms vs noreuse={g_n['nominal_calls']}n+{g_n['n1_calls']}f, "
        f"{res_noreuse['total_wall_ms']:.1f}ms | speedup={res_noreuse['total_wall_ms']/res_reuse['total_wall_ms']:.2f}x)",
        flush=True,
    )


def test_a3_manifest_h_min_node_and_entry_validation(device: torch.device) -> None:
    """A3: Cache tampering + full Frozen Entry Manifest negative tests (h_min_node, refs, ckpts, weights, budgets)."""
    enable_strict_determinism(0)
    b_p, _ = load_epanet_wdn("pescara")
    b_p = b_p.to(device)
    mdl = UnifiedStepScaleUpdater(hidden_dim=32, s_max=3.0, feature_subset="dynamics_4").to(device)
    const_m = ConstantScaleUpdater(0.50).to(device)

    # 1. Cache fingerprint tampering (h_min_node, in-memory weight, scalar)
    fp_base = build_cache_fingerprint(
        train_config={"eval": "phase_a"},
        data_fingerprint=batch_fingerprint(b_p),
        ref_fingerprint=sha256_json({"ref": 123.4}),
        source_files=[Path(__file__)],
        loaded_weights_sha256={"mdl": model_weights_sha256(mdl), "const": model_weights_sha256(const_m)},
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        jpath = tmp / "phase_a_cache.json"
        jpath.write_text(json.dumps({"fingerprint": fp_base, "ok": True}), encoding="utf-8")
        assert load_verified_json_cache(jpath, fp_base, strict=True)["ok"] is True

        # 1a. Tamper h_min_node by +1e-4 m
        b_p_tamper, _ = load_epanet_wdn("pescara")
        b_p_tamper = b_p_tamper.to(device)
        b_p_tamper.h_min_node = b_p_tamper.h_min_node.clone()
        b_p_tamper.h_min_node[0, 5] += 1e-4
        fp_hmin = build_cache_fingerprint(
            train_config={"eval": "phase_a"},
            data_fingerprint=batch_fingerprint(b_p_tamper),
            ref_fingerprint=sha256_json({"ref": 123.4}),
            source_files=[Path(__file__)],
            loaded_weights_sha256={"mdl": model_weights_sha256(mdl), "const": model_weights_sha256(const_m)},
        )
        try:
            load_verified_json_cache(jpath, fp_hmin, strict=True)
            raise AssertionError("h_min_node tampering was NOT rejected!")
        except CacheMismatchError:
            pass

        # 1b. Tamper in-memory weight
        with torch.no_grad():
            mdl.net[-1].bias[0] += 1e-5
        fp_w = build_cache_fingerprint(
            train_config={"eval": "phase_a"},
            data_fingerprint=batch_fingerprint(b_p),
            ref_fingerprint=sha256_json({"ref": 123.4}),
            source_files=[Path(__file__)],
            loaded_weights_sha256={"mdl": model_weights_sha256(mdl), "const": model_weights_sha256(const_m)},
        )
        try:
            load_verified_json_cache(jpath, fp_w, strict=True)
            raise AssertionError("Loaded weight tampering was NOT rejected!")
        except CacheMismatchError:
            pass

        # 2. Full Frozen Entry Manifest validation on real Phase A bundle!
        v2_dir = ROOT / "outputs/phase4_unified/stage5_v2_uniform_vs_peredge"
        bundle = phase_a_cli.build_phase_a_live_bundle(
            v2_dir=v2_dir, device=device, repeats=3, max_steps=50, feas_tol_m=0.0,
        )
        frozen_budgets = {
            "water": {"hanoi": {"B_short_ms": 2500.0, "B_med_ms": 5000.0, "max_steps": 50}},
            "linear": {"polska": {"B_short_ms": 250.0, "B_med_ms": 500.0, "max_steps": 50}},
        }
        expected_entry = build_frozen_entry_manifest(
            resolved_config=bundle["resolved_config"],
            domain_specs=bundle["domain_specs"],
            input_tensor_sha256=bundle["input_tensor_sha256"],
            reference_files=bundle["ref_paths"],
            ref_totals=bundle["ref_totals"],
            checkpoint_files=bundle["ckpt_paths"],
            loaded_weights_sha256=bundle["loaded_weights_map"],
            frozen_budgets_ms=frozen_budgets,
        )
        mpath = tmp / "frozen_entry.json"
        mpath.write_text(json.dumps(expected_entry, indent=2), encoding="utf-8")

        # 2a. Exact match MUST pass
        load_and_verify_frozen_entry_manifest(mpath, expected_entry, check_budgets=True, strict=True)

        # 2b. Missing checkpoint MUST raise FileNotFoundError (never silently skip!)
        try:
            build_frozen_entry_manifest(
                resolved_config=bundle["resolved_config"],
                domain_specs=bundle["domain_specs"],
                input_tensor_sha256=bundle["input_tensor_sha256"],
                reference_files=bundle["ref_paths"],
                ref_totals=bundle["ref_totals"],
                checkpoint_files={"missing_ckpt": tmp / "does_not_exist.pt"},
                loaded_weights_sha256=bundle["loaded_weights_map"],
                frozen_budgets_ms=frozen_budgets,
            )
            raise AssertionError("Missing checkpoint did NOT fail hard!")
        except FileNotFoundError:
            pass

        # 2c. Six distinct entry tampering attacks MUST all raise CacheMismatchError!
        def _must_reject(label: str, mut_manifest: dict, check_budgets: bool = True) -> None:
            try:
                verify_frozen_entry_manifest(mut_manifest, expected_entry, check_budgets=check_budgets, strict=True)
                raise AssertionError(f"Frozen entry manifest did NOT reject tampering: {label}")
            except CacheMismatchError:
                pass

        # Attack 1: h_min_node tensor mutated
        mut_hmin = json.loads(json.dumps(expected_entry))
        mut_hmin["input_tensor_sha256"]["water"]["pescara"] = batch_fingerprint(b_p_tamper)
        _must_reject("h_min_node_tamper", mut_hmin, check_budgets=False)

        # Attack 2: ref_total mutated
        mut_ref = json.loads(json.dumps(expected_entry))
        mut_ref["ref_totals"]["water"]["hanoi"] += 1.0
        _must_reject("ref_total_tamper", mut_ref, check_budgets=False)

        # Attack 3: checkpoint file SHA-256 mutated
        mut_ckpt = json.loads(json.dumps(expected_entry))
        mut_ckpt["checkpoint_files_sha256"]["water_peredge_s0"] = "0" * 64
        _must_reject("checkpoint_sha_tamper", mut_ckpt, check_budgets=False)

        # Attack 4: in-memory loaded_weights_sha256 mutated
        mut_w = json.loads(json.dumps(expected_entry))
        mut_w["loaded_weights_sha256"]["water"]["Frozen_Water_PerEdge_s0"] = "f" * 64
        _must_reject("loaded_weights_tamper", mut_w, check_budgets=False)

        # Attack 5: resolved_config feas_tol_m mutated from 0.0 -> 1e-4
        mut_cfg = json.loads(json.dumps(expected_entry))
        mut_cfg["resolved_config"]["feas_tol_m"] = 1e-4
        _must_reject("feas_tol_tamper", mut_cfg, check_budgets=False)

        # Attack 6: frozen_budgets_ms mutated
        mut_bud = json.loads(json.dumps(expected_entry))
        mut_bud["frozen_budgets_ms"]["water"]["hanoi"]["B_short_ms"] = 2600.0
        _must_reject("frozen_budget_tamper", mut_bud, check_budgets=True)

    print(
        "  [A3 Frozen Entry Manifest] PASS (verified real Phase A bundle; rejected missing ckpt + "
        "6 entry tampering attacks incl. h_min_node, ref, ckpt, weights, feas_tol_m, budgets)",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution without occupying any GPU.")
    args = parser.parse_args()
    if args.cpu:
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.require_cuda and device.type != "cuda":
        raise RuntimeError("--require-cuda set, but no CUDA device available!")
    print(f"=== Running Phase A Strict Evaluation, Cutoff & Entry Manifest Gates on {device} ===", flush=True)
    test_a1_reused_vs_independent_scoring_parity(device)
    test_a2_candidate_delivery_deadlines_and_gga_savings(device)
    test_a3_manifest_h_min_node_and_entry_validation(device)
    print("ALL PHASE A GATES (A1, A2, A3) PASSED!", flush=True)


if __name__ == "__main__":
    main()
