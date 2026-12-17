"""Regression & structural gates for factorized global-scale and zero-mean-log relative policies."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.datasets import generate_delaunay_dataset
from src.determinism import enable_strict_determinism
from src.genfp_factorized import (
    ConstantGlobalScalePolicy,
    FactorizedResponsePolicy,
    LearnedGlobalScalePolicy,
)
from src.genfp_policy import terminal_objective
from src.genfp_rollout import run_genfp
from src.physics import uniform_conductance
from src.transport_feedback import LinearTransportFeedback


def _initial_shares(adapter, graph):
    native = uniform_conductance(graph.lengths, graph.budget, adapter.gamma, edge_mask=graph.edge_mask)
    return adapter.coordinates(graph).to_shares(native)


def _permute_and_pad(graph, perm: torch.Tensor, pad_edges: int = 3):
    """Permute valid edges and append padded invalid edges to test exact invariance."""
    assert graph.batch_size == 1
    M = graph.edge_mask.shape[1]
    assert int(graph.edge_mask.sum().item()) == M
    ei = graph.edge_index[:, :, perm]
    lengths = graph.lengths[:, perm]
    emask = graph.edge_mask[:, perm]
    pad_ei = torch.zeros((1, 2, pad_edges), dtype=ei.dtype, device=ei.device)
    pad_len = torch.ones((1, pad_edges), dtype=lengths.dtype, device=lengths.device) * 999.0
    pad_mask = torch.zeros((1, pad_edges), dtype=torch.bool, device=emask.device)
    return replace(
        graph,
        edge_index=torch.cat((ei, pad_ei), dim=2),
        lengths=torch.cat((lengths, pad_len), dim=1),
        edge_mask=torch.cat((emask, pad_mask), dim=1),
    )


def run_all_gates(device: torch.device) -> None:
    enable_strict_determinism(0)
    adapter = LinearTransportFeedback(gamma=0.5, lambda_fail=0.5)
    batch = generate_delaunay_dataset(
        2, 18, 22, regime="multicommodity_fullcover", seed=9901, dtype=torch.float64, num_scenarios=16,
    ).to(device)
    g0 = batch.slice(slice(0, 1))
    x0 = _initial_shares(adapter, g0)

    # 1. Zero-init exact reproduction of `unit` (LearnedGlobalScalePolicy & FactorizedResponsePolicy(unit))
    r_unit = run_genfp(adapter, g0, x0, steps=6, response_policy=None)
    g_pol = LearnedGlobalScalePolicy(width=32).to(device=device, dtype=torch.float64)
    r_g0 = run_genfp(adapter, g0, x0, steps=6, response_policy=g_pol.bind_rollout())
    diff_g0 = (r_g0.last.shares - r_unit.last.shares).abs().max().item()
    assert diff_g0 == 0.0, f"Zero-init LearnedGlobalScalePolicy drifted from unit: {diff_g0}"

    f_pol_u = FactorizedResponsePolicy(ConstantGlobalScalePolicy(1.0), rel_width=32).to(device=device, dtype=torch.float64)
    r_f0 = run_genfp(adapter, g0, x0, steps=6, response_policy=f_pol_u.bind_rollout())
    diff_f0 = (r_f0.last.shares - r_unit.last.shares).abs().max().item()
    assert diff_f0 == 0.0, f"Zero-init FactorizedResponsePolicy(1.0) drifted from unit: {diff_f0}"

    # 2. Zero-init relative head over non-unit fixed global scale reproduces fixed global bit-for-bit
    c_pol = ConstantGlobalScalePolicy(2.5).to(device=device, dtype=torch.float64)
    r_c = run_genfp(adapter, g0, x0, steps=6, response_policy=c_pol.bind_rollout())
    f_pol_c = FactorizedResponsePolicy(ConstantGlobalScalePolicy(2.5), rel_width=32).to(device=device, dtype=torch.float64)
    r_fc = run_genfp(adapter, g0, x0, steps=6, response_policy=f_pol_c.bind_rollout())
    diff_fc = (r_fc.last.shares - r_c.last.shares).abs().max().item()
    assert diff_fc == 0.0, f"Zero-init relative head drifted from fixed global 2.5: {diff_fc}"
    assert (r_c.last.shares - r_unit.last.shares).abs().max().item() > 1e-4, "Fixed global 2.5 did not change rollout"
    print("  [Gate F1 Zero-Init Parity]      PASS (LearnedGlobal=0.0, Rel+Unit=0.0, Rel+Fixed2.5=0.0)", flush=True)

    # 3. Non-trivial weights: exact zero-mean log relative response + permutation & padding invariance
    with torch.no_grad():
        torch.manual_seed(7)
        g_pol.head[-1].weight.normal_(0.0, 0.3)
        g_pol.head[-1].bias.fill_(0.25)
        f_pol_g = FactorizedResponsePolicy(g_pol, rel_width=32, freeze_global=True).to(device=device, dtype=torch.float64)
        f_pol_g.relative_head.net[-1].weight.normal_(0.0, 0.4)
        f_pol_g.relative_head.net[-1].bias.fill_(0.3)

    chart = adapter.coordinates(g0)
    fb0 = adapter.evaluate_for_update(x0, g0, material_atol=1e-10)
    from src.genfp_factorized import _history_features
    feats0, _ = _history_features(chart, x0, fb0, None)
    r_edge = f_pol_g.relative_head.relative_response(chart, x0, feats0)
    mean_log_r = r_edge[chart.edge_mask].log().mean().abs().item()
    spread_log_r = r_edge[chart.edge_mask].log().std().item()
    assert mean_log_r <= 1e-14, f"Relative log mean not zero: {mean_log_r}"
    assert spread_log_r > 1e-3, f"Relative head collapsed to constant: std={spread_log_r}"

    # Permutation + padding invariance on BOTH LearnedGlobalScalePolicy and FactorizedResponsePolicy
    M = g0.edge_mask.shape[1]
    perm = torch.randperm(M, device=device)
    g0_pp = _permute_and_pad(g0, perm, pad_edges=4)
    x0_pp = _initial_shares(adapter, g0_pp)
    r_orig = run_genfp(adapter, g0, x0, steps=4, response_policy=f_pol_g.bind_rollout())
    r_pp = run_genfp(adapter, g0_pp, x0_pp, steps=4, response_policy=f_pol_g.bind_rollout())
    shares_pp_unperm = r_pp.last.shares[:, :M][:, torch.argsort(perm)]
    perm_diff = (shares_pp_unperm - r_orig.last.shares).abs().max().item()
    pad_max = r_pp.last.shares[:, M:].abs().max().item()
    assert perm_diff <= 1e-12, f"Permutation+padding invariance violated: {perm_diff}"
    assert pad_max == 0.0, f"Padding leaked nonzero share: {pad_max}"
    print(f"  [Gate F2 Center/Perm/Pad]       PASS (|mean log r|={mean_log_r:.2e}, std={spread_log_r:.3f}, perm_pad_err={perm_diff:.2e})", flush=True)

    # 4. Budget, box bounds, Armijo backtracking & gradient flow (frozen global gets ZERO grad, relative gets NONZERO grad!)
    assert abs(r_orig.last.shares.sum().item() - 1.0) <= 1e-13
    assert all(t.status == "accepted" for t in r_orig.trace)

    # 4a. Gradient flow for LearnedGlobalScalePolicy
    g_train = LearnedGlobalScalePolicy(width=32).to(device=device, dtype=torch.float64)
    res_gt = run_genfp(adapter, g0, x0, steps=4, response_policy=g_train.bind_rollout())
    loss_gt = terminal_objective(res_gt.last).mean()
    loss_gt.backward()
    g_grad_norm = sum(p.grad.abs().sum().item() for p in g_train.parameters() if p.grad is not None)
    assert g_grad_norm > 0.0, "LearnedGlobalScalePolicy received zero gradient!"

    # 4b. Gradient flow for FactorizedResponsePolicy (global MUST stay frozen, relative MUST get nonzero grad!)
    g_frozen = LearnedGlobalScalePolicy(width=32).to(device=device, dtype=torch.float64)
    with torch.no_grad():
        g_frozen.head[-1].bias.fill_(0.2)
    f_train = FactorizedResponsePolicy(g_frozen, rel_width=32, freeze_global=True).to(device=device, dtype=torch.float64)
    res_ft = run_genfp(adapter, g0, x0, steps=4, response_policy=f_train.bind_rollout())
    loss_ft = terminal_objective(res_ft.last).mean()
    loss_ft.backward()
    frozen_grads = [p.grad for p in f_train.global_policy.parameters() if p.grad is not None]
    assert len(frozen_grads) == 0, "Frozen global policy unexpectedly accumulated gradients!"
    rel_grad_norm = sum(p.grad.abs().sum().item() for p in f_train.relative_head.parameters() if p.grad is not None)
    assert rel_grad_norm > 0.0, "Relative edge head received zero gradient!"
    print(f"  [Gate F3 Budget/Grad/Freeze]    PASS (global_grad={g_grad_norm:.3e}, rel_grad={rel_grad_norm:.3e}, frozen_global_grads=0)", flush=True)

    # 5. CUDA fused solver parity if CUDA available
    if device.type == "cuda":
        from src.material_cuda import cuda_material_mirror_step
        from src.transport_cuda import PreparedCudaLinearFeedback
        prep = PreparedCudaLinearFeedback(gamma=0.5, lambda_fail=0.5, batch=g0)
        r_cuda = run_genfp(prep, g0, x0, steps=4, response_policy=f_pol_g.bind_rollout(), candidate_solver=cuda_material_mirror_step)
        cuda_diff = (r_cuda.last.shares - r_orig.last.shares).abs().max().item()
        assert cuda_diff <= 1e-12, f"Fused CUDA parity mismatch: {cuda_diff}"
        print(f"  [Gate F4 Fused CUDA Parity]     PASS (max_share_diff={cuda_diff:.2e})", flush=True)

    # 6. Universal 7-channel dynamics head: zero-init parity, perm+pad invariance, log_var_sink gradient
    u_pol = FactorizedResponsePolicy(
        ConstantGlobalScalePolicy(1.5), rel_width=32, freeze_global=True, feature_mode="universal_dyn7",
    ).to(device=device, dtype=torch.float64)
    c15 = ConstantGlobalScalePolicy(1.5).to(device=device, dtype=torch.float64)
    r_c15 = run_genfp(adapter, g0, x0, steps=5, response_policy=c15.bind_rollout())
    sink0 = []
    r_u0 = run_genfp(adapter, g0, x0, steps=5, response_policy=u_pol.bind_rollout(log_var_sink=sink0))
    assert (r_u0.last.shares - r_c15.last.shares).abs().max().item() == 0.0, "Zero-init universal_dyn7 drifted!"
    assert len(sink0) == 5 and all(v.item() == 0.0 for v in sink0), "Zero-init log_var_sink must be 0!"

    with torch.no_grad():
        torch.manual_seed(11)
        u_pol.relative_head.net[-1].weight.normal_(0.0, 0.35)
        u_pol.relative_head.net[-1].bias.fill_(0.2)
    r_u_orig = run_genfp(adapter, g0, x0, steps=4, response_policy=u_pol.bind_rollout())
    r_u_pp = run_genfp(adapter, g0_pp, x0_pp, steps=4, response_policy=u_pol.bind_rollout())
    u_perm_err = (r_u_pp.last.shares[:, :M][:, torch.argsort(perm)] - r_u_orig.last.shares).abs().max().item()
    assert u_perm_err <= 1e-12, f"universal_dyn7 perm+pad error: {u_perm_err}"
    assert r_u_pp.last.shares[:, M:].abs().max().item() == 0.0

    # Pure log_var_sink gradient test (nonzero & finite)
    u_pol.zero_grad(set_to_none=True)
    sink_g = []
    r_ug = run_genfp(adapter, g0, x0, steps=4, response_policy=u_pol.bind_rollout(log_var_sink=sink_g))
    reg_term = torch.stack(sink_g).mean()
    assert reg_term.item() > 1e-4
    (terminal_objective(r_ug.last).mean() + 0.02 * reg_term).backward()
    u_gnorm = sum(p.grad.abs().sum().item() for p in u_pol.relative_head.parameters() if p.grad is not None)
    assert u_gnorm > 0.0 and all(torch.isfinite(p.grad).all() for p in u_pol.relative_head.parameters() if p.grad is not None)
    print(f"  [Gate F5 UniversalDyn7/VarReg]  PASS (perm_pad_err={u_perm_err:.2e}, log_var={reg_term.item():.4f}, grad={u_gnorm:.3e})", flush=True)

    # 7. Cross-physics gate on Nonlinear Water Hydraulics (`HydraulicTransportFeedback`)
    from src.hanoi_hydraulics import generate_synthetic_water_dataset
    from src.hanoi_models import run_uniform_water
    from src.transport_feedback import HydraulicTransportFeedback
    w_adapter = HydraulicTransportFeedback(lambda_fail=0.5)
    w_batch = generate_synthetic_water_dataset(1, 16, 20, seed=7701, num_scenarios=2, dtype=torch.float64).to(device)
    w_init = w_adapter.coordinates(w_batch).to_shares(
        run_uniform_water(w_batch, d_min=w_adapter.native_min, d_max=w_adapter.native_max)
    )
    w_unit = run_genfp(w_adapter, w_batch, w_init, steps=3, response_policy=None, service_tol_m=1e-4)
    w_pol = FactorizedResponsePolicy(
        ConstantGlobalScalePolicy(1.0), rel_width=32, freeze_global=True, feature_mode="universal_dyn7",
    ).to(device=device, dtype=torch.float64)
    w_z0 = run_genfp(w_adapter, w_batch, w_init, steps=3, response_policy=w_pol.bind_rollout(), service_tol_m=1e-4)
    w_zdiff = (w_z0.last.shares - w_unit.last.shares).abs().max().item()
    assert w_zdiff == 0.0, f"Water zero-init parity failed: {w_zdiff}"
    with torch.no_grad():
        torch.manual_seed(13)
        w_pol.relative_head.net[-1].weight.normal_(0.0, 0.2)
    w_sink = []
    w_res = run_genfp(w_adapter, w_batch, w_init, steps=3, response_policy=w_pol.bind_rollout(log_var_sink=w_sink), service_tol_m=1e-4)
    w_loss = terminal_objective(w_res.last).mean() + 0.02 * torch.stack(w_sink).mean()
    w_loss.backward()
    w_gnorm = sum(p.grad.abs().sum().item() for p in w_pol.relative_head.parameters() if p.grad is not None)
    assert w_gnorm > 0.0 and abs(w_res.last.shares.sum().item() - 1.0) <= 1e-13
    print(f"  [Gate F6 Water Cross-Physics]   PASS (zero_diff={w_zdiff:.1e}, log_var={torch.stack(w_sink).mean().item():.4f}, grad={w_gnorm:.3e})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    print(f"=== Running Factorized Policy Structural Gates on {device} ===", flush=True)
    run_all_gates(device)
    print("ALL FACTORIZED POLICY GATES PASSED!", flush=True)


if __name__ == "__main__":
    main()
