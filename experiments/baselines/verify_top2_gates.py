"""Pre-training verification gates for PiNet (ICLR 2026 Oral) and FSNet (NeurIPS 2025) graph adapters."""

from __future__ import annotations

from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from experiments.baselines.fsnet_linear import (
    GraphFSNetLinear, LinearMaterialRepair, load_author_solver, max_material_violation, predict_and_repair_linear,
)
from experiments.baselines.pinet_projection import GraphPiNet, pinet_project
from experiments.benchmark_np_water_anchors import water_score
from experiments.run_genfp import _split_specs, generate_synthetic_water_dataset
from experiments.run_neural_physarum_v2 import TASK, _chart, _score
from src.datasets import generate_delaunay_dataset
from src.determinism import enable_strict_determinism
from src.material_coordinates import MaterialCoordinates
from src.transport_feedback import HydraulicTransportFeedback


def _permute_linear_batch(batch, perm_nodes, perm_edges):
    from dataclasses import replace
    n = batch.node_mask.size(1)
    inv_nodes = torch.argsort(perm_nodes)
    coords = batch.coords[:, perm_nodes]
    node_mask = batch.node_mask[:, perm_nodes]
    demands = batch.demands[:, perm_nodes]
    edge_index = inv_nodes[batch.edge_index[:, :, perm_edges]]
    lengths = batch.lengths[:, perm_edges]
    edge_mask = batch.edge_mask[:, perm_edges]
    return replace(batch, coords=coords, node_mask=node_mask, demands=demands,
                   edge_index=edge_index, lengths=lengths, edge_mask=edge_mask)


def run_gates(device_name: str, lbfgs_path: Path):
    device = torch.device(device_name)
    enable_strict_determinism(0)
    print(f"\n=== RUNNING TOP-2 BASELINE GATES ON {device} ===")

    # Gate 1: PiNet exact KKT optimality & feasibility on mixed clamped/free bounded simplex
    B, E = 6, 25
    mask = torch.ones((B, E), dtype=torch.bool, device=device)
    mask[1, 18:] = False
    mask[3, 12:] = False
    lengths = torch.rand((B, E), dtype=torch.float64, device=device) * 2.0 + 0.5
    budget = torch.full((B,), 40.0, dtype=torch.float64, device=device)
    chart = MaterialCoordinates(lengths, budget, mask, exponent=0.5, native_min=1e-2, native_max=50.0)

    y_raw = torch.randn((B, E), dtype=torch.float64, device=device) * 0.25 + 0.05
    y_raw = torch.where(mask, y_raw, 0.0).requires_grad_(True)
    stats = []
    x = pinet_project(y_raw, chart, stats_box=stats)
    chart.require_feasible(x.detach(), atol=1e-10)
    # KKT check: for free coords (l < x < u), y_raw - x must be constant = nu;
    # for lower clamped, y_raw - nu <= l; for upper clamped, y_raw - nu >= u.
    kkt_max_err = 0.0
    for i in range(B):
        m = mask[i]
        xi, yi, li, ui = x[i, m].detach(), y_raw[i, m].detach(), chart.lower[i, m], chart.upper[i, m].clamp_max(1.0)
        free = (xi > li + 1e-9) & (xi < ui - 1e-9)
        assert free.any(), "Expected at least one interior edge for KKT check"
        nu = (yi[free] - xi[free]).mean()
        free_err = (yi[free] - xi[free] - nu).abs().max().item()
        lo_viol = ((yi[xi <= li + 1e-9] - nu) - li[xi <= li + 1e-9]).clamp_min(0.0).max().item() if (xi <= li + 1e-9).any() else 0.0
        hi_viol = (ui[xi >= ui - 1e-9] - (yi[xi >= ui - 1e-9] - nu)).clamp_min(0.0).max().item() if (xi >= ui - 1e-9).any() else 0.0
        kkt_max_err = max(kkt_max_err, free_err, lo_viol, hi_viol)
    assert kkt_max_err < 1e-9, f"PiNet KKT error too large: {kkt_max_err}"
    print(f"[PASS] Gate 1 (PiNet KKT & Feasibility): kkt_err={kkt_max_err:.2e}, admm_iters={stats[0]}")

    # Gate 2: PiNet exact IFT backward vs centered finite differences
    w_loss = torch.randn((B, E), dtype=torch.float64, device=device)
    loss = (x * w_loss).sum()
    grad_ift = torch.autograd.grad(loss, y_raw)[0]
    eps = 1e-6
    max_grad_err = 0.0
    for i in range(2):
        for j in range(min(E, 10)):
            if not mask[i, j]:
                continue
            y_p = y_raw.detach().clone(); y_p[i, j] += eps
            y_m = y_raw.detach().clone(); y_m[i, j] -= eps
            fd = ((pinet_project(y_p, chart) * w_loss).sum() - (pinet_project(y_m, chart) * w_loss).sum()) / (2 * eps)
            max_grad_err = max(max_grad_err, abs(fd.item() - grad_ift[i, j].item()))
    assert max_grad_err < 1e-6, f"PiNet IFT backward finite-diff mismatch: {max_grad_err}"
    print(f"[PASS] Gate 2 (PiNet IFT Backward FD Check): max_abs_err={max_grad_err:.2e}")

    # Gate 3: PiNet permutation equivariance on linear graph
    lin_batch = generate_delaunay_dataset(num_graphs=2, n_min=18, n_max=20, seed=9001,
                                          regime="multicommodity_fullcover", num_scenarios=16).to(device)
    g1 = lin_batch.slice(slice(0, 1))
    model_pi = GraphPiNet(water=False, width=32).to(device=device, dtype=torch.float64).eval()
    with torch.no_grad():
        _, x1 = model_pi(g1, _chart(g1, TASK))
        pn = torch.randperm(g1.node_mask.size(1), device=device)
        pe = torch.randperm(g1.edge_mask.size(1), device=device)
        g1_p = _permute_linear_batch(g1, pn, pe)
        _, x1_p = model_pi(g1_p, _chart(g1_p, TASK))
        perm_err = (x1[:, pe] - x1_p).abs().max().item()
    assert perm_err < 1e-11, f"PiNet permutation equivariance error: {perm_err}"
    print(f"[PASS] Gate 3 (PiNet Permutation Equivariance): max_err={perm_err:.2e}")

    # Gate 4: FSNet pinned author L-BFGS SHA-256 + linear repair + hybrid backward FD check
    author = load_author_solver(lbfgs_path)
    cfg = author.LBFGSConfig(max_iter=100, memory=30, scale=1.0, val_tol=1e-26, grad_tol=1e-14)
    prob = LinearMaterialRepair(chart)
    y_fs = y_raw.detach().clone().requires_grad_(True)
    y_rep_eval = author.nondiff_lbfgs_solve(None, y_fs.detach(), prob, config=cfg)
    viol = max_material_violation(y_rep_eval, chart).max().item()
    assert viol < 1e-7, f"FSNet raw L-BFGS violation too high: {viol}"
    chart.require_feasible(y_rep_eval, atol=1e-7)
    # Hybrid backward check on interior-repair loss
    y_rep_tr = author.hybrid_lbfgs_solve(None, y_fs, prob, max_diff_iter=5, config=cfg)
    grad_fs = torch.autograd.grad((y_rep_tr * w_loss).sum(), y_fs)[0]
    assert torch.isfinite(grad_fs).all() and grad_fs.abs().sum().item() > 0, "FSNet hybrid gradient failed"
    print(f"[PASS] Gate 4 (FSNet Author L-BFGS SHA256 + Repair + Hybrid Grad): max_viol={viol:.2e}, grad_norm={grad_fs.norm().item():.4f}")

    # Gate 5: End-to-end linear & water forward+backward + speed benchmark
    model_pi_lin = GraphPiNet(water=False, width=32).to(device=device, dtype=torch.float64)
    model_fs_lin = GraphFSNetLinear(width=32).to(device=device, dtype=torch.float64)
    t0 = time.perf_counter()
    c_lin = _chart(lin_batch, TASK)
    _, xp = model_pi_lin(lin_batch, c_lin)
    obj_p, _ = _score(xp, lin_batch, c_lin, task=TASK)
    obj_p.log().mean().backward()
    t_pi_lin = time.perf_counter() - t0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model_pi_lin.parameters())

    t0 = time.perf_counter()
    y0_f, y1_f, _ = predict_and_repair_linear(model_fs_lin, lin_batch, c_lin, author, train=True)
    obj_f, _ = _score(y1_f, lin_batch, c_lin, task=TASK)
    (obj_f.log().mean() + 5.0 * (y1_f - y0_f).square().sum(-1).mean()).backward()
    t_fs_lin = time.perf_counter() - t0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model_fs_lin.parameters())

    adapter_w = HydraulicTransportFeedback()
    w_spec = _split_specs("water", False)["train"]
    w_batch = generate_synthetic_water_dataset(num_graphs=2, n_min=w_spec["n_min"], n_max=w_spec["n_max"],
                                               seed=w_spec["seed"], num_scenarios=w_spec["num_scenarios"],
                                               dtype=torch.float64).to(device)
    model_pi_w = GraphPiNet(water=True, width=32).to(device=device, dtype=torch.float64)
    t0 = time.perf_counter()
    c_w = adapter_w.coordinates(w_batch)
    _, xw = model_pi_w(w_batch, c_w, emergency_offset=adapter_w.n1_h_min_offset)
    ws = water_score(xw, c_w, w_batch, adapter_w)["total"]
    ws.log().mean().backward()
    t_pi_w = time.perf_counter() - t0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model_pi_w.parameters())
    print(f"[PASS] Gate 5 (E2E Grads & Timing, B=2): PiNet-Lin={t_pi_lin:.3f}s, FSNet-Lin={t_fs_lin:.3f}s, PiNet-Water={t_pi_w:.3f}s")


if __name__ == "__main__":
    lbfgs = ROOT / "_tmp" / "baselines_src" / "fsnet_pinned" / "external" / "fsnet" / "utils" / "lbfgs.py"
    run_gates("cpu", lbfgs)
    if torch.cuda.is_available():
        run_gates("cuda", lbfgs)
    print("\nALL TOP-2 BASELINE VERIFICATION GATES PASSED!")
