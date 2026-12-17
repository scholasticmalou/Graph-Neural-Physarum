"""Strict unit tests for the 3 faithful modern (2023-2025) baselines.

Verifies:
1. Exact hard material budget conservation (sum D^gamma L == B, D >= d_min, padded == 0).
2. Exact undirected edge-flip symmetry (swapping u <-> v produces < 1e-5 output diff).
3. Zero cross-graph leakage in heterogeneous padded batches.
4. Finite forward outputs and finite gradients on all trainable parameters.
5. FSNetFaithful strictly lowers objective vs its Stage-1 projected guess.
"""

from dataclasses import replace
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.baselines import compute_objective
from src.datasets import GraphBatch, generate_delaunay_dataset
from src.modern_baselines import (
    FSNetFaithful,
    GraphGPSRRWP,
    LearnedMirrorDescentL2O,
    compute_rrwp,
)

GAMMA = 0.5
LAMBDA_FAIL = 0.5


def _make_batch() -> GraphBatch:
    graphs = generate_delaunay_dataset(
        num_graphs=4,
        n_min=10,
        n_max=14,
        regime="multicommodity_fullcover",
        num_scenarios=8,
        seed=17,
    )
    assert (~graphs.edge_mask).any().item(), "Batch must include padded edges"
    assert (~graphs.node_mask).any().item(), "Batch must include padded nodes"
    return graphs


def _assert_budget(D: torch.Tensor, batch: GraphBatch, gamma: float) -> None:
    assert D.shape == batch.lengths.shape
    assert torch.isfinite(D).all().item()
    assert (D[~batch.edge_mask] == 0).all().item()
    assert (D[batch.edge_mask] >= 1e-4 - 1e-7).all().item()
    actual = (D.pow(gamma) * batch.lengths).sum(dim=-1)
    torch.testing.assert_close(actual, batch.budget, atol=1e-4, rtol=0.0)


def _assert_all_grads_finite(model: torch.nn.Module, loss: torch.Tensor) -> None:
    assert torch.isfinite(loss).item()
    model.zero_grad(set_to_none=True)
    loss.backward()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"Missing grad: {name}"
            assert torch.isfinite(p.grad).all().item(), f"Nonfinite grad: {name}"


def test_rrwp_invariance_and_masking(batch: GraphBatch) -> None:
    rwse, edge_rrwp, pair = compute_rrwp(batch.edge_index, batch.node_mask, batch.edge_mask, k_steps=8)
    assert (rwse[~batch.node_mask] == 0).all().item()
    assert (edge_rrwp[~batch.edge_mask] == 0).all().item()
    # Check symmetry under edge flip
    rwse_f, edge_f, pair_f = compute_rrwp(batch.edge_index.flip(1), batch.node_mask, batch.edge_mask, k_steps=8)
    assert (rwse - rwse_f).abs().max().item() < 1e-7
    assert (edge_rrwp - edge_f).abs().max().item() < 1e-7
    assert (pair - pair_f).abs().max().item() < 1e-7
    print("[PASS] test_rrwp_invariance_and_masking")


def test_graphgps_rrwp(batch: GraphBatch) -> None:
    torch.manual_seed(7)
    model = GraphGPSRRWP(hidden_dim=64, num_layers=4, num_heads=4, rrwp_steps=8)
    D = model(batch, gamma=GAMMA)
    _assert_budget(D, batch, GAMMA)

    # Edge flip symmetry
    flipped = replace(batch, edge_index=batch.edge_index.flip(1))
    with torch.no_grad():
        D_flip = model(flipped, gamma=GAMMA)
    sym_diff = (D.detach() - D_flip).abs().max().item()
    assert sym_diff < 1e-5, f"GraphGPSRRWP asymmetry: {sym_diff}"

    # Zero cross-graph leakage
    mod_demands = batch.demands.clone()
    mod_demands[0] = mod_demands[0] * 3.5
    mod_batch = replace(batch, demands=mod_demands)
    with torch.no_grad():
        D_mod = model(mod_batch, gamma=GAMMA)
    leak = (D.detach()[1:] - D_mod[1:]).abs().max().item()
    assert leak < 1e-6, f"GraphGPSRRWP cross-graph leak: {leak}"

    loss = compute_objective(D, batch, gamma=GAMMA, lambda_fail=LAMBDA_FAIL)["total"].mean()
    _assert_all_grads_finite(model, loss)
    params = sum(p.numel() for p in model.parameters())
    print(f"[PASS] GraphGPSRRWP (params={params}, sym_diff={sym_diff:.2e}, leak={leak:.2e})")


def test_learned_mirror_descent_l2o(batch: GraphBatch) -> None:
    torch.manual_seed(7)
    model = LearnedMirrorDescentL2O(hidden_dim=64, num_steps=6)
    D, states = model(batch, gamma=GAMMA, lambda_fail=LAMBDA_FAIL, return_all_D=True)
    _assert_budget(D, batch, GAMMA)
    assert states is not None and len(states) == 6

    flipped = replace(batch, edge_index=batch.edge_index.flip(1))
    with torch.no_grad():
        D_flip, _ = model(flipped, gamma=GAMMA, lambda_fail=LAMBDA_FAIL)
    sym_diff = (D.detach() - D_flip).abs().max().item()
    assert sym_diff < 1e-5, f"L2O asymmetry: {sym_diff}"

    # Should improve over Uniform even at initialization via residual Adam skip
    unif_obj = compute_objective(
        torch.ones_like(D) * batch.edge_mask.to(D.dtype), batch, gamma=GAMMA, lambda_fail=LAMBDA_FAIL
    )["total"].mean().item()
    loss = compute_objective(D, batch, gamma=GAMMA, lambda_fail=LAMBDA_FAIL)["total"].mean()
    assert loss.item() < unif_obj, f"L2O failed to beat uniform at init: {loss.item()} vs {unif_obj}"
    _assert_all_grads_finite(model, loss)
    params = sum(p.numel() for p in model.parameters())
    print(
        f"[PASS] LearnedMirrorDescentL2O (params={params}, sym_diff={sym_diff:.2e}, "
        f"unif={unif_obj:.4f} -> init_l2o={loss.item():.4f})"
    )


def test_fsnet_faithful(batch: GraphBatch) -> None:
    torch.manual_seed(7)
    model = FSNetFaithful(hidden_dim=64, num_layers=3, num_heads=4, rrwp_steps=8, corr_steps=4)
    with torch.no_grad():
        D_pre = model(batch, gamma=GAMMA, lambda_fail=LAMBDA_FAIL, corr_steps=0)
        pre_obj = compute_objective(D_pre, batch, gamma=GAMMA, lambda_fail=LAMBDA_FAIL)["total"].mean().item()

    D = model(batch, gamma=GAMMA, lambda_fail=LAMBDA_FAIL)
    _assert_budget(D, batch, GAMMA)
    post_obj = compute_objective(D, batch, gamma=GAMMA, lambda_fail=LAMBDA_FAIL)["total"].mean().item()
    assert post_obj < pre_obj, f"FSNetFaithful must beat Stage-1 guess: {post_obj} vs {pre_obj}"

    flipped = replace(batch, edge_index=batch.edge_index.flip(1))
    with torch.no_grad():
        D_flip = model(flipped, gamma=GAMMA, lambda_fail=LAMBDA_FAIL)
    sym_diff = (D.detach() - D_flip).abs().max().item()
    assert sym_diff < 1e-5, f"FSNetFaithful asymmetry: {sym_diff}"

    loss = model.fsnet_loss(D, batch, gamma=GAMMA, lambda_fail=LAMBDA_FAIL)
    _assert_all_grads_finite(model, loss)
    params = sum(p.numel() for p in model.parameters())
    print(
        f"[PASS] FSNetFaithful (params={params}, sym_diff={sym_diff:.2e}, "
        f"pre={pre_obj:.4f} -> post={post_obj:.4f})"
    )


if __name__ == "__main__":
    fixture = _make_batch()
    test_rrwp_invariance_and_masking(fixture)
    test_graphgps_rrwp(fixture)
    test_learned_mirror_descent_l2o(fixture)
    test_fsnet_faithful(fixture)
    print("ALL MODERN (2023-2025) BASELINE UNIT TESTS PASSED!")
