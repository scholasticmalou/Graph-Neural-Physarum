"""Regression tests for budget, symmetry, objective, and gradient invariants.

Reject budget drift, padded-edge leakage, orientation-dependent predictions,
missing/nonfinite parameter gradients, and no-op feasibility corrections.
Runnable standalone via `python tests/test_models.py` (no pytest required).
"""

from dataclasses import replace
import inspect
from itertools import product
import math
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.baselines import (
    FeasibilitySeekingGNN as FSNet_Style,
    OneShotProjectedGNN,
    PureEdgeGNCA,
    UnrolledPrimalDualGNN,
    _initial_flow_features,
    compute_objective,
    run_best_known_reference,
    run_direct_adam_oracle,
    run_fault_aware_ode,
    run_physarum_fixed_point,
    run_projected_mirror_descent,
    run_mst,
    run_physarum_ode,
    run_uniform,
)
from src.datasets import GraphBatch, generate_delaunay_dataset
from src.neural_physarum import NeuralPhysarum
from src import baselines


GAMMA = 0.5
LAMBDA_FAIL = 0.5
NUM_STEPS = 4


def _make_batch() -> GraphBatch:
    graphs = generate_delaunay_dataset(
        num_graphs=4,
        n_min=10,
        n_max=14,
        regime="multicommodity_pairs",
        num_scenarios=4,
        seed=7,
    )
    assert graphs.batch_size == 4
    assert (~graphs.edge_mask).any().item(), "Fixture must exercise padded edges"
    return graphs


def _assert_budget(D: torch.Tensor, batch: GraphBatch, gamma: float) -> None:
    assert D.shape == batch.lengths.shape
    assert torch.isfinite(D).all().item(), "Nonfinite forward conductances"
    assert (D >= 0).all().item(), "Negative conductances"
    assert (D[~batch.edge_mask] == 0).all().item(), "Nonzero padded conductances"
    # Do not mask the sum: leaked padding must never be hidden by the checker.
    actual_budget = (D.pow(gamma) * batch.lengths).sum(dim=-1)
    torch.testing.assert_close(actual_budget, batch.budget, atol=0.0, rtol=1e-5)


def _mean_objective(D: torch.Tensor, batch: GraphBatch, gamma: float) -> torch.Tensor:
    objective = compute_objective(D, batch, gamma=gamma, lambda_fail=LAMBDA_FAIL)
    for name, values in objective.items():
        assert torch.isfinite(values).all().item(), f"Nonfinite objective: {name}"
    loss = objective["total"].mean()
    assert torch.isfinite(loss).item(), "Nonfinite mean objective"
    return loss


def _assert_finite_backward(model: nn.Module, loss: torch.Tensor) -> None:
    assert torch.isfinite(loss).item(), "Nonfinite backward loss"
    assert loss.requires_grad, "Loss is disconnected from trainable parameters"
    model.zero_grad(set_to_none=True)
    loss.backward()
    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    assert trainable, "Expected a trainable model"
    for name, parameter in trainable:
        assert parameter.grad is not None, f"Missing gradient: {name}"
        assert torch.isfinite(parameter.grad).all().item(), f"NaN or infinite gradient: {name}"


def test_neural_physarum_all_configs(batch: GraphBatch | None = None) -> None:
    batch = _make_batch() if batch is None else batch
    has_n1 = "use_n1_impact" in inspect.signature(NeuralPhysarum.__init__).parameters
    for use_1hop, use_leverage, use_n1 in product((False, True), (False, True), (False, True) if has_n1 else (False,)):
        torch.manual_seed(7)
        in_dim = 10 + 10 * use_1hop + (2 if has_n1 else 3) * use_leverage + use_n1
        label = f"1hop={use_1hop} leverage={use_leverage} n1={use_n1} dim={in_dim}"
        model = NeuralPhysarum(
            use_1hop=use_1hop,
            use_leverage=use_leverage,
            num_steps=NUM_STEPS,
            eps_reg=0.0,
            **({"use_n1_impact": use_n1} if has_n1 else {}),
        )
        assert model.in_dim == in_dim
        assert model.rule_net[0].in_features == in_dim

        D, trajectory = model(batch, gamma=GAMMA, return_trajectory=True)
        _assert_budget(D, batch, GAMMA)
        assert trajectory is not None and len(trajectory) == NUM_STEPS + 1
        for state in trajectory:
            _assert_budget(state, batch, GAMMA)

        # Flip endpoints only; retain edge ordering and all other graph attributes.
        flipped_batch = replace(batch, edge_index=batch.edge_index.flip(1))
        with torch.no_grad():
            flipped_D, _ = model(flipped_batch, gamma=GAMMA)
        _assert_budget(flipped_D, flipped_batch, GAMMA)
        max_abs_diff = (D.detach() - flipped_D).abs().max().item()
        assert max_abs_diff < 1e-5, f"[{label}] Edge-flip asymmetry: {max_abs_diff:.9g}"

        _assert_finite_backward(model, _mean_objective(D, batch, GAMMA))
        print(f"[PASS] NeuralPhysarum {label}: sym_diff={max_abs_diff:.2e}")


def test_fsnet_style(batch: GraphBatch | None = None) -> None:
    batch = _make_batch() if batch is None else batch
    for gamma in [0.5, 0.75]:
        torch.manual_seed(7)
        model = FSNet_Style(corr_steps=NUM_STEPS)
        with torch.no_grad():
            backbone_D = model.backbone(batch, gamma=gamma)
            _assert_budget(backbone_D, batch, gamma)
            backbone_loss = _mean_objective(backbone_D, batch, gamma)

        D = model(batch, gamma=gamma, lambda_fail=LAMBDA_FAIL)
        _assert_budget(D, batch, gamma)
        loss = _mean_objective(D, batch, gamma)
        assert loss.detach().item() < backbone_loss.item(), (
            f"FSNet_Style must strictly improve objective at gamma={gamma}: "
            f"corrected={loss.detach().item():.9g}, backbone={backbone_loss.item():.9g}"
        )
        stats = model.last_stats.copy()
        assert 0.0 < stats["accept_rate"] <= 1.0
        assert stats["num_solves"] >= 2 + 2 * NUM_STEPS
        assert math.isclose(stats["backbone_obj_mean"], backbone_loss.item(), rel_tol=1e-6)
        assert math.isclose(stats["final_obj_mean"], loss.item(), rel_tol=1e-6)
        _assert_finite_backward(model, loss)
        with torch.no_grad():
            original = model(batch, gamma, LAMBDA_FAIL, corr_steps=0)
            extended = model(batch, gamma, LAMBDA_FAIL, corr_steps=NUM_STEPS + 3)
            torch.testing.assert_close(original, backbone_D, atol=0, rtol=0)
            assert (compute_objective(extended, batch, gamma, LAMBDA_FAIL)["total"] <=
                    compute_objective(D, batch, gamma, LAMBDA_FAIL)["total"]).all()
            _assert_budget(extended, batch, gamma)
        print(
            f"[PASS] FSNet_Style gamma={gamma}: backbone={backbone_loss.item():.5f} -> "
            f"corrected={loss.detach().item():.5f}"
        )


def _neural_baselines():
    return (OneShotProjectedGNN, FSNet_Style, UnrolledPrimalDualGNN, PureEdgeGNCA)


def _predict(model, batch):
    kwargs = {"lambda_fail": LAMBDA_FAIL} if isinstance(model, FSNet_Style) else {}
    return model(batch, gamma=GAMMA, **kwargs)


def test_neural_baselines(batch: GraphBatch | None = None) -> None:
    batch = _make_batch() if batch is None else batch
    flip_edges = torch.arange(batch.lengths.shape[1]) % 2 == 0
    variants = (replace(batch, edge_index=batch.edge_index.flip(1)),
                replace(batch, edge_index=torch.where(flip_edges, batch.edge_index.flip(1), batch.edge_index)),
                replace(batch, demands=batch.demands.flip(-1)))
    for cls in _neural_baselines():
        torch.manual_seed(7)
        model = cls()
        D = _predict(model, batch)
        _assert_budget(D, batch, GAMMA)
        with torch.no_grad():
            alternatives = [_predict(model, variant) for variant in variants]
        for alt in alternatives:
            _assert_budget(alt, batch, GAMMA)
        sym_diff = max((alt - D.detach()).abs().max().item() for alt in alternatives[:2])
        commodity_diff = (alternatives[2] - D.detach()).abs().max().item()
        assert sym_diff < 1e-5, (cls.__name__, sym_diff)
        assert commodity_diff < 5e-5, (cls.__name__, commodity_diff)
        _assert_finite_backward(model, _mean_objective(D, batch, GAMMA))
        print(f"[PASS] {cls.__name__}: sym_diff={sym_diff:.2e}, commodity_diff={commodity_diff:.2e}")


def _paired_batches():
    edge_index = torch.tensor([[[0, 0, 0, 1, 1, 2], [1, 2, 3, 2, 3, 3]]])
    lengths = torch.tensor([[0.9, 0.21, 1.1, 1.24, 0.37, 0.8]])
    demands = torch.tensor([[[1., 0.], [0., 1.], [-1., 0.], [0., -1.]]])
    batch = GraphBatch(edge_index=edge_index, lengths=lengths, coords=torch.zeros((1, 4, 2)),
                       demands=demands, node_mask=torch.ones((1, 4), dtype=torch.bool),
                       edge_mask=torch.ones((1, 6), dtype=torch.bool), budget=lengths.sum(dim=-1))
    swapped = demands.clone()
    swapped[:, 2:] = demands[:, 2:].flip(-1)
    assert torch.equal(swapped.sort(dim=-1).values, demands.sort(dim=-1).values)
    assert torch.equal(swapped.sum(dim=1), torch.zeros_like(swapped[:, 0]))
    assert not torch.equal(swapped, demands)
    return batch, replace(batch, demands=swapped)


@torch.no_grad()
def test_full_od_features_and_solver_budget() -> None:
    batch, swapped = _paired_batches()
    with patch.object(baselines, "solve_kirchhoff", wraps=baselines.solve_kirchhoff) as solve:
        nodes, edges = _initial_flow_features(batch, GAMMA)
        assert solve.call_count == 1
        assert solve.call_args.kwargs["compute_resistance"] is False
        assert solve.call_args.kwargs["eps_reg"] == 0.0
    assert nodes.shape == (1, 4, 5) and edges.shape == (1, 6, 9)
    scaled = replace(batch, demands=batch.demands * 13, lengths=batch.lengths * 5, budget=batch.budget * 5)
    for before, after in zip((nodes, edges), _initial_flow_features(scaled, GAMMA)):
        torch.testing.assert_close(before, after, atol=2e-6, rtol=1e-6)
    assert (edges - _initial_flow_features(swapped, GAMMA)[1]).abs().max() > 1e-5
    for use_flow in (False, True):
        model = PureEdgeGNCA(use_initial_flow=use_flow)
        with patch.object(baselines, "solve_kirchhoff", wraps=baselines.solve_kirchhoff) as solve:
            model(batch, gamma=GAMMA, num_steps=7)
            assert solve.call_count == int(use_flow)
    print("[PASS] Full-OD features: scale-invariant; GNCA rollout solves=0")


@torch.no_grad()
def test_od_pairing_sensitivity() -> None:
    batch, swapped = _paired_batches()
    for cls in _neural_baselines():
        torch.manual_seed(7)
        model = cls()
        diff = (_predict(model, batch) - _predict(model, swapped)).abs().max().item()
        assert diff > 1e-5, (cls.__name__, diff)
        print(f"[PASS] {cls.__name__}: sink_swap_diff={diff:.6g}")
    model = UnrolledPrimalDualGNN()
    with patch.object(baselines, "_initial_flow_features", return_value=_initial_flow_features(batch, GAMMA)):
        diff = (_predict(model, batch) - _predict(model, swapped)).abs().max().item()
    assert diff > 1e-5, f"Primal-dual recurrence ignores OD pairing: {diff:.9g}"
    print(f"[PASS] Primal-dual recurrence with identical initializer features: sink_swap_diff={diff:.6g}")


def test_classical_and_reference(batch: GraphBatch | None = None) -> None:
    batch = _make_batch() if batch is None else batch
    ode_cfg = {"mu": 1.25, "dt": 0.25, "num_steps": 8}
    uniform = run_uniform(batch, GAMMA)
    ode = run_physarum_ode(batch, GAMMA, **ode_cfg)
    fixed = run_physarum_fixed_point(batch, GAMMA, num_steps=8)
    fault = run_fault_aware_ode(batch, GAMMA, LAMBDA_FAIL, beta_lev=0.5, num_steps=8)
    one_update = run_projected_mirror_descent(batch, GAMMA, LAMBDA_FAIL, steps=1)
    refined = run_projected_mirror_descent(batch, GAMMA, LAMBDA_FAIL, steps=15)
    rng_state = torch.random.get_rng_state()
    with torch.no_grad():
        best, info = run_best_known_reference(batch, GAMMA, LAMBDA_FAIL, steps=8, ode_cfg=ode_cfg)
        best_start, _ = run_best_known_reference(batch, GAMMA, LAMBDA_FAIL, steps=0, ode_cfg=ode_cfg)
        legacy = run_direct_adam_oracle(batch, GAMMA, LAMBDA_FAIL, steps=1)
    assert torch.equal(torch.random.get_rng_state(), rng_state)
    outputs = {"uniform": uniform, "mst": run_mst(batch, GAMMA), "ode": ode, "fixed_point": fixed,
               "fault_ode": fault, "one_update": one_update, "mirror": refined, "best_start": best_start,
               "best_known": best, "legacy_wrapper": legacy}
    scores = {}
    for name, conductances in outputs.items():
        _assert_budget(conductances, batch, GAMMA)
        _mean_objective(conductances, batch, GAMMA)
        scores[name] = compute_objective(conductances, batch, GAMMA, LAMBDA_FAIL)["total"]
    assert (scores["one_update"] < scores["uniform"]).all(), "Final post-update iterate was skipped"
    for name in ("uniform", "ode", "best_start"):
        assert (scores["best_known"] <= scores[name]).all(), name
    assert (scores["best_start"] <= torch.minimum(scores["uniform"], scores["ode"])).all()
    assert (scores["mirror"] <= scores["uniform"]).all()
    nominal = lambda value: compute_objective(value, batch, GAMMA)["total"]
    assert (nominal(fixed) < nominal(uniform)).all()
    assert not torch.allclose(fault, run_fault_aware_ode(batch, GAMMA, LAMBDA_FAIL, beta_n1=0, num_steps=8))
    torch.testing.assert_close(info["best_obj"], scores["best_known"], rtol=1e-7, atol=0)
    assert len(info["best_start_counts"]) == 4 and sum(info["best_start_counts"].values()) == batch.batch_size
    assert math.isfinite(info["mean_proj_grad_norm"]) and info["mean_proj_grad_norm"] >= 0
    zero = replace(batch, demands=torch.zeros_like(batch.demands))
    _assert_budget(run_physarum_fixed_point(zero, GAMMA, damping=1, num_steps=1), zero, GAMMA)
    print(f"[PASS] Classical baselines and references: best <= uniform, ODE and starts on {batch.batch_size} graphs; "
          f"start_counts={info['best_start_counts']}")


if __name__ == "__main__":
    torch.set_num_threads(1)
    fixture = _make_batch()
    test_neural_physarum_all_configs(fixture)
    test_fsnet_style(fixture)
    test_neural_baselines(fixture)
    test_full_od_features_and_solver_budget()
    test_od_pairing_sensitivity()
    test_classical_and_reference(fixture)
    print("ALL MODEL & BASELINE UNIT TESTS PASSED!")
