"""Reference, constraint and physical-oracle checks for PGMM."""

import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import Bounds, LinearConstraint, minimize

from src.datasets import GraphBatch
from src.hanoi_hydraulics import compute_hanoi_objective, load_hanoi_network
from src.pgmm import ShareProjection, solve_pgmm
from src.pgmm_oracles import hydraulic_pgmm_problem, linear_pgmm_problem
from src.physics import compute_n_minus_1_dissipation, solve_kirchhoff


def _double(values):
    return torch.tensor(values, dtype=torch.float64)


def test_pgmm_rejects_nonfinite_and_honors_hard_call_budget():
    args = (_double([0.8, 0.2]),)
    try:
        solve_pgmm(*args, lambda x: float("nan"), lambda x: x, lambda x: x, steps=4)
    except FloatingPointError:
        pass
    else:
        raise AssertionError("Non-finite score was accepted")
    out = solve_pgmm(*args, lambda x: float(x.square().sum()), lambda x: 2*x, lambda x: x,
                     steps=40, max_evaluations=1)
    assert out.stop == "evaluations" and out.evaluations == 1 and len(out.points) == 1


def test_pgmm_upstream_iterates_and_work_counts():
    fixture = json.loads(Path(__file__).with_name("fixtures").joinpath("pgmm_upstream.json").read_text())
    initial = _double([0.8, 0.15, 0.65])
    target = _double([0.3, 0.9, 1.1])
    q = _double([[14, 1.5, 2], [1.5, 2, -1], [2, -1, 4]])
    for k in (0, 1):
        def f(x):
            r = x - target
            return 0.5 * (r @ q @ r) + 4*k*x[0]**4

        def g(x):
            return q @ (x - target) + 16*k*x[0]**3 * _double([1, 0, 0])

        out = solve_pgmm(initial, f, g, lambda x: x.clamp(0, 1), steps=8, tolerance=1e-14)
        rows = [p.x.tolist() + [p.value, p.stationarity, i, p.evaluations, p.gradients]
                for i, p in enumerate(out.points)]
        assert len(rows) == (8 if k == 0 else 9)
        torch.testing.assert_close(_double(rows), _double(fixture[f"kind{k}"][:len(rows)]),
                                   rtol=1e-7, atol=2e-8)


def test_share_projection_matches_independent_qp():
    lo, hi, cap = _double([.04, .1, .05, .1]), _double([.4, .4, .3, .5]), _double([.1, .03, .25, .2])
    m = len(lo)
    equality = LinearConstraint([[1]*m + [0]*m], 1, 1)
    inequality = LinearConstraint(np.c_[-np.eye(m), np.eye(m)], -np.inf, 0)
    rng = np.random.default_rng(291)
    for lift in (False, True):
        projector = ShareProjection(lo, failure_cap=cap) if lift else ShareProjection(lo, upper=hi)
        bounds = Bounds(np.r_[lo.numpy(), torch.minimum(lo, cap).numpy()],
                        np.r_[[np.inf]*m, cap.numpy()]) if lift else Bounds(lo.numpy(), hi.numpy())
        constraints = [equality, inequality] if lift else [LinearConstraint([[1]*m], 1, 1)]
        if lift:
            x = lo + (1 - lo.sum()) / m
            initial = torch.cat((x, (torch.minimum(x, cap) + torch.minimum(lo, cap)) / 2)).numpy()
        else:
            initial = (lo + (1 - lo.sum()) * (hi - lo) / (hi - lo).sum()).numpy()
        for _ in range(12):
            raw = rng.normal(size=m * (2 if lift else 1))
            actual = projector(_double(raw)).numpy()
            assert projector.feasible(_double(actual))
            fit = minimize(lambda t: 0.5*np.sum((t-raw)**2), initial,
                           jac=lambda t: t-raw, method="SLSQP", bounds=bounds, constraints=constraints,
                           options={"ftol": 1e-12})
            assert fit.success
            np.testing.assert_allclose(actual, fit.x, atol=1e-8)
    try:
        ShareProjection(lo, upper=0.1 * torch.ones_like(lo))
    except ValueError:
        pass
    else:
        raise AssertionError("Impossible share budget was accepted")


def test_share_projection_preserves_budget_at_extreme_spectral_steps():
    lo = _double([.1, .15, .1])
    base = _double([1e30, 1e30, 1e29])
    atol = dict(rtol=0, atol=3e-15)
    torch.testing.assert_close(ShareProjection(lo)(base), _double([.45, .45, .1]), **atol)
    capped = ShareProjection(lo, upper=_double([.4, .7, .8]))
    torch.testing.assert_close(capped(base), _double([.4, .5, .1]), **atol)
    lifted = ShareProjection(lo, failure_cap=_double([.6, .3, .2]))
    z = _double([0, 1e30, -1e30, 1e30, .05, .55])
    torch.testing.assert_close(lifted(z), _double([.3, .6, .1, .3, .15, .1]), **atol)


def test_linear_lifted_gradient_and_canonical_objective():
    batch = GraphBatch(
        edge_index=torch.tensor([[[0, 0, 1, 2], [1, 2, 2, 3]]]),
        lengths=_double([[1.0, .73, 1.1, 1.2]]), coords=_double([[[0, 0]]*4]),
        demands=_double([[[1, 0], [0, 1], [0, 0], [-1, -1]]]),
        node_mask=torch.ones(1, 4, dtype=torch.bool), edge_mask=torch.ones(1, 4, dtype=torch.bool),
        budget=_double([3.0]),
    )
    problem = linear_pgmm_problem(batch, gamma=.5, lambda_fail=.5, d_min=.0001, d_fail_ratio=.05)
    x = _double([.03, .4, .3, .27])
    cap = problem.project.failure_cap
    canonical = torch.cat((x, torch.minimum(x, cap)))
    design = problem.design(canonical)
    graph = dict(edge_index=batch.edge_index, demands=batch.demands)
    nom = solve_kirchhoff(design, batch.lengths, compute_resistance=True, **graph)
    n1 = compute_n_minus_1_dissipation(design, batch.lengths, nom, batch.budget, .5, .05, **graph)
    expected = float((nom["total_dissipation64"] + n1["mean_n1"]) / 2)
    assert abs(problem.value(canonical) - expected) < 1e-11 * expected
    z = torch.cat((x, (torch.minimum(x, cap) + torch.minimum(cap, problem.project.lower)) / 2))
    p = _double([.1, -.2, .05, .05, .1, -.07, .03, -.06])
    eps = 1e-7
    fd = (problem.value(z + eps * p) - problem.value(z - eps * p)) / (2*eps)
    torch.testing.assert_close(problem.gradient(z) @ p, _double(fd), rtol=2e-7, atol=1e-7)
    assert problem.value(z) >= problem.value(canonical)


def test_hydraulic_gradient_matches_original_autograd():
    batch, _ = load_hanoi_network(dtype=torch.float64)
    for lam in (0, .5):
        opts = dict(lambda_fail=lam, nom_head_weight=500., n1_head_weight=15.,
                    smooth_tau=.25, d_fail_ratio=.05, n1_h_min_offset=10.)
        p = hydraulic_pgmm_problem(batch, d_min=.3048, d_max=1.016, **opts)
        x = p.initial.detach().requires_grad_(True)
        value = compute_hanoi_objective(p.design(x), batch, **opts)["total"][0]
        known, = torch.autograd.grad(value, x)
        torch.testing.assert_close(p.gradient(p.initial), known, rtol=2e-8, atol=1e-6)
        torch.testing.assert_close(_double(p.value(p.initial)), value)
