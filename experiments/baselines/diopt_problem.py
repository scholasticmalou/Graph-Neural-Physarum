"""BIOAI task inputs, equality completion, physical scoring and train-only labels for DiOpt."""

from dataclasses import dataclass
import math
import time

import numpy as np
from scipy.optimize import minimize
import torch

from src.baselines import compute_objective
from src.determinism import batch_fingerprint
from src.hanoi_hydraulics import (
    HydraulicConvergenceError, combine_hydraulic_objective, compute_nonlinear_n1_resilience,
    empty_n1_hydraulic_metrics, reduce_nominal_hydraulic_metrics, solve_hazen_williams,
)
from src.physics import InfeasibleFlowError
from src.transport_feedback import HydraulicTransportFeedback


PRESSURE_TOL = 1e-4
MATERIAL_TOL = 1e-10
NUMERIC_FAILURES = (HydraulicConvergenceError, InfeasibleFlowError, torch.linalg.LinAlgError, FloatingPointError)


@dataclass(frozen=True)
class Capacity:
    nodes: int
    edges: int
    scenarios: int

    def __post_init__(self):
        if self.nodes < 2 or self.edges < 2 or self.scenarios < 1:
            raise ValueError("Invalid fixed network capacity")


class OutsideCapacity(ValueError):
    pass


@dataclass
class Score:
    objective: float | None
    deficit_m: float | None
    material_violation: float
    pressure_violation: float
    share_sum_error: float
    feasible: bool
    failure: str | None = None

    @property
    def violation(self):
        return self.pressure_violation + self.material_violation

    def rank(self):
        if self.failure:
            return (2, math.inf, math.inf)
        if self.feasible:
            return (0, self.objective, 0)
        return (1, self.violation, self.objective)


class TransportProblem:
    def __init__(self, graph, adapter, capacity):
        if graph.batch_size != 1:
            raise ValueError("DiOpt conditions one instance at a time")
        self.graph = graph
        self.adapter = adapter
        self.capacity = capacity
        self.water = isinstance(adapter, HydraulicTransportFeedback)
        self.chart = adapter.coordinates(graph)
        self.edge_indices = graph.edge_mask[0].nonzero().flatten()
        self.node_indices = graph.node_mask[0].nonzero().flatten()
        self.m = int(self.edge_indices.numel())
        self.n = int(self.node_indices.numel())
        demand = graph.demands[0] if self.water else graph.demands[0].T
        self.demands = demand[:, self.node_indices]
        self.k = self.demands.shape[0]
        if self.n > capacity.nodes or self.m > capacity.edges or (self.water and self.k > capacity.scenarios):
            raise OutsideCapacity(f"instance (nodes={self.n}, edges={self.m}, scenarios={self.k}) exceeds {capacity}")
        if self.m < 2:
            raise ValueError("Expected at least two design edges")
        self.lo = self.chart.lower[0, self.edge_indices]
        self.hi = self.chart.upper[0, self.edge_indices].clamp_max(1)
        native_scale = graph.lengths[0, self.edge_indices].double()
        # A reference chart determined solely by task inputs. x is softmax(log(base) + log ratios).
        self.base = native_scale / native_scale.sum()
        rel_lo, rel_hi = self.lo / self.base, self.hi / self.base
        self.log_range = max(float(torch.log(rel_hi.max() / rel_lo.min())), 1e-12)
        self.graph_sha256 = batch_fingerprint(graph)
        self.condition = self._condition()
        self.physical_calls = 0

    def _condition(self):
        g, c = self.graph, self.capacity
        ei, ni = self.edge_indices, self.node_indices
        edge = self.lo.new_zeros(c.edges, 7)
        node = self.lo.new_zeros(c.nodes, 4)
        remap = torch.full_like(g.node_mask[0], -1, dtype=torch.long)
        remap[ni] = torch.arange(self.n, device=ni.device)
        ends = remap[g.edge_index[0, :, ei]].sort(dim=0).values
        if (ends < 0).any():
            raise ValueError("Active edge points at padding")
        edge[:self.m, 0] = 1
        edge[:self.m, 1:3] = (ends.T + 1) / c.nodes
        edge[:self.m, 3] = g.lengths[0, ei].log()
        edge[:self.m, 4] = self.lo.log()
        node[:self.n, 0] = 1
        if self.water:
            demands = self.lo.new_zeros(c.scenarios, c.nodes)
            demands[:self.k, :self.n] = self.demands
            scenario_mask = self.lo.new_zeros(c.scenarios)
            scenario_mask[:self.k] = 1
            load = torch.cat((demands.flatten(), scenario_mask))
            edge[:self.m, 5] = g.roughness[0, ei] / 100
            edge[:self.m, 6] = g.non_bridge_mask[0, ei]
            node[:self.n, 1] = g.effective_res_mask()[0, ni]
            node[:self.n, 2] = g.effective_res_heads()[0, ni] / 100
            node[:self.n, 3] = g.effective_h_min()[0, ni] / 100
        else:
            # Mean quadratic dissipation for any fixed normal/fault graph depends on D^T D / K.
            moment = self.demands.T @ self.demands / self.k
            i, j = torch.tril_indices(self.n, self.n, device=ni.device)
            load = self.lo.new_zeros(c.nodes*(c.nodes+1)//2)
            load[:i.numel()] = moment[i, j]
        elevations = self.lo.new_zeros(c.nodes)
        if self.water and g.elevations is not None:
            elevations[:self.n] = g.elevations[0, ni] / 100
        params = self.lo.new_tensor([g.budget.item(), self.adapter.native_min,
                                     self.adapter.native_max if self.water else 0,
                                     self.adapter.gamma, self.adapter.lambda_fail, self.adapter.d_fail_ratio])
        params[0] = params[0].log()
        return torch.cat((edge.flatten(), node.flatten(), elevations, load, params))

    def decode(self, action):
        if action.shape[-1] != self.capacity.edges - 1 or not torch.isfinite(action).all():
            raise ValueError("Invalid DiOpt partial design")
        active = action[..., :self.m-1].double()
        log_ratio = torch.cat((active, torch.zeros_like(active[..., :1])), dim=-1) * self.log_range
        return torch.softmax(self.base.log() + log_ratio, dim=-1)

    def encode(self, shares):
        logs = (shares / self.base).log()
        ratios = (logs[:-1] - logs[-1]) / self.log_range
        if not torch.isfinite(ratios).all() or ratios.abs().max().item() > 1 + 1e-8:
            raise ValueError("Training label is outside the partial design chart")
        padded = shares.new_zeros(self.capacity.edges - 1)
        padded[:self.m-1] = ratios.clamp(-1, 1)
        return padded

    def physical(self, shares):
        self.physical_calls += 1
        full = self.lo.new_zeros(self.graph.edge_mask.shape)
        full[0, self.edge_indices] = shares
        native = self.chart.to_native(full)
        a = self.adapter
        if not self.water:
            out = compute_objective(native, self.graph, a.gamma, a.lambda_fail, a.d_fail_ratio,
                                    a.eps_reg, a.failure_mode)
            return out["total"].squeeze(0), shares.new_empty(0)
        sol = solve_hazen_williams(native, self.graph, call_tag="nominal")
        nom = reduce_nominal_hydraulic_metrics(sol["H"], sol["Q"], sol["dH"], self.graph,
                                               nom_head_weight=a.nom_head_weight, smooth_tau=a.smooth_tau)
        if a.lambda_fail:
            faults = compute_nonlinear_n1_resilience(
                native, self.graph, d_fail_ratio=a.d_fail_ratio, n1_head_weight=a.n1_head_weight,
                smooth_tau=a.smooth_tau, n1_h_min_offset=a.n1_h_min_offset)
        else:
            faults = empty_n1_hydraulic_metrics(nom)
        out = combine_hydraulic_objective(nom, faults, lambda_fail=a.lambda_fail)
        users = self.graph.node_mask[0] & ~self.graph.effective_res_mask()[0]
        margins = sol["H"][0, :, users] - self.graph.effective_h_min()[0, users]
        return out["total"].squeeze(0), margins.reshape(-1)

    @torch.no_grad()
    def score(self, shares):
        if shares.shape != self.lo.shape or not torch.isfinite(shares).all() or (shares <= 0).any():
            raise ValueError("Expected finite positive shares for each active edge")
        budget_error = float((shares.sum() - 1).abs())
        box = (self.lo - shares).clamp_min(0) + (shares - self.hi).clamp_min(0)
        violation = float(box.sum()) + budget_error
        try:
            obj, margins = self.physical(shares)
            if not torch.isfinite(obj) or not torch.isfinite(margins).all():
                raise FloatingPointError("Nonfinite physical solution")
        except NUMERIC_FAILURES as exc:
            return Score(None, None, violation, 0., budget_error, False, type(exc).__name__)
        deficit = float((-margins).clamp_min(0).max()) if self.water else None
        pressure = float((-margins - PRESSURE_TOL).clamp_min(0).sum())
        feasible = (float(box.max()) <= MATERIAL_TOL and budget_error <= MATERIAL_TOL
                    and (deficit is None or deficit <= PRESSURE_TOL))
        return Score(float(obj), deficit, violation, pressure, budget_error, feasible)


def training_label(problem, maxiter):
    """Constrained SLSQP on train instances; retain the best verified visited iterate."""
    start = time.perf_counter()
    calls = problem.physical_calls
    initial = problem.base.clone()
    # For heterogeneous bounds the uniform native design can lie outside its box.
    if (initial < problem.lo).any() or (initial > problem.hi).any():
        width = problem.hi - problem.lo
        initial = problem.lo + (1 - problem.lo.sum()) * width / width.sum()
    initial_score = problem.score(initial)
    if initial_score.failure:
        raise ValueError(f"Training-label start failed: {initial_score.failure}")
    scale = max(abs(initial_score.objective), 1e-12)
    best_key, best_x = initial_score.rank(), initial
    last_x, values = None, None

    def evaluate(x):
        nonlocal last_x, values, best_key, best_x
        if last_x is None or not np.array_equal(last_x, x):
            point = torch.tensor(x, dtype=torch.float64, device=initial.device, requires_grad=True)
            obj, margins = problem.physical(point)
            grad, = torch.autograd.grad(obj / scale, point, retain_graph=bool(margins.numel()))
            val = float(obj.detach())
            m = margins.detach().cpu().numpy()
            if not math.isfinite(val) or not np.isfinite(m).all() or not torch.isfinite(grad).all():
                raise FloatingPointError("Nonfinite training-label evaluation")
            # Only physically admissible iterates can become supervised targets.
            if abs(x.sum()-1) <= MATERIAL_TOL and (point >= problem.lo-MATERIAL_TOL).all() and (point <= problem.hi+MATERIAL_TOL).all():
                deficit = np.maximum(-m-PRESSURE_TOL, 0).sum()
                key = (0, val, 0) if deficit == 0 else (1, deficit, val)
                if key < best_key:
                    best_key, best_x = key, point.detach().clone()
            last_x, values = x.copy(), [val/scale, m + PRESSURE_TOL, grad.detach().cpu().numpy(),
                                         point, margins, None]
        return values

    def pressure_jacobian(x):
        state = evaluate(x)
        if state[5] is None:
            rows = [torch.autograd.grad(value, state[3], retain_graph=True)[0] for value in state[4]]
            state[5] = torch.stack(rows).detach().cpu().numpy()
        return state[5]

    constraints = [dict(type="eq", fun=lambda x: x.sum()-1, jac=lambda x: np.ones_like(x))]
    if problem.water:
        constraints.append(dict(type="ineq", fun=lambda x: evaluate(x)[1], jac=pressure_jacobian))
    try:
        with torch.enable_grad():
            result = minimize(lambda x: evaluate(x)[0], initial.cpu().numpy(), method="SLSQP",
                              jac=lambda x: evaluate(x)[2],
                              bounds=list(zip(problem.lo.cpu().numpy(), problem.hi.cpu().numpy())),
                              constraints=constraints, options={"maxiter": maxiter, "ftol": 1e-9})
            evaluate(result.x)
            status, iterations = str(result.message), int(result.nit)
    except NUMERIC_FAILURES as exc:
        status, iterations = type(exc).__name__, None
    checked = problem.score(best_x)
    return best_x, checked, dict(solver="SLSQP", status=status, iterations=iterations,
                                 physical_calls=problem.physical_calls-calls, seconds=time.perf_counter()-start)
