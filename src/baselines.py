"""Hard-budget transport baselines and mechanism-aligned neural proxies.

The neural baselines are comparisons of mechanisms, not paper reproductions.
"""

from __future__ import annotations

import inspect
import math
from typing import Dict, Optional, Tuple
import networkx as nx
import torch
import torch.nn as nn

from .datasets import GraphBatch
from .physics import (
    compute_n_minus_1_dissipation,
    project_budget,
    solve_kirchhoff,
    uniform_conductance,
)


def _solve(D, batch, eps_reg, *, compute_resistance=False):
    edge_index = torch.stack(_canonical_endpoints(batch), dim=1)
    return solve_kirchhoff(
        D=D, lengths=batch.lengths, edge_index=edge_index, demands=batch.demands,
        node_mask=batch.node_mask, edge_mask=batch.edge_mask, eps_reg=eps_reg,
        compute_resistance=compute_resistance,
    )


_N1_PARAMETERS = inspect.signature(compute_n_minus_1_dissipation).parameters


def _failure_metrics(D, batch, sol, gamma, d_fail_ratio, n1_mode, eps_reg):
    optional = {
        "mode": n1_mode, "edge_index": torch.stack(_canonical_endpoints(batch), dim=1),
        "demands": batch.demands, "node_mask": batch.node_mask, "eps_reg": eps_reg,
    }
    return compute_n_minus_1_dissipation(
        D=D, lengths=batch.lengths, sol=sol, budget=batch.budget, gamma=gamma,
        d_fail_ratio=d_fail_ratio, edge_mask=batch.edge_mask, weighting="uniform",
        **{key: value for key, value in optional.items() if key in _N1_PARAMETERS},
    )


def _project(D, batch, gamma, d_min):
    return project_budget(D, batch.lengths, batch.budget, gamma, edge_mask=batch.edge_mask, d_min=d_min)


def compute_objective(
    D: torch.Tensor,
    batch: GraphBatch,
    gamma: float,
    lambda_fail: float = 0.0,
    d_fail_ratio: float = 1e-3,
    eps_reg: float = 0.0,
    n1_mode: str = "absolute_floor",
) -> Dict[str, torch.Tensor]:
    """Shared objective; N-1 fields equal nominal dissipation when the fault term is disabled."""
    sol = _solve(D, batch, eps_reg, compute_resistance=lambda_fail > 0)
    diss = sol["total_dissipation"]
    if lambda_fail > 0:
        fault = _failure_metrics(D, batch, sol, gamma, d_fail_ratio, n1_mode, eps_reg)
        n1, worst_n1 = fault["mean_n1"], fault["worst_n1"]
        active_n1 = fault.get("active_mean_n1", n1)
        total = (1.0 - lambda_fail) * diss + lambda_fail * n1
    else:
        n1 = worst_n1 = active_n1 = total = diss
    return {"total": total, "diss": diss, "n1": n1, "worst_n1": worst_n1, "active_n1": active_n1}


def _edge_rms(values):
    return torch.linalg.vector_norm(values, dim=-1) / math.sqrt(values.shape[-1])


def _edge_scale(values, edge_mask, *, rms=False):
    valid = values.masked_fill(~edge_mask, 0)
    count = edge_mask.sum(dim=-1, keepdim=True).clamp_min(1)
    scale = (torch.linalg.vector_norm(valid, dim=-1, keepdim=True) / count.sqrt()
             if rms else valid.sum(dim=-1, keepdim=True) / count)
    return scale.clamp_min(torch.finfo(values.dtype).tiny)


def _canonical_endpoints(batch):
    left, right = batch.edge_index.unbind(dim=1)
    return torch.minimum(left, right), torch.maximum(left, right)


def _degree(batch):
    left, right = _canonical_endpoints(batch)
    valid = batch.edge_mask.to(batch.lengths.dtype)
    degree = batch.lengths.new_zeros(batch.node_mask.shape)
    return degree.scatter_add_(1, left, valid).scatter_add_(1, right, valid)


def _length_features(batch):
    l_rel = batch.lengths / _edge_scale(batch.lengths, batch.edge_mask)
    return l_rel.masked_fill(~batch.edge_mask, 1)


def _activity(batch):
    return batch.demands.ne(0).any(dim=-1).to(batch.lengths.dtype)


def _static_node_and_edge_features(batch: GraphBatch) -> Tuple[torch.Tensor, torch.Tensor]:
    """Solver-free ablation inputs: relative lengths, degree, and demand activity."""
    l_rel = _length_features(batch)
    nodes = torch.stack((_degree(batch).clamp_min(1).log(), _activity(batch)), dim=-1)
    edges = torch.stack((l_rel.log(), l_rel), dim=-1)
    return nodes * batch.node_mask.unsqueeze(-1), edges * batch.edge_mask.unsqueeze(-1)


def _initial_flow_features(
    batch: GraphBatch, gamma: float, eps_reg: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return [B,N,5] node and [B,M,9] edge features from one full-OD solve."""
    D0 = run_uniform(batch, gamma)
    sol0 = _solve(D0, batch, eps_reg, compute_resistance=False)
    valid = batch.edge_mask
    flow = sol0["flows"].abs()
    diss = sol0["edge_dissipation"]
    q_mean, q_rms, q_max = flow.mean(dim=-1), _edge_rms(flow), flow.amax(dim=-1)
    diss_mean, diss_max = diss.mean(dim=-1), diss.amax(dim=-1)
    grad_rms = _edge_rms(sol0["pressure_grad"])
    q_scale = _edge_scale(q_rms, valid, rms=True)
    grad_scale = _edge_scale(grad_rms, valid, rms=True)
    diss_scale = _edge_scale(diss_mean, valid)
    l_rel = _length_features(batch)
    tiny = torch.finfo(flow.dtype).tiny
    edge = torch.stack((
        l_rel.log(), l_rel, (q_mean / q_scale).clamp_min(1e-6).log(),
        (q_rms / q_scale).clamp_min(1e-6).log(), (q_max / q_scale).clamp_min(1e-6).log(),
        flow.std(dim=-1, unbiased=False) / q_mean.clamp_min(tiny),
        (grad_rms / grad_scale).clamp_min(1e-6).log(), (diss_mean / diss_scale).clamp_min(1e-6).log(),
        diss_max / diss_mean.clamp_min(tiny),
    ), dim=-1)

    left, right = _canonical_endpoints(batch)
    degree = _degree(batch).clamp_min(1)
    node_zeros = batch.lengths.new_zeros(batch.node_mask.shape)
    q_rel = (q_rms / q_scale).masked_fill(~valid, 0)
    diss_rel = (diss_mean / diss_scale).masked_fill(~valid, 0)
    q_sum = node_zeros.scatter_add(1, left, q_rel).scatter_add(1, right, q_rel)
    diss_sum = node_zeros.scatter_add(1, left, diss_rel).scatter_add(1, right, diss_rel)
    q_peak = node_zeros.scatter_reduce(1, left, q_rel, reduce="amax").scatter_reduce(
        1, right, q_rel, reduce="amax",
    )
    node = torch.stack((q_sum / degree, diss_sum / degree, q_peak / q_sum.clamp_min(tiny),
                        degree.log(), _activity(batch)), dim=-1)
    return node * batch.node_mask.unsqueeze(-1), edge * valid.unsqueeze(-1)


def run_uniform(batch: GraphBatch, gamma: float = 1.0) -> torch.Tensor:
    return uniform_conductance(batch.lengths, batch.budget, gamma, edge_mask=batch.edge_mask)


def run_mst(batch: GraphBatch, gamma: float = 1.0, d_min: float = 1e-4) -> torch.Tensor:
    B, M = batch.lengths.shape
    D = torch.full((B, M), d_min, dtype=batch.lengths.dtype, device=batch.lengths.device)
    for b in range(B):
        n_valid = int(batch.node_mask[b].sum().item())
        G = nx.Graph()
        G.add_nodes_from(range(n_valid))
        for e in range(M):
            if batch.edge_mask[b, e].item():
                u = int(batch.edge_index[b, 0, e].item())
                v = int(batch.edge_index[b, 1, e].item())
                G.add_edge(u, v, weight=float(batch.lengths[b, e].item()), eid=e)
        mst = nx.minimum_spanning_tree(G, weight="weight")
        for _, _, data in mst.edges(data=True):
            D[b, data["eid"]] = 1.0
    return project_budget(D, batch.lengths, batch.budget, gamma, edge_mask=batch.edge_mask, d_min=d_min)


# ---------------------------------------------------------------------------
# 3. Tuned Classical / Multi-Commodity Physarum ODE (Tero 2007/2010; Lonardi & De Bacco 2021/2024)
# ---------------------------------------------------------------------------

def run_physarum_ode(
    batch: GraphBatch,
    gamma: float = 1.0,
    mu: float = 1.0,
    alpha: float = 1.0,
    dt: float = 0.5,
    num_steps: int = 40,
    d_min: float = 1e-4,
    eps_reg: float = 0.0,
) -> torch.Tensor:
    """
    Multi-commodity Physarum / Dynamical Optimal Transport ODE (Tero 2007/2010;
    Lonardi, Facca, Putti, De Bacco PRR 2021 / arXiv:2405.02052):
        D_e^{t+1} = D_e^t + dt * ( (rms_k |Q_{e,k}|)^mu - alpha * D_e^t )
    followed by exact material budget projection at every step.
    """
    D = run_uniform(batch, gamma)
    for _ in range(num_steps):
        q_rms = _edge_rms(_solve(D, batch, eps_reg)["flows"])
        q_norm = q_rms / _edge_scale(q_rms, batch.edge_mask, rms=True)
        D = _project(D + dt * (q_norm.pow(mu) - alpha * D), batch, gamma, d_min)
    return D


def grid_search_physarum_ode(
    val_batch: GraphBatch,
    gamma: float,
    lambda_fail: float,
    d_fail_ratio: float = 1e-3,
    eps_reg: float = 0.0,
) -> Dict[str, float]:
    """Fair validation-set hyperparameter search for classical/multi-commodity Physarum ODE."""
    best_cfg = None
    best_score = float("inf")
    with torch.no_grad():
        for mu in sorted({0.75, 1.0, 1.25, 1.5, 1.75, 2.0, round(2.0 / (1.0 + gamma), 4)}):
            for dt in [0.25, 0.5]:
                for num_steps in [20, 50, 100]:
                    D = run_physarum_ode(
                        val_batch, gamma=gamma, mu=mu, alpha=1.0, dt=dt, num_steps=num_steps, eps_reg=eps_reg
                    )
                    score = compute_objective(
                        D, val_batch, gamma=gamma, lambda_fail=lambda_fail,
                        d_fail_ratio=d_fail_ratio, eps_reg=eps_reg,
                    )["total"].mean().item()
                    if score < best_score:
                        best_score = score
                        best_cfg = {"mu": mu, "alpha": 1.0, "dt": dt, "num_steps": num_steps, "val_obj": score}
    return best_cfg  # type: ignore


def run_physarum_fixed_point(
    batch: GraphBatch,
    gamma: float = 1.0,
    damping: float = 0.5,
    num_steps: int = 50,
    d_min: float = 1e-4,
    eps_reg: float = 0.0,
) -> torch.Tensor:
    """Damped budget-normalized Lonardi et al. multicommodity fixed-point update."""
    D = run_uniform(batch, gamma)
    for _ in range(num_steps):
        q_rms = _edge_rms(_solve(D, batch, eps_reg)["flows"])
        weights = q_rms.pow(2.0 / (1.0 + gamma))
        target = _project(torch.where(weights.any(dim=-1, keepdim=True), weights, D), batch, gamma, d_min)
        D = _project((1.0 - damping) * D + damping * target, batch, gamma, d_min)
    return D


def run_fault_aware_ode(
    batch: GraphBatch,
    gamma: float = 1.0,
    lambda_fail: float = 0.5,
    d_fail_ratio: float = 1e-3,
    mu: float = 1.25,
    beta_n1: float = 1.0,
    beta_lev: float = 0.0,
    dt: float = 0.5,
    num_steps: int = 50,
    d_min: float = 1e-4,
    eps_reg: float = 0.0,
) -> torch.Tensor:
    """Analytic adaptation with leverage and relative-drop N-1 impact when supported.

    Relative-drop matches the neural impact feature up to a constant that
    cancels on normalization. Legacy physics only supports absolute-floor impact.
    """
    D = run_uniform(batch, gamma)
    for _ in range(num_steps):
        sol = _solve(D, batch, eps_reg, compute_resistance=True)
        q_rms = _edge_rms(sol["flows"])
        delta_n1 = _failure_metrics(D, batch, sol, gamma, d_fail_ratio, "relative_drop", eps_reg)["delta_n1"]
        leverage = (D / batch.lengths * sol["effective_resistance"]).clamp(0, 1)
        q_norm = q_rms / _edge_scale(q_rms, batch.edge_mask, rms=True)
        n1_norm = delta_n1 / _edge_scale(delta_n1, batch.edge_mask)
        drive = (1.0 - lambda_fail) * q_norm.pow(mu) + lambda_fail * beta_n1 * n1_norm.pow(mu / 2.0)
        drive = drive * (-beta_lev * leverage).exp()
        D = _project(D + dt * (drive - D), batch, gamma, d_min)
    return D


@torch.no_grad()
def grid_search_fault_aware_ode(
    val_batch: GraphBatch, gamma: float, lambda_fail: float, d_fail_ratio: float = 1e-3,
    eps_reg: float = 0.0,
) -> Dict[str, float]:
    """Tune the analytic comparator by mean validation objective only."""
    best = {"val_obj": float("inf")}
    step_targets = (20, 50, 100)
    max_steps = max(step_targets)
    for mu in sorted({0.75, 1.0, 1.25, 1.5, 1.75, 2.0, round(2.0 / (1.0 + gamma), 4)}):
        for beta_n1 in (0.0, 0.5, 1.0, 2.0):
            for beta_lev in (0.0, 0.5, 1.0):
                D = run_uniform(val_batch, gamma)
                for step in range(1, max_steps + 1):
                    sol = _solve(D, val_batch, eps_reg, compute_resistance=True)
                    q_rms = _edge_rms(sol["flows"])
                    delta_n1 = _failure_metrics(D, val_batch, sol, gamma, d_fail_ratio, "relative_drop", eps_reg)["delta_n1"]
                    leverage = (D / val_batch.lengths * sol["effective_resistance"]).clamp(0, 1)
                    q_norm = q_rms / _edge_scale(q_rms, val_batch.edge_mask, rms=True)
                    n1_norm = delta_n1 / _edge_scale(delta_n1, val_batch.edge_mask)
                    drive = (1.0 - lambda_fail) * q_norm.pow(mu) + lambda_fail * beta_n1 * n1_norm.pow(mu / 2.0)
                    drive = drive * (-beta_lev * leverage).exp()
                    D = _project(D + 0.5 * (drive - D), val_batch, gamma, 1e-4)
                    if step in step_targets:
                        score = compute_objective(D, val_batch, gamma, lambda_fail, d_fail_ratio, eps_reg)["total"].mean().item()
                        if score < best["val_obj"]:
                            best = {"mu": mu, "beta_n1": beta_n1, "beta_lev": beta_lev, "num_steps": step, "val_obj": score}
    return best


# ---------------------------------------------------------------------------
# Shared Symmetric Edge-Node Message Passing Block
# ---------------------------------------------------------------------------

class SymmetricEdgeMPBlock(nn.Module):
    """Symmetric undirected edge-node message passing layer (permutation & u<->v equivariant)."""

    def __init__(self, hidden_dim: int, update_nodes: bool = True):
        super().__init__()
        self.update_nodes = update_nodes
        self.edge_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.edge_norm = nn.LayerNorm(hidden_dim)
        if update_nodes:
            self.node_mlp = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.node_norm = nn.LayerNorm(hidden_dim)
        else:
            self.node_mlp = None
            self.node_norm = None

    def forward(
        self,
        h_v: torch.Tensor,
        h_e: torch.Tensor,
        edge_index: torch.Tensor,
        node_mask: torch.Tensor,
        edge_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, M, H = h_e.shape
        N = h_v.shape[1]
        emask_f = edge_mask.to(h_e.dtype)
        nmask_f = node_mask.to(h_v.dtype)

        first, second = edge_index.unbind(dim=1)
        u, v = torch.minimum(first, second), torch.maximum(first, second)
        u_exp = u.unsqueeze(-1).expand(B, M, H)
        v_exp = v.unsqueeze(-1).expand(B, M, H)

        hu = torch.gather(h_v, 1, u_exp)
        hv = torch.gather(h_v, 1, v_exp)
        e_in = torch.cat([h_e, 0.5 * (hu + hv), (hu - hv).abs()], dim=-1)
        h_e_new = self.edge_norm(h_e + self.edge_mlp(e_in)) * emask_f.unsqueeze(-1)

        if not self.update_nodes or self.node_mlp is None or self.node_norm is None:
            return h_v, h_e_new

        # Aggregate edge messages back to incident nodes (degree-normalized mean)
        agg = torch.zeros_like(h_v)
        deg = torch.zeros((B, N, 1), dtype=h_v.dtype, device=h_v.device)
        agg.scatter_add_(1, u_exp, h_e_new)
        agg.scatter_add_(1, v_exp, h_e_new)
        deg.scatter_add_(1, u.unsqueeze(-1), emask_f.unsqueeze(-1))
        deg.scatter_add_(1, v.unsqueeze(-1), emask_f.unsqueeze(-1))
        agg = agg / deg.clamp(min=1.0)

        h_v_new = self.node_norm(h_v + self.node_mlp(torch.cat([h_v, agg], dim=-1))) * nmask_f.unsqueeze(-1)
        return h_v_new, h_e_new


class OneShotProjectedGNN(nn.Module):
    """Mechanism-aligned hard-projection proxy with full-OD inputs by default."""

    def __init__(self, hidden_dim: int = 64, num_layers: int = 6, d_min: float = 1e-4,
                 use_initial_flow: bool = True, logit_scale: float = 8.0, eps_reg: float = 0.0):
        super().__init__()
        self.d_min = d_min
        self.use_initial_flow = use_initial_flow
        self.logit_scale = logit_scale
        self.eps_reg = eps_reg
        self.node_enc = nn.Linear(5 if use_initial_flow else 2, hidden_dim)
        self.edge_enc = nn.Linear(9 if use_initial_flow else 2, hidden_dim)
        self.blocks = nn.ModuleList(
            SymmetricEdgeMPBlock(hidden_dim, update_nodes=i < num_layers - 1) for i in range(num_layers)
        )
        self.head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1))

    def forward(self, batch: GraphBatch, gamma: float = 1.0) -> torch.Tensor:
        nf, ef = (_initial_flow_features(batch, gamma, self.eps_reg) if self.use_initial_flow
                  else _static_node_and_edge_features(batch))
        h_v = self.node_enc(nf) * batch.node_mask.unsqueeze(-1)
        h_e = self.edge_enc(ef) * batch.edge_mask.unsqueeze(-1)
        for block in self.blocks:
            h_v, h_e = block(h_v, h_e, batch.edge_index, batch.node_mask, batch.edge_mask)
        logits = self.logit_scale * torch.tanh(self.head(h_e).squeeze(-1))
        return _project(logits.exp(), batch, gamma, self.d_min)


class FeasibilitySeekingGNN(nn.Module):
    """Mechanism-aligned first-order refinement proxy with per-graph monotone acceptance.

    `num_solves` counts batched solver calls, including the optional initializer;
    a damped retry is a call on only the rejected subbatch.
    """

    def __init__(self, hidden_dim: int = 64, num_layers: int = 4, corr_steps: int = 5,
                 init_step_size: float = 0.2, d_min: float = 1e-4, eps_reg: float = 0.0,
                 use_initial_flow: bool = True):
        super().__init__()
        self.backbone = OneShotProjectedGNN(hidden_dim, num_layers, d_min, use_initial_flow, eps_reg=eps_reg)
        self.corr_steps = corr_steps
        self.log_lr = nn.Parameter(torch.full((max(1, corr_steps),), math.log(init_step_size)))
        self.d_min = d_min
        self.eps_reg = eps_reg
        self.last_stats = {}

    def forward(self, batch: GraphBatch, gamma: float = 1.0, lambda_fail: float = 0.0,
                d_fail_ratio: float = 1e-3, corr_steps: Optional[int] = None) -> torch.Tensor:
        steps = self.corr_steps if corr_steps is None else corr_steps
        if steps < 0:
            raise ValueError("corr_steps must be nonnegative")
        outer_grad = torch.is_grad_enabled()
        D = self.backbone(batch, gamma=gamma)
        num_solves = int(self.backbone.use_initial_flow)
        count = batch.edge_mask.sum(dim=-1, keepdim=True).clamp_min(1)
        accepted = 0

        def objective(candidate, graphs=batch):
            nonlocal num_solves
            num_solves += 1
            return compute_objective(candidate, graphs, gamma, lambda_fail, d_fail_ratio, self.eps_reg)["total"]

        with torch.no_grad():
            cur_obj = objective(D)
            backbone_mean = cur_obj.mean().item()

        with torch.enable_grad():
            for step_index in range(steps):
                probe = D.detach().requires_grad_(True)
                grad_D, = torch.autograd.grad(objective(probe).sum(), probe)
                grad = _budget_log_gradient(probe.detach(), grad_D, batch.lengths, gamma)
                grad_rms = (grad.square().sum(dim=-1, keepdim=True) / count + 1e-12).sqrt()
                direction = (grad / grad_rms).clamp(-3.0, 3.0)
                idx = min(step_index, self.log_lr.numel() - 1)
                step = self.log_lr[idx].exp().clamp(1e-3, 1.0)
                candidate = _project(D * (-step * direction).exp(), batch, gamma, self.d_min)
                with torch.no_grad():
                    cand_obj = objective(candidate)
                    accept = torch.isfinite(cand_obj) & (cand_obj < cur_obj)
                    reject_idx = (~accept).nonzero(as_tuple=True)[0]
                if reject_idx.numel():
                    rejected = batch.slice(reject_idx)
                    damped = _project(D[reject_idx] * (-0.25 * step * direction[reject_idx]).exp(),
                                      rejected, gamma, self.d_min)
                    with torch.no_grad():
                        damped_obj = objective(damped, rejected)
                        retry = torch.isfinite(damped_obj) & (damped_obj < cur_obj[reject_idx])
                        accept[reject_idx] = retry
                        cand_obj[reject_idx] = damped_obj
                    candidate = candidate.index_copy(0, reject_idx, damped)
                D = torch.where(accept.unsqueeze(-1), candidate, D)
                cur_obj = torch.where(accept, cand_obj, cur_obj)
                accepted += int(accept.sum())

        self.last_stats = {
            "backbone_obj_mean": backbone_mean,
            "final_obj_mean": cur_obj.mean().item(),
            "accept_rate": accepted / (steps * batch.batch_size) if steps else 0.0,
            "num_solves": num_solves,
        }
        return D if outer_grad else D.detach()


class UnrolledPrimalDualGNN(nn.Module):
    """Primal-dual unrolling proxy with signed, commodity-wise flux and dual states."""

    def __init__(self, hidden_dim: int = 48, num_steps: int = 15, d_min: float = 1e-4):
        super().__init__()
        self.num_steps = num_steps
        self.d_min = d_min
        self.node_enc = nn.Linear(5, hidden_dim)
        self.edge_enc = nn.Linear(9, hidden_dim)
        self.dual_gate = nn.Sequential(nn.Linear(3, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1))
        self.flow_gate = nn.Sequential(nn.Linear(3 * hidden_dim + 1, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1))
        self.primal_net = nn.Sequential(nn.Linear(3 * hidden_dim + 3, hidden_dim), nn.SiLU(),
                                        nn.Linear(hidden_dim, hidden_dim + 1))

    def forward(self, batch: GraphBatch, gamma: float = 1.0, num_steps: Optional[int] = None) -> torch.Tensor:
        steps = self.num_steps if num_steps is None else num_steps
        nf, ef = _initial_flow_features(batch, gamma)
        h_v = self.node_enc(nf) * batch.node_mask.unsqueeze(-1)
        h_e = self.edge_enc(ef) * batch.edge_mask.unsqueeze(-1)
        D = D0 = run_uniform(batch, gamma)
        log_D0 = D0.clamp_min(1e-12).log()
        lam = torch.zeros_like(batch.demands)
        q_hat = batch.demands.new_zeros((*batch.lengths.shape, batch.demands.shape[-1]))
        u, v = batch.edge_index.unbind(dim=1)
        left, right = _canonical_endpoints(batch)
        sign = torch.where(u <= v, 1, -1).unsqueeze(-1)
        l_rel = _length_features(batch).unsqueeze(-1)
        degree = _degree(batch).clamp_min(1)
        u_k, v_k, left_k, right_k = (endpoint.unsqueeze(-1).expand_as(q_hat) for endpoint in (u, v, left, right))
        h_u, h_v_endpoint = (h_v.gather(1, endpoint.unsqueeze(-1).expand_as(h_e)) for endpoint in (u, v))
        pair = (0.5 * (h_u + h_v_endpoint), (h_u - h_v_endpoint).abs())
        beta_q = 0.5

        for _ in range(steps):
            canonical_q = sign * q_hat
            res = torch.zeros_like(lam).scatter_add_(1, left_k, canonical_q).scatter_add_(1, right_k, -canonical_q)
            res = (res - batch.demands) * batch.node_mask.unsqueeze(-1)
            node_summary = torch.stack((_edge_rms(res), _edge_rms(lam), degree.log()), dim=-1)
            step_dual = 0.5 * self.dual_gate(node_summary).sigmoid() / degree.unsqueeze(-1)
            lam = lam + step_dual * res

            log_d = (D.clamp_min(1e-12).log() - log_D0).unsqueeze(-1)
            symmetric = torch.cat((h_e, *pair, log_d), dim=-1)
            g_flow = 0.2 * self.flow_gate(symmetric).sigmoid()
            d_lam_signed = (lam.gather(1, u_k) - lam.gather(1, v_k)) / l_rel
            q_hat = ((1 - beta_q) * q_hat + beta_q * g_flow * d_lam_signed) * batch.edge_mask.unsqueeze(-1)
            summary = torch.stack((_edge_rms(q_hat), _edge_rms(d_lam_signed)), dim=-1)
            update = self.primal_net(torch.cat((symmetric, summary), dim=-1))
            h_e = (h_e + 0.5 * update[..., :-1].tanh()) * batch.edge_mask.unsqueeze(-1)
            D = _project(D * (0.75 * update[..., -1].tanh()).exp(), batch, gamma, self.d_min)
        return D


class PureEdgeGNCA(nn.Module):
    """Edge cellular automaton proxy; no Kirchhoff solves inside the recurrent rollout."""

    def __init__(self, hidden_dim: int = 64, num_steps: int = 15, dt: float = 0.5,
                 max_rate: float = 2.0, d_min: float = 1e-4, use_initial_flow: bool = True,
                 eps_reg: float = 0.0):
        super().__init__()
        self.num_steps = num_steps
        self.dt = dt
        self.max_rate = max_rate
        self.d_min = d_min
        self.use_initial_flow = use_initial_flow
        self.eps_reg = eps_reg
        self.node_enc = nn.Linear(5 if use_initial_flow else 2, hidden_dim)
        self.edge_enc = nn.Linear(9 if use_initial_flow else 2, hidden_dim)
        self.conductance_enc = nn.Linear(1, hidden_dim, bias=False)
        self.cell = SymmetricEdgeMPBlock(hidden_dim)
        self.rate_head = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.rate_head.bias)
        nn.init.normal_(self.rate_head.weight, mean=0.0, std=0.02)

    def forward(self, batch: GraphBatch, gamma: float = 1.0, num_steps: Optional[int] = None) -> torch.Tensor:
        steps = self.num_steps if num_steps is None else num_steps
        nf, ef = (_initial_flow_features(batch, gamma, self.eps_reg) if self.use_initial_flow
                  else _static_node_and_edge_features(batch))
        h_v = self.node_enc(nf) * batch.node_mask.unsqueeze(-1)
        h_e = self.edge_enc(ef) * batch.edge_mask.unsqueeze(-1)
        D = D0 = run_uniform(batch, gamma)
        for _ in range(steps):
            log_d = (D.clamp_min(1e-12).log() - D0.clamp_min(1e-12).log()).unsqueeze(-1)
            h_v, h_e = self.cell(h_v, h_e + self.conductance_enc(log_d), batch.edge_index,
                                 batch.node_mask, batch.edge_mask)
            rate = self.max_rate * self.rate_head(h_e).squeeze(-1).tanh()
            D = _project(D * (self.dt * rate).exp(), batch, gamma, self.d_min)
        return D


def _budget_log_gradient(D, grad_D, lengths, gamma):
    """Gradient of scale normalization before activation of the hard floor."""
    log_grad = D * grad_D
    cost = D.pow(gamma) * lengths
    return log_grad - cost * (log_grad.sum(dim=-1, keepdim=True) / cost.sum(dim=-1, keepdim=True))


def _refine(start, batch, gamma, lambda_fail, d_fail_ratio, steps, lr, d_min, eps_reg):
    if steps < 0:
        raise ValueError("steps must be nonnegative")
    D = best_D = start.detach()
    best_obj = D.new_full((batch.batch_size,), torch.inf)
    mean = torch.zeros_like(D)
    variance = torch.zeros_like(D)
    for index in range(steps + 1):
        with torch.set_grad_enabled(index < steps):
            probe = D.detach().requires_grad_(index < steps)
            obj = compute_objective(probe, batch, gamma, lambda_fail, d_fail_ratio, eps_reg)["total"]
            if index < steps:
                grad_D, = torch.autograd.grad(obj.sum(), probe)
        with torch.no_grad():
            better = torch.isfinite(obj) & (obj < best_obj)
            best_D = torch.where(better.unsqueeze(-1), D, best_D)
            best_obj = torch.where(better, obj, best_obj)
            if index < steps:
                grad = _budget_log_gradient(D, grad_D, batch.lengths, gamma)
                mean = 0.9 * mean + 0.1 * grad
                variance = 0.999 * variance + 0.001 * grad.square()
                mean_hat = mean / (1 - 0.9 ** (index + 1))
                std_hat = (variance / (1 - 0.999 ** (index + 1))).sqrt()
                step_size = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * index / steps)))
                D = _project(D * (-step_size * mean_hat / (std_hat + 1e-8)).clamp(-20, 20).exp(),
                             batch, gamma, d_min)
    return best_D, best_obj


def run_projected_mirror_descent(
    batch: GraphBatch,
    gamma: float = 1.0,
    lambda_fail: float = 0.0,
    d_fail_ratio: float = 1e-3,
    steps: int = 15,
    lr: float = 0.25,
    d_min: float = 1e-4,
    eps_reg: float = 0.0,
    init_D: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Log-space projected Adam; scores the start and each of the `steps` updates."""
    with torch.no_grad():
        start = run_uniform(batch, gamma) if init_D is None else _project(init_D, batch, gamma, d_min)
    return _refine(start, batch, gamma, lambda_fail, d_fail_ratio, steps, lr, d_min, eps_reg)[0]


def run_best_known_reference(
    batch: GraphBatch,
    gamma: float = 1.0,
    lambda_fail: float = 0.0,
    d_fail_ratio: float = 1e-3,
    steps: int = 800,
    lr: float = 0.12,
    d_min: float = 1e-4,
    eps_reg: float = 0.0,
    ode_cfg: Optional[dict] = None,
) -> Tuple[torch.Tensor, dict]:
    """Best observed feasible iterate across four starts, not a global optimality claim.

    Pass the validation-selected `ode_cfg` for a tuned warm start. Without it,
    use the default ODE settings. `best_obj` contains the winning per-graph scores.
    """
    with torch.no_grad():
        uniform = run_uniform(batch, gamma)
        ode_options = {key: value for key, value in (ode_cfg or {}).items() if key in {"mu", "alpha", "dt", "num_steps"}}
        ode = run_physarum_ode(batch, gamma, d_min=d_min, eps_reg=eps_reg, **ode_options)
        rng = torch.Generator(device=uniform.device).manual_seed(2718)
        starts = {"uniform": uniform, "ode": ode}
        for index in range(2):
            noise = torch.randn(uniform.shape, generator=rng, device=uniform.device, dtype=uniform.dtype)
            starts[f"perturbed_{index + 1}"] = _project(uniform * noise.exp(), batch, gamma, d_min)
    best_D = uniform
    best_obj = uniform.new_full((batch.batch_size,), torch.inf)
    winner = torch.zeros_like(best_obj, dtype=torch.long)
    for index, start in enumerate(starts.values()):
        refined, score = _refine(start, batch, gamma, lambda_fail, d_fail_ratio, steps, lr, d_min, eps_reg)
        improved = score < best_obj
        best_obj = torch.where(improved, score, best_obj)
        best_D = torch.where(improved.unsqueeze(-1), refined, best_D)
        winner = torch.where(improved, index, winner)

    with torch.enable_grad():
        probe = best_D.detach().requires_grad_(True)
        obj = compute_objective(probe, batch, gamma, lambda_fail, d_fail_ratio, eps_reg)["total"]
        grad, = torch.autograd.grad(obj.sum(), probe)
    with torch.no_grad():
        normal = gamma * best_D.to(torch.float64).masked_fill(~batch.edge_mask, 1).pow(gamma - 1) * batch.lengths
        normal = normal.masked_fill(~batch.edge_mask, 0)
        grad = grad.to(torch.float64).masked_fill(~batch.edge_mask, 0)
        unit_normal = normal / torch.linalg.vector_norm(normal, dim=-1, keepdim=True)
        tangent_grad = grad - unit_normal * (grad * unit_normal).sum(dim=-1, keepdim=True)
        info = {
            "best_start_counts": {name: int((winner == index).sum()) for index, name in enumerate(starts)},
            "mean_proj_grad_norm": torch.linalg.vector_norm(tangent_grad, dim=-1).mean().item(),
            "best_obj": best_obj,
        }
    return best_D, info


def run_direct_adam_oracle(
    batch: GraphBatch,
    gamma: float = 1.0,
    lambda_fail: float = 0.0,
    d_fail_ratio: float = 1e-3,
    steps: int = 400,
    lr: float = 0.12,
    d_min: float = 1e-4,
    eps_reg: float = 0.0,
) -> torch.Tensor:
    """Legacy tensor-returning wrapper for the best-known feasible reference."""
    return run_best_known_reference(batch, gamma, lambda_fail, d_fail_ratio, steps, lr, d_min, eps_reg)[0]
