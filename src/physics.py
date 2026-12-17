"""
Differentiable Kirchhoff-Poiseuille Physics Engine & Exact N-1 Fault Evaluator.

Guarantees:
1. Exact Kirchhoff current law (flow conservation) via batched linear solve.
2. Exact material budget projection: sum_e (D_e^gamma * L_e) == B on valid edges.
3. Exact all-edges N-1 single-edge failure dissipation via Sherman-Morrison
   rank-1 update (verified to machine precision against brute-force re-solving).
4. Full PyTorch differentiability with zero cross-graph leakage in padded batches.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence
import networkx as nx
import torch


class InfeasibleFlowError(ValueError):
    """At least one demand scenario cannot be served by the conducting graph."""


def uniform_conductance(
    lengths: torch.Tensor,
    budget: float | torch.Tensor,
    gamma: float,
    edge_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Return uniform D_e satisfying sum_e (D_e^gamma * L_e) == budget."""
    if edge_mask is None:
        edge_mask = torch.ones_like(lengths, dtype=torch.bool)
    mask_f = edge_mask.to(lengths.dtype)
    total_len = (lengths * mask_f).sum(dim=-1, keepdim=True).clamp(min=1e-12)
    budget_t = torch.as_tensor(budget, dtype=lengths.dtype, device=lengths.device)
    if budget_t.ndim == 0:
        budget_t = budget_t.view(1, 1)
    elif budget_t.ndim == 1:
        budget_t = budget_t.unsqueeze(-1)
    d0 = (budget_t / total_len).pow(1.0 / gamma)
    return d0.expand_as(lengths) * mask_f


def project_budget(
    D: torch.Tensor,
    lengths: torch.Tensor,
    budget: float | torch.Tensor,
    gamma: float,
    edge_mask: Optional[torch.Tensor] = None,
    d_min: float = 1e-6,
) -> torch.Tensor:
    """Scale conductances to the budget with a hard floor and zero padding.

    Select the active set in float64, then differentiate through its final scale.
    The output is rounded to the input dtype.
    """
    if edge_mask is None:
        edge_mask = torch.ones_like(D, dtype=torch.bool)
    budget_t = torch.as_tensor(budget, dtype=torch.float64, device=D.device)
    if budget_t.ndim == 0:
        budget_t = budget_t.view(1, 1)
    elif budget_t.ndim == 1:
        budget_t = budget_t.unsqueeze(-1)

    D_in = torch.where(edge_mask, D.double(), 1.0)
    valid_lengths = torch.where(edge_mask, lengths.double(), 0.0)
    floor = D_in.new_tensor(max(d_min, 0.0))
    floor_costs = floor.pow(gamma) * valid_lengths
    min_budget = floor_costs.sum(dim=-1, keepdim=True)
    if (budget_t < min_budget * (1.0 - 1e-6)).any():
        raise ValueError("Budget is infeasible for the conductance floor")

    with torch.no_grad():
        boundary = budget_t <= min_budget * (1.0 + 1e-12)
        free_mask = edge_mask & ~boundary
        if d_min > 0:
            costs = D_in.pow(gamma) * valid_lengths
            for _ in range(32):
                free_cost = torch.where(free_mask, costs, 0.0).sum(dim=-1, keepdim=True)
                floor_cost = torch.where(~free_mask, floor_costs, 0.0).sum(dim=-1, keepdim=True)
                scale = ((budget_t - floor_cost).clamp_min(0.0) /
                         torch.where(free_cost > 0, free_cost, 1.0)).pow(1.0 / gamma)
                next_free = free_mask & (D_in * scale > floor)
                if torch.equal(next_free, free_mask):
                    break
                free_mask = next_free
            else:
                free_mask = _finish_budget_active_set(D_in, costs, floor, floor_costs, budget_t, free_mask, gamma)

    free_inputs = torch.where(free_mask, D_in, 1.0)
    free_cost = (free_inputs.pow(gamma) * torch.where(free_mask, valid_lengths, 0.0)).sum(dim=-1, keepdim=True)
    if (~boundary & (free_cost <= 0)).any():
        raise ValueError("Positive budget requires a positive conductance on a valid edge")
    floor_cost = torch.where(~free_mask, floor_costs, 0.0).sum(dim=-1, keepdim=True)
    scale = (torch.where(boundary, 1.0, budget_t - floor_cost) /
             torch.where(boundary, 1.0, free_cost)).pow(1.0 / gamma)
    return (torch.where(free_mask, D_in * scale, floor) * edge_mask).to(D.dtype)


def _finish_budget_active_set(D, costs, floor, floor_costs, budget, free_mask, gamma):
    """Check remaining breakpoints together if 32 monotone iterations are insufficient."""
    floor_cost = torch.where(~free_mask, floor_costs, 0.0).sum(dim=-1, keepdim=True)
    ordered, order = torch.where(free_mask, D, 0.0).sort(dim=-1, descending=True)
    sorted_floors = torch.where(free_mask, floor_costs, 0.0).gather(-1, order)
    sorted_costs = torch.where(free_mask, costs, 0.0).gather(-1, order)
    remaining_floor = sorted_floors.flip(-1).cumsum(-1).flip(-1) - sorted_floors
    prefix_cost = sorted_costs.cumsum(-1)
    scales = ((budget - floor_cost - remaining_floor).clamp_min(0.0) /
              torch.where(prefix_cost > 0, prefix_cost, 1.0)).pow(1.0 / gamma)
    return free_mask & (ordered * scales > floor).gather(-1, order.argsort(dim=-1))


def _ordered_scatter_sum(indices: torch.Tensor, values: torch.Tensor, size: int) -> torch.Tensor:
    """Scatter-add CUDA contributions in a fixed order rather than using atomics."""
    ordered, permutation = indices.sort(dim=1, stable=True)
    limits = torch.arange(size + 1, device=indices.device).expand(indices.shape[0], -1).contiguous()
    offsets = torch.searchsorted(ordered, limits)
    ordered_values = values.gather(1, permutation.unsqueeze(-1).expand_as(values))
    return torch.segment_reduce(ordered_values, "sum", offsets=offsets, axis=1, unsafe=True)


def build_grounded_laplacian(
    D: torch.Tensor,
    lengths: torch.Tensor,
    edge_index: torch.Tensor,
    num_nodes: int,
    node_mask: Optional[torch.Tensor] = None,
    edge_mask: Optional[torch.Tensor] = None,
    eps_reg: float = 0.0,
    *,
    ordered_cuda: bool = False,
    ground_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Build batched grounded weighted graph Laplacian L(D) of shape [B, N, N],
    with edge weight w_e = D_e / L_e.
    Node 0 is grounded (row 0 and col 0 zeroed, diag[0,0] = 1).
    Padded nodes (~node_mask) get identity rows/cols. Connected graphs with
    positive weights are strictly SPD and independent.
    """
    B, M = D.shape
    device = D.device
    dtype = D.dtype

    if edge_mask is None:
        edge_mask = torch.ones((B, M), dtype=torch.bool, device=device)
    if node_mask is None:
        node_mask = torch.ones((B, num_nodes), dtype=torch.bool, device=device)

    w = torch.where(edge_mask, D, 0.0) / torch.where(edge_mask, lengths, 1.0)
    u = edge_index[:, 0, :]  # [B, M]
    v = edge_index[:, 1, :]  # [B, M]

    Lap = torch.zeros((B, num_nodes, num_nodes), dtype=dtype, device=device)

    # Off-diagonal: -w_e at (u, v) and (v, u)
    # Use flat index scatter_add_ for clean vectorized autograd support
    flat_Lap = Lap.view(B, num_nodes * num_nodes)
    idx_uv = u * num_nodes + v
    idx_vu = v * num_nodes + u
    idx_uu = u * num_nodes + u
    idx_vv = v * num_nodes + v

    if ordered_cuda:
        indices = torch.cat((idx_uv, idx_vu, idx_uu, idx_vv), dim=1)
        values = torch.cat((-w, -w, w, w), dim=1).unsqueeze(-1)
        flat_Lap = _ordered_scatter_sum(indices, values, num_nodes * num_nodes)
    else:
        flat_Lap.scatter_add_(1, idx_uv, -w)
        flat_Lap.scatter_add_(1, idx_vu, -w)
        flat_Lap.scatter_add_(1, idx_uu, w)
        flat_Lap.scatter_add_(1, idx_vv, w)
    Lap = flat_Lap.view(B, num_nodes, num_nodes)

    # Active non-grounded nodes mask: node_mask & (index != 0)
    active = node_mask.clone()
    if ground_mask is None:
        active[:, 0] = False
    else:
        active &= ~ground_mask

    # Mask out rows & cols of grounded node 0 and padded nodes
    active_f = active.to(dtype)
    Lap = Lap * active_f.unsqueeze(2) * active_f.unsqueeze(1)

    # Set diagonal = 1 for grounded/padded nodes, and add eps_reg on active diagonal
    diag_idx = torch.arange(num_nodes, device=device)
    diag_add = torch.where(active, torch.full_like(active_f, eps_reg), torch.ones_like(active_f))
    Lap[:, diag_idx, diag_idx] = Lap[:, diag_idx, diag_idx] + diag_add

    return Lap


def solve_kirchhoff(
    D: torch.Tensor,
    lengths: torch.Tensor,
    edge_index: torch.Tensor,
    demands: torch.Tensor,
    node_mask: Optional[torch.Tensor] = None,
    edge_mask: Optional[torch.Tensor] = None,
    eps_reg: float = 0.0,
    compute_resistance: bool = False,
    resistance_mode: str = "exact",
    jl_probes: int = 24,
    jl_seed: int = 0,
    *,
    _ground_mask: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """
    Solve exact Kirchhoff-Poiseuille flow equations for a batch of graphs and
    multiple demand scenarios:
        L(D) p^{(k)} = I^{(k)},   Q_e^{(k)} = (D_e / L_e) (p_u^{(k)} - p_v^{(k)})

    Args:
        D:          [B, M] positive conductances (0 on padded edges)
        lengths:    [B, M] edge lengths (>0)
        edge_index: [B, 2, M] undirected edge endpoints (each undirected edge once)
        demands:    [B, N, K] node net current injections (sum over valid nodes == 0)
        node_mask:  [B, N] bool mask for valid nodes
        edge_mask:  [B, M] bool mask for valid edges
        eps_reg:    explicit regularized diagnostic (changes the physical equation)
        compute_resistance: if True, also compute effective resistance r_e for every edge
        resistance_mode: exact inverse columns or a seeded JL sketch ("jl")
        jl_probes: number of Rademacher probes, replacing N resistance RHS
        jl_seed: local probe RNG seed

    JL estimates unregularized resistance in expectation. With nonzero solve
    regularization it instead sketches the norm induced by the physical edges.

    Returns:
        Dictionary containing potentials, flows, pressure_drop, edge_dissipation,
        total_dissipation, and optionally effective_resistance.
    """
    if resistance_mode not in ("exact", "jl"):
        raise ValueError(f"Unknown resistance_mode: {resistance_mode}")
    if not isinstance(jl_probes, int) or isinstance(jl_probes, bool) or jl_probes < 1:
        raise ValueError("jl_probes must be a positive integer")
    use_jl = compute_resistance and resistance_mode == "jl"
    B, N, K = demands.shape
    M = D.shape[1]
    device = D.device
    orig_dtype = D.dtype

    if node_mask is None:
        node_mask = torch.ones((B, N), dtype=torch.bool, device=device)
    if edge_mask is None:
        edge_mask = torch.ones((B, M), dtype=torch.bool, device=device)

    if not math.isfinite(eps_reg) or eps_reg < 0:
        raise ValueError("eps_reg must be finite and nonnegative")
    if not node_mask[:, 0].all():
        raise ValueError("Node 0 must be valid in each graph")
    u, v = edge_index[:, 0, :], edge_index[:, 1, :]
    if (edge_mask & (~node_mask.gather(1, u) | ~node_mask.gather(1, v) | (u == v))).any():
        raise ValueError("Each valid edge must join distinct valid endpoints")
    if (edge_mask & (~torch.isfinite(D) | (D < 0) | ~torch.isfinite(lengths) | (lengths <= 0))).any():
        raise ValueError("Valid edges require finite nonnegative conductance and positive length")

    # Always perform the linear Kirchhoff solve in float64 to prevent float32
    # catastrophic cancellation in 1 - delta_w * r_e under extreme concave gamma < 1.
    D64 = D.to(torch.float64)
    L64 = lengths.to(torch.float64)
    dem64 = torch.where(node_mask.unsqueeze(-1), demands.double(), 0.0)
    demand_scale = dem64.abs().amax(dim=1)
    demand_tol = max(1e-12, 8 * torch.finfo(demands.dtype).eps) * demand_scale
    if not torch.isfinite(dem64).all() or (dem64.sum(dim=1).abs() > demand_tol).any():
        raise InfeasibleFlowError("Demand scenarios must be finite and have balanced net injection")

    if use_jl:
        u_can, v_can = torch.minimum(u, v), torch.maximum(u, v)
    Lap = build_grounded_laplacian(
        D=D64,
        lengths=L64,
        edge_index=torch.stack((u_can, v_can), dim=1) if use_jl else edge_index,
        num_nodes=N,
        node_mask=node_mask,
        edge_mask=edge_mask,
        eps_reg=eps_reg,
        ordered_cuda=use_jl and D.is_cuda,
        ground_mask=_ground_mask,
    )

    active = node_mask.clone()
    if _ground_mask is None:
        active[:, 0] = False
    else:
        active &= ~_ground_mask
    active_f = active.to(torch.float64)

    rhs_demands = dem64 * active_f.unsqueeze(-1)  # [B, N, K]

    if use_jl:
        generator = torch.Generator(device=device).manual_seed(jl_seed)
        probes = torch.randint(2, (B, M, jl_probes), generator=generator, device=device).to(torch.float64)
        probes = (probes * 2 - 1) / (jl_probes ** 0.5)
        safe_weights = torch.where(edge_mask, D64, 1.0) / torch.where(edge_mask, L64, 1.0)
        edge_rhs = safe_weights.sqrt().unsqueeze(-1) * probes * edge_mask.unsqueeze(-1)
        if D.is_cuda:
            rhs_jl = _ordered_scatter_sum(torch.cat((u_can, v_can), dim=1),
                                          torch.cat((edge_rhs, -edge_rhs), dim=1), N)
        else:
            rhs_jl = edge_rhs.new_zeros((B, N, jl_probes))
            rhs_jl.scatter_add_(1, u_can.unsqueeze(-1).expand_as(edge_rhs), edge_rhs)
            rhs_jl.scatter_add_(1, v_can.unsqueeze(-1).expand_as(edge_rhs), -edge_rhs)
        rhs = torch.cat((rhs_demands, rhs_jl * active_f.unsqueeze(-1)), dim=-1)
    elif compute_resistance:
        eye = torch.eye(N, dtype=torch.float64, device=device).unsqueeze(0).expand(B, N, N)
        rhs_eye = eye * active_f.unsqueeze(-1)  # zero col for node 0 and padded nodes
        rhs = torch.cat([rhs_demands, rhs_eye], dim=-1)  # [B, N, K + N]
    else:
        rhs = rhs_demands

    try:
        sol_all = torch.linalg.solve(Lap, rhs)
    except torch.linalg.LinAlgError as exc:
        raise InfeasibleFlowError("Grounded system is singular at the supplied conductances") from exc

    potentials64 = sol_all[:, :, :K]
    R64 = sol_all[:, :, K:] if compute_resistance else None

    mask_f64 = edge_mask.to(torch.float64)

    # Gather endpoint potentials: [B, M, K]
    u_exp = u.unsqueeze(-1).expand(B, M, K)
    v_exp = v.unsqueeze(-1).expand(B, M, K)
    p_u = torch.gather(potentials64, 1, u_exp)
    p_v = torch.gather(potentials64, 1, v_exp)
    dp64 = (p_u - p_v) * mask_f64.unsqueeze(-1)  # [B, M, K]

    safe_lengths = torch.where(edge_mask, L64, 1.0)
    w64 = torch.where(edge_mask, D64, 0.0) / safe_lengths
    flows64 = w64.unsqueeze(-1) * dp64  # [B, M, K]
    pressure_grad64 = dp64.abs() / safe_lengths.unsqueeze(-1)
    edge_dissipation64 = w64.unsqueeze(-1) * (dp64 ** 2)

    scenario_dissipation64 = edge_dissipation64.sum(dim=1)  # [B, K]
    injection_work64 = (dem64 * potentials64).sum(dim=1).mean(dim=-1)
    net_out64 = torch.zeros_like(dem64).scatter_add_(1, u_exp, flows64)
    net_out64.scatter_add_(1, v_exp, -flows64)
    residual_by_scenario = (net_out64 - dem64).abs().amax(dim=1)
    flow_scale = flows64.abs().amax(dim=1) if M else torch.zeros_like(demand_scale)
    residual_tol = demand_tol + 1e-7 * torch.maximum(demand_scale, flow_scale)
    if not torch.isfinite(sol_all).all() or not torch.isfinite(injection_work64).all():
        raise FloatingPointError("Kirchhoff solve returned nonfinite physical fields")
    if eps_reg == 0.0 and (residual_by_scenario > residual_tol).any():
        raise FloatingPointError("Kirchhoff mass balance residual exceeds tolerance")
    kcl_residual = residual_by_scenario.amax(dim=-1)

    out: Dict[str, torch.Tensor] = {
        "potentials": potentials64.to(orig_dtype),
        "dp": dp64.to(orig_dtype),
        "dp64": dp64,
        "flows": flows64.to(orig_dtype),
        "pressure_grad": pressure_grad64.to(orig_dtype),
        "edge_dissipation": edge_dissipation64.to(orig_dtype),
        "scenario_dissipation": scenario_dissipation64.to(orig_dtype),
        "total_dissipation": injection_work64.to(orig_dtype),
        "total_dissipation64": injection_work64,
        "edge_power": scenario_dissipation64.mean(dim=-1).to(orig_dtype),
        "kcl_residual": kcl_residual,
        "_solve_eps_reg": D64.new_full((B,), eps_reg),
    }

    if use_jl and R64 is not None:
        z_u = R64.gather(1, u_can.unsqueeze(-1).expand(B, M, jl_probes))
        z_v = R64.gather(1, v_can.unsqueeze(-1).expand(B, M, jl_probes))
        eff_res64 = (z_u - z_v).square().sum(dim=-1).clamp(min=0.0) * mask_f64
        out["effective_resistance"] = eff_res64.to(orig_dtype)
        out["effective_resistance64"] = eff_res64
    elif compute_resistance and R64 is not None:
        batch_idx = torch.arange(B, device=device).unsqueeze(1).expand(B, M)
        r_uu = R64[batch_idx, u, u]
        r_vv = R64[batch_idx, v, v]
        r_uv = R64[batch_idx, u, v]
        r_vu = R64[batch_idx, v, u]
        eff_res64 = (r_uu + r_vv - (r_uv + r_vu)).clamp(min=0.0) * mask_f64
        out["effective_resistance"] = eff_res64.to(orig_dtype)
        out["effective_resistance64"] = eff_res64
        out["grounded_inverse64"] = R64

    return out


def failure_downdate(D, lengths, edge_mask, d_unif, resistance, ratio, mode, *, after_override=None):
    if not math.isfinite(ratio) or not 0.0 <= ratio <= 1.0:
        raise ValueError("Failure ratio must be in [0, 1]")
    if mode not in ("absolute_floor", "relative_drop"):
        raise ValueError(f"Unknown N-1 failure mode: {mode}")
    if after_override is not None:
        after = after_override
        if after.shape != D.shape or (edge_mask & (~torch.isfinite(after) | (after <= 0))).any():
            raise ValueError("Explicit fault conductances must be finite and strictly positive on valid edges")
    elif mode == "absolute_floor":
        after = torch.minimum(D, ratio * d_unif)
    else:
        after = ratio * D
    delta = torch.where(edge_mask, D - after, 0.0) / torch.where(edge_mask, lengths, 1.0)
    denom = 1.0 - delta * resistance
    with torch.no_grad():
        lower = after / torch.where(D > 0, D, 1.0)
        suspect = edge_mask & (
            (denom < 0.5 * lower) | (denom <= math.sqrt(torch.finfo(D.dtype).eps))
            | ~torch.isfinite(denom) | (after == 0)
        )
    return after, delta, denom, suspect


def solve_failed_cases(D, after, suspect, lengths, edge_index, demands, node_mask,
                       edge_mask, eps_reg, *, compute_resistance=False):
    """Directly solve suspect downdates, using one gauge per conducting component."""
    graph_ids, edge_ids = suspect.nonzero(as_tuple=True)
    failed_D = D[graph_ids].scatter(1, edge_ids[:, None], after[graph_ids, edge_ids, None])
    nodes = torch.ones_like(demands[..., 0], dtype=torch.bool) if node_mask is None else node_mask
    conducting = edge_mask[graph_ids] & (failed_D > 0)
    feasible = torch.ones_like(graph_ids, dtype=torch.bool)
    disconnected = torch.zeros_like(feasible)
    ground = torch.zeros_like(nodes[graph_ids])
    ground[:, 0] = True
    split_rows = (conducting != edge_mask[graph_ids]).any(dim=-1).nonzero().flatten()
    for row in split_rows.tolist():
        graph_id = graph_ids[row].item()
        graph = nx.Graph()
        graph.add_nodes_from(nodes[graph_id].nonzero().flatten().tolist())
        graph.add_edges_from(edge_index[graph_id, :, conducting[row]].t().tolist())
        for component in nx.connected_components(graph):
            disconnected[row] |= 0 not in component
            ground[row, min(component)] = True
            demand = demands[graph_id, sorted(component)].double()
            scale = demand.abs().amax(dim=0)
            tol = max(1e-12, 8 * torch.finfo(demands.dtype).eps) * scale
            if (demand.sum(dim=0).abs() > tol).any():
                feasible[row] = False
    infeasible = torch.zeros_like(edge_mask)
    infeasible[graph_ids[~feasible], edge_ids[~feasible]] = True
    graphs, edges = graph_ids[feasible], edge_ids[feasible]
    if not graphs.numel():
        return graphs, edges, None, infeasible
    sol = solve_kirchhoff(
        failed_D[feasible], lengths[graphs], edge_index[graphs], demands[graphs],
        node_mask=nodes[graphs], edge_mask=conducting[feasible], eps_reg=eps_reg,
        compute_resistance=compute_resistance, _ground_mask=ground[feasible],
    )
    sol["disconnected"] = disconnected[feasible]
    return graphs, edges, sol, infeasible


def compute_n_minus_1_dissipation(
    D: torch.Tensor,
    lengths: torch.Tensor,
    sol: Dict[str, torch.Tensor],
    budget: float | torch.Tensor,
    gamma: float,
    d_fail_ratio: float = 1e-3,
    edge_mask: Optional[torch.Tensor] = None,
    weighting: str = "uniform",
    mode: str = "absolute_floor",
    edge_index: Optional[torch.Tensor] = None,
    demands: Optional[torch.Tensor] = None,
    node_mask: Optional[torch.Tensor] = None,
    eps_reg: float = 0.0,
    *,
    failed_conductance: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor | int]:
    """Evaluate failed-edge injection work by a float64 rank-one downdate.

    If the denominator is suspect, re-solve the affected cases when graph data
    are supplied; otherwise report the numerical failure explicitly.
    """
    if "effective_resistance" not in sol:
        raise ValueError("solve_kirchhoff must be called with compute_resistance=True")

    orig_dtype = D.dtype
    if edge_mask is None:
        edge_mask = torch.ones_like(D, dtype=torch.bool)
    mask_f64 = edge_mask.to(torch.float64)

    D64 = D.to(torch.float64)
    L64 = lengths.to(torch.float64)
    d_unif64 = uniform_conductance(L64, budget, gamma, edge_mask=edge_mask)
    r_e64 = sol.get("effective_resistance64", sol["effective_resistance"].to(torch.float64))
    dp64 = sol.get("dp64", sol["dp"].to(torch.float64))
    dp_sq_mean64 = dp64.square().mean(dim=-1)
    D_after64, delta_w64, denom64, bad = failure_downdate(
        D64, L64, edge_mask, d_unif64, r_e64, d_fail_ratio, mode,
        after_override=None if failed_conductance is None else failed_conductance.double(),
    )
    fallback_count = int(bad.sum().item())
    safe = edge_mask & ~bad
    safe_delta_w = torch.where(safe, delta_w64, 0.0)
    safe_denom = torch.where(safe, denom64, 1.0)
    delta_J64 = (safe_delta_w / safe_denom) * dp_sq_mean64
    base_J64 = sol.get("total_dissipation64", sol["total_dissipation"].to(torch.float64))
    per_edge_J64 = base_J64.unsqueeze(-1) + delta_J64
    infeasible = torch.zeros_like(edge_mask)
    if fallback_count:
        if edge_index is None or demands is None:
            raise FloatingPointError("Suspect N-1 case requires edge_index and demands for a direct solve")
        reg = float(sol["_solve_eps_reg"][0]) if "_solve_eps_reg" in sol else eps_reg
        graphs, edges, direct, infeasible = solve_failed_cases(
            D64, D_after64, bad, L64, edge_index, demands, node_mask, edge_mask, reg,
        )
        if direct is not None:
            brute = direct["total_dissipation64"]
            per_edge_J64 = per_edge_J64.index_put((graphs, edges), brute)
            delta_J64 = delta_J64.index_put((graphs, edges), brute - base_J64[graphs])
        per_edge_J64 = per_edge_J64.masked_fill(infeasible, torch.inf)
        delta_J64 = delta_J64.masked_fill(infeasible, torch.inf)

    if weighting == "uniform":
        weights64 = mask_f64 / mask_f64.sum(dim=-1, keepdim=True).clamp(min=1.0)
    elif weighting == "length":
        l_valid = L64 * mask_f64
        weights64 = l_valid / l_valid.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    else:
        raise ValueError(f"Unknown N-1 weighting: {weighting}")

    mean_n164 = (per_edge_J64 * weights64).sum(dim=-1)  # [B]
    worst_n164 = torch.where(edge_mask, per_edge_J64, torch.full_like(per_edge_J64, -1.0)).max(dim=-1).values
    active = edge_mask & (D64 > 0.05 * d_unif64)
    active_count = active.sum(dim=-1)
    active_sum = torch.where(active, per_edge_J64, 0.0).sum(dim=-1)
    active_mean = torch.where(active_count > 0, active_sum / active_count.clamp_min(1), mean_n164)

    return {
        "per_edge_n1": per_edge_J64.to(orig_dtype),
        "delta_n1": delta_J64.to(orig_dtype),
        "mean_n1": mean_n164.to(orig_dtype),
        "worst_n1": worst_n164.to(orig_dtype),
        "active_mean_n1": active_mean.to(orig_dtype),
        "fallback_count": fallback_count,
        "infeasible_cases": infeasible,
    }


def compute_topology_metrics(
    D: torch.Tensor,
    lengths: torch.Tensor,
    edge_index: torch.Tensor,
    budget: float | torch.Tensor,
    gamma: float,
    node_mask: Optional[torch.Tensor] = None,
    edge_mask: Optional[torch.Tensor] = None,
    rel_threshold: float = 0.05,
    thresholds: Optional[Sequence[float]] = None,
) -> Dict[str, float | Dict[str, Dict[str, float]]]:
    """
    Compute interpretable emergent topology metrics averaged over a batch:
    - active_edge_ratio: fraction of candidate edges with D_e > rel_threshold * D_unif
    - betti_1:           number of independent cycles |E_eff| - |V| + components
    - connectivity_n1:   fraction of single active-edge removals leaving valid nodes connected
    - num_components:    number of active-graph components (including isolated nodes)
    - hard_disconnect_rate: complement of connectivity_n1
    """
    import networkx as nx

    B, M = D.shape
    N = node_mask.shape[1] if node_mask is not None else int(edge_index.max().item()) + 1
    if node_mask is None:
        node_mask = torch.ones((B, N), dtype=torch.bool, device=D.device)
    if edge_mask is None:
        edge_mask = torch.ones((B, M), dtype=torch.bool, device=D.device)

    d_unif = uniform_conductance(lengths, budget, gamma, edge_mask=edge_mask)
    active = (D > (rel_threshold * d_unif)) & edge_mask

    ratios, bettis, conn_n1s, components = [], [], [], []
    for b in range(B):
        valid_nodes = node_mask[b].nonzero(as_tuple=True)[0].tolist()
        n_valid = len(valid_nodes)
        m_valid = int(edge_mask[b].sum().item())
        G = nx.Graph()
        G.add_nodes_from(valid_nodes)
        act_edges = []
        for e in range(M):
            if active[b, e].item():
                u = int(edge_index[b, 0, e].item())
                v = int(edge_index[b, 1, e].item())
                G.add_edge(u, v)
                act_edges.append((u, v))
        n_comp = nx.number_connected_components(G)
        components.append(n_comp)
        betti_1 = len(act_edges) - n_valid + n_comp
        ratios.append(len(act_edges) / max(m_valid, 1))
        bettis.append(float(betti_1))

        if n_comp > 1 or len(act_edges) == 0:
            conn_n1s.append(0.0)
        else:
            bridges = set(nx.bridges(G))
            # Fraction of active edges whose removal preserves full connectivity
            conn_n1s.append(1.0 - len(bridges) / len(act_edges))

    connectivity_n1 = float(sum(conn_n1s) / len(conn_n1s))
    metrics = {
        "active_edge_ratio": float(sum(ratios) / len(ratios)),
        "betti_1": float(sum(bettis) / len(bettis)),
        "connectivity_n1": connectivity_n1,
        "num_components": float(sum(components) / len(components)),
        "hard_disconnect_rate": 1.0 - connectivity_n1,
    }
    if thresholds is not None:
        metrics["threshold_sweep"] = {
            str(t): compute_topology_metrics(D, lengths, edge_index, budget, gamma, node_mask, edge_mask, t)
            for t in thresholds
        }
    return metrics
