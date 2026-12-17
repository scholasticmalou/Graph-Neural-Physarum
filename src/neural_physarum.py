"""
Differentiable Neural Physarum with a shared edgewise, orientation-invariant MLP.

The Kirchhoff solve, graph-scale feature normalization, and budget projection
are graph-level operations. Optional effective resistance (used by leverage or
N-1 impact) is also graph-level and uses a dense O(N^3) solve.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn

from .datasets import GraphBatch
from .physics import project_budget, solve_kirchhoff, uniform_conductance


def extract_local_edge_features(
    D: torch.Tensor,
    lengths: torch.Tensor,
    edge_index: torch.Tensor,
    demands: torch.Tensor,
    sol: Dict[str, torch.Tensor],
    node_mask: torch.Tensor,
    edge_mask: torch.Tensor,
    use_1hop: bool = False,
    use_leverage: bool = False,
    use_n1_impact: bool = False,
) -> torch.Tensor:
    """
    Construct dimensionless, orientation-invariant edge features phi_e.

    Returns:
        phi: [B, M, feat_dim] (zero on padded edges)
    """
    B, M = D.shape
    N = demands.shape[1]
    dtype = D.dtype
    device = D.device
    mask_f = edge_mask.to(dtype)
    eps = 1e-6

    n_valid_edges = mask_f.sum(dim=-1, keepdim=True).clamp(min=1.0)  # [B, 1]

    # Graph-level dimensionless scales (for scale invariance across N=20 -> 50 -> 100)
    d_mean = (D * mask_f).sum(dim=-1, keepdim=True) / n_valid_edges
    l_mean = (lengths * mask_f).sum(dim=-1, keepdim=True) / n_valid_edges

    q_abs = sol["flows"].abs()  # [B, M, K]
    q_mean = q_abs.mean(dim=-1)  # [B, M]
    q_rms = torch.sqrt((sol["flows"] ** 2).mean(dim=-1).clamp(min=1e-16))  # [B, M]
    q_max = q_abs.max(dim=-1).values  # [B, M]
    q_std = q_abs.std(dim=-1, unbiased=False)  # [B, M]

    q_scale = torch.sqrt(((q_rms ** 2) * mask_f).sum(dim=-1, keepdim=True) / n_valid_edges + 1e-12)

    grad_rms = torch.sqrt((sol["pressure_grad"] ** 2).mean(dim=-1).clamp(min=1e-16))
    grad_scale = torch.sqrt(((grad_rms ** 2) * mask_f).sum(dim=-1, keepdim=True) / n_valid_edges + 1e-12)

    diss_mean = sol["edge_dissipation"].mean(dim=-1)  # [B, M]
    diss_max = sol["edge_dissipation"].max(dim=-1).values  # [B, M]
    diss_scale = ((diss_mean * mask_f).sum(dim=-1, keepdim=True) / n_valid_edges).clamp(min=1e-12)

    # 10 pure 0-hop dimensionless local edge features
    f0 = torch.log((D / d_mean.clamp(min=eps)).clamp(min=1e-5))
    f1 = torch.log((lengths / l_mean.clamp(min=eps)).clamp(min=1e-5))
    f2 = torch.log((q_mean / q_scale).clamp(min=1e-5))
    f3 = torch.log((q_rms / q_scale).clamp(min=1e-5))
    f4 = torch.log((q_max / q_scale).clamp(min=1e-5))
    f5 = (q_std / (q_mean + 1e-4 * q_scale)).clamp(max=10.0)
    f6 = (q_max / (q_mean + 1e-4 * q_scale)).clamp(max=20.0)
    f7 = torch.log((grad_rms / grad_scale).clamp(min=1e-5))
    f8 = torch.log((diss_mean / diss_scale).clamp(min=1e-5))
    f9 = (diss_max / (diss_mean + 1e-4 * diss_scale)).clamp(max=20.0)

    feats = [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9]

    if use_1hop:
        # 1-hop symmetric endpoint neighborhood summary (crucial for local redundancy awareness):
        # Each node aggregates only incident conductance, flow, and dissipation.
        u = edge_index[:, 0, :]  # [B, M]
        v = edge_index[:, 1, :]  # [B, M]

        deg = torch.zeros((B, N), dtype=dtype, device=device)
        d_sum_node = torch.zeros((B, N), dtype=dtype, device=device)
        q_sum_node = torch.zeros((B, N), dtype=dtype, device=device)
        diss_sum_node = torch.zeros((B, N), dtype=dtype, device=device)

        deg.scatter_add_(1, u, mask_f)
        deg.scatter_add_(1, v, mask_f)
        deg_safe = deg.clamp(min=1.0)

        d_norm_e = (D / d_mean.clamp(min=eps)) * mask_f
        q_norm_e = (q_rms / q_scale) * mask_f
        diss_norm_e = (diss_mean / diss_scale) * mask_f

        d_sum_node.scatter_add_(1, u, d_norm_e)
        d_sum_node.scatter_add_(1, v, d_norm_e)
        q_sum_node.scatter_add_(1, u, q_norm_e)
        q_sum_node.scatter_add_(1, v, q_norm_e)
        diss_sum_node.scatter_add_(1, u, diss_norm_e)
        diss_sum_node.scatter_add_(1, v, diss_norm_e)

        # Also track max incident conductance per node via out-of-place scatter_reduce
        # so an edge knows its share of endpoint capacity (local bridge/redundancy cue!)
        d_max_init = torch.zeros((B, N), dtype=dtype, device=device)
        d_max_u = d_max_init.scatter_reduce(1, u, d_norm_e, reduce="amax", include_self=True)
        d_max_node = d_max_u.scatter_reduce(1, v, d_norm_e, reduce="amax", include_self=True)

        # Four dynamic, dimensionless node statistics; no static demand feature.
        # Per-node local summary [B, N, 4]
        node_summary = torch.stack(
            [
                torch.log((d_sum_node / deg_safe).clamp(min=1e-5)),
                torch.log((q_sum_node / deg_safe).clamp(min=1e-5)),
                torch.log((diss_sum_node / deg_safe).clamp(min=1e-5)),
                (d_max_node / d_sum_node.clamp(min=eps)).clamp(0.0, 1.0),  # concentration at endpoint
            ],
            dim=-1,
        )

        # Gather endpoint summaries symmetrically: (u+v)/2 and |u-v|
        u_exp = u.unsqueeze(-1).expand(B, M, 4)
        v_exp = v.unsqueeze(-1).expand(B, M, 4)
        nu = torch.gather(node_summary, 1, u_exp)
        nv = torch.gather(node_summary, 1, v_exp)

        sym_mean = 0.5 * (nu + nv)  # [B, M, 4]
        sym_diff = (nu - nv).abs()  # [B, M, 4]

        # Edge's own fraction of incident conductance at each endpoint (symmetric min & max!)
        d_sum_u = torch.gather(d_sum_node, 1, u).clamp(min=eps)
        d_sum_v = torch.gather(d_sum_node, 1, v).clamp(min=eps)
        share_u = (d_norm_e / d_sum_u).clamp(0.0, 1.0)
        share_v = (d_norm_e / d_sum_v).clamp(0.0, 1.0)
        share_max = torch.maximum(share_u, share_v)  # close to 1.0 => this edge is a local bottleneck/bridge!
        share_min = torch.minimum(share_u, share_v)

        phi_base = torch.stack(feats, dim=-1)  # [B, M, 10]
        phi = torch.cat(
            [phi_base, sym_mean, sym_diff, share_max.unsqueeze(-1), share_min.unsqueeze(-1)],
            dim=-1,
        )  # [B, M, 20]
    else:
        phi = torch.stack(feats, dim=-1)  # [B, M, 10]

    if use_leverage or use_n1_impact:
        w_e = D / lengths.clamp(min=1e-12)
        ell = (w_e * sol["effective_resistance"]).clamp(0.0, 1.0)
    if use_leverage:
        log_redundancy = torch.log((1.0 - ell).clamp(min=1e-4))
        phi = torch.cat([phi, torch.stack([ell, log_redundancy], dim=-1)], dim=-1)
    if use_n1_impact:
        n1_impact = (w_e * (sol["dp"] ** 2).mean(dim=-1)) / (
            1.0 - (1.0 - 1e-3) * ell
        ).clamp(min=1e-4)
        n1_scale = (
            (n1_impact * mask_f).sum(dim=-1, keepdim=True) / n_valid_edges
        ).clamp(min=1e-12)
        log_n1_impact = torch.log((n1_impact / n1_scale).clamp(min=1e-5))
        phi = torch.cat([phi, log_n1_impact.unsqueeze(-1)], dim=-1)

    return torch.where(edge_mask.unsqueeze(-1), phi, torch.zeros_like(phi))


class NeuralPhysarum(nn.Module):
    """
    Differentiable Neural Physarum:
    Couples Kirchhoff-Poiseuille flow solving, a shared orientation-invariant edge
    evolution MLP f_theta, and exact material budget projection over T steps.
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        num_steps: int = 15,
        dt: float = 0.5,
        max_rate: float = 2.0,
        use_1hop: bool = False,
        use_leverage: bool = False,
        use_n1_impact: bool = False,
        d_min: float = 1e-4,
        eps_reg: float = 0.0,
    ):
        super().__init__()
        self.num_steps = num_steps
        self.dt = dt
        self.max_rate = max_rate
        self.use_1hop = use_1hop
        self.use_leverage = use_leverage
        self.use_n1_impact = use_n1_impact
        self.d_min = d_min
        self.eps_reg = eps_reg

        in_dim = 10 + (10 if use_1hop else 0) + (2 if use_leverage else 0) + (1 if use_n1_impact else 0)
        self.in_dim = in_dim

        self.rule_net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        # Initialize last layer near zero so step-0 starts smoothly near uniform dynamics
        nn.init.zeros_(self.rule_net[-1].bias)
        nn.init.normal_(self.rule_net[-1].weight, mean=0.0, std=0.02)

    def forward(
        self,
        batch: GraphBatch,
        gamma: float = 1.0,
        num_steps: Optional[int] = None,
        return_trajectory: bool = False,
        return_all_D: bool = False,
        resistance_mode: str = "exact",
        jl_probes: int = 24,
    ) -> Tuple[torch.Tensor, Optional[list[torch.Tensor]]]:
        """Return final D and, if requested, live post-step or detached full states."""
        T = self.num_steps if num_steps is None else num_steps
        D = uniform_conductance(batch.lengths, batch.budget, gamma, edge_mask=batch.edge_mask)
        traj = [] if return_all_D else ([D.detach()] if return_trajectory else None)

        for step_idx in range(T):
            sol = solve_kirchhoff(
                D=D,
                lengths=batch.lengths,
                edge_index=batch.edge_index,
                demands=batch.demands,
                node_mask=batch.node_mask,
                edge_mask=batch.edge_mask,
                eps_reg=self.eps_reg,
                compute_resistance=self.use_leverage or self.use_n1_impact,
                resistance_mode=resistance_mode,
                jl_probes=jl_probes,
                jl_seed=step_idx,
            )
            phi = extract_local_edge_features(
                D=D,
                lengths=batch.lengths,
                edge_index=batch.edge_index,
                demands=batch.demands,
                sol=sol,
                node_mask=batch.node_mask,
                edge_mask=batch.edge_mask,
                use_1hop=self.use_1hop,
                use_leverage=self.use_leverage,
                use_n1_impact=self.use_n1_impact,
            )
            rate = self.max_rate * torch.tanh(self.rule_net(phi).squeeze(-1))  # [B, M]
            D_raw = D * torch.exp(self.dt * rate)
            D = project_budget(
                D_raw,
                lengths=batch.lengths,
                budget=batch.budget,
                gamma=gamma,
                edge_mask=batch.edge_mask,
                d_min=self.d_min,
            )
            if traj is not None:
                traj.append(D if return_all_D else D.detach())

        return D, traj
