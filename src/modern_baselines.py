"""
Mechanism baselines for hard-budget transport networks.

All baselines enforce the exact same hard material budget sum_e (D_e^gamma * L_e) == B,
strictly obey undirected edge orientation invariance (u <-> v), have zero padding leakage,
and use the exact same physics evaluator as NeuralPhysarum:

1. GraphGPSRRWP (Rampasek et al. NeurIPS 2022 + GRIT RRWP, Ma et al. ICML 2023):
   Global Multi-Head Self-Attention with Relative Random Walk Probability (RRWP)
   attention bias + local symmetric MPNN + full-OD initial flow features -> hard budget projection.

2. LearnedMirrorDescentL2O (coordinate-wise optimizer inspired by VeLO, arXiv 2022,
   and muLO, ICLR 2026; not a reproduction of their meta-training):
   Per-edge shared meta-learned optimizer running T=15 steps with ~5.5k parameters (matching
   NeuralPhysarum), fed exact budget-projected log-gradients and multi-timescale EMA moments
   (beta in {0.5, 0.9, 0.99}) of the full Normal + N-1 objective.

3. FSNet-style projected refinement (legacy class name FSNetFaithful):
   Amortized prediction, exact budget projection, then unrolled objective
   refinement. Inspired by Nguyen & Donti; not a reproduction of their
   constraint-violation refinement.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .baselines import (
    SymmetricEdgeMPBlock,
    _budget_log_gradient,
    _canonical_endpoints,
    _initial_flow_features,
    _project,
    compute_objective,
    run_uniform,
)
from .datasets import GraphBatch


# ---------------------------------------------------------------------------
# Helper: Exact Relative Random Walk Probabilities (RRWP, GRIT ICML 2023)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_rrwp(
    edge_index: torch.Tensor,
    node_mask: torch.Tensor,
    edge_mask: torch.Tensor,
    k_steps: int = 8,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute k_steps-step Random Walk transition matrix powers P^1, ..., P^{k_steps}
    on each graph independently (zero cross-graph or padding leakage).

    Returns:
        rwse_node: [B, N, k_steps]       diagonal return probabilities P^k_{ii}
        rrwp_edge: [B, M, k_steps]       symmetrized edge walk probabilities 0.5*(P^k_{uv} + P^k_{vu})
        rrwp_pair: [B, N, N, k_steps]    symmetrized all-pairs walk probabilities for attention bias
    """
    B, N = node_mask.shape
    M = edge_mask.shape[1]
    device = edge_index.device

    u, v = edge_index.unbind(dim=1)
    emask_f = edge_mask.to(torch.float64)

    # Build symmetric adjacency A [B, N, N] in float64 for clean walk powers
    A = torch.zeros((B, N * N), dtype=torch.float64, device=device)
    A.scatter_add_(1, u * N + v, emask_f)
    A.scatter_add_(1, v * N + u, emask_f)
    A = A.view(B, N, N)

    deg = A.sum(dim=-1, keepdim=True).clamp(min=1.0)
    P = A / deg  # row-stochastic transition matrix [B, N, N]

    powers = []
    P_cur = P
    for _ in range(k_steps):
        powers.append(P_cur)
        P_cur = torch.bmm(P_cur, P)

    # Stack [B, N, N, k_steps] and symmetrize pairwise encoding
    P_stack = torch.stack(powers, dim=-1)  # [B, N, N, k_steps]
    P_sym = 0.5 * (P_stack + P_stack.transpose(1, 2))

    # Zero out padded nodes cleanly
    nmask_f = node_mask.to(torch.float64)
    P_sym = P_sym * nmask_f.unsqueeze(2).unsqueeze(-1) * nmask_f.unsqueeze(1).unsqueeze(-1)

    # Node diagonal RWSE [B, N, k_steps]
    diag_idx = torch.arange(N, device=device)
    rwse_node = P_stack[:, diag_idx, diag_idx, :] * nmask_f.unsqueeze(-1)

    # Edge RRWP [B, M, k_steps]
    batch_idx = torch.arange(B, device=device).unsqueeze(1).expand(B, M)
    rrwp_edge = P_sym[batch_idx, u, v, :] * emask_f.unsqueeze(-1)

    return rwse_node.to(dtype), rrwp_edge.to(dtype), P_sym.to(dtype)


# ---------------------------------------------------------------------------
# 1. GraphGPS + RRWP Global Graph Transformer (NeurIPS 2022 / ICML 2023)
# ---------------------------------------------------------------------------

class GPSLayerWithRRWP(nn.Module):
    """
    GraphGPS hybrid layer combining:
    - Local branch: SymmetricEdgeMPBlock (edge + node local message passing)
    - Global branch: Multi-Head Self-Attention over all valid nodes with learned
      RRWP relative positional attention bias (zero padding leakage).
    """

    def __init__(self, hidden_dim: int, num_heads: int = 4, rrwp_steps: int = 8, dropout: float = 0.0):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        # Local MPNN branch
        self.local_mp = SymmetricEdgeMPBlock(hidden_dim, update_nodes=True)

        # Global Attention branch with RRWP relative bias
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.o_proj = nn.Linear(hidden_dim, hidden_dim)
        self.rrwp_bias = nn.Sequential(
            nn.Linear(rrwp_steps, num_heads * 2),
            nn.SiLU(),
            nn.Linear(num_heads * 2, num_heads),
        )
        self.attn_norm = nn.LayerNorm(hidden_dim)

        # FFN fusion
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.ffn_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        h_v: torch.Tensor,
        h_e: torch.Tensor,
        rrwp_pair: torch.Tensor,
        edge_index: torch.Tensor,
        node_mask: torch.Tensor,
        edge_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N, D = h_v.shape
        H, dh = self.num_heads, self.head_dim
        nmask_f = node_mask.to(h_v.dtype)

        # 1. Local branch
        h_v_local, h_e_new = self.local_mp(h_v, h_e, edge_index, node_mask, edge_mask)

        # 2. Global Multi-Head Attention with RRWP relative bias
        q = self.q_proj(h_v).view(B, N, H, dh).transpose(1, 2)  # [B, H, N, dh]
        k = self.k_proj(h_v).view(B, N, H, dh).transpose(1, 2)
        v = self.v_proj(h_v).view(B, N, H, dh).transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(dh)  # [B, H, N, N]
        bias = self.rrwp_bias(rrwp_pair).permute(0, 3, 1, 2)  # [B, H, N, N]
        logits = logits + bias

        # Mask padded keys cleanly (and avoid all-masked NaN rows on padded queries)
        key_mask = ~node_mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, N]
        logits = logits.masked_fill(key_mask, -1e9)
        attn = torch.softmax(logits, dim=-1)
        attn = attn * nmask_f.unsqueeze(1).unsqueeze(2)  # zero padded key weights strictly

        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, N, D)
        h_v_global = self.attn_norm(h_v + self.o_proj(out)) * nmask_f.unsqueeze(-1)

        # 3. Combine local + global branches (GPS recipe) + FFN
        h_v_comb = 0.5 * (h_v_local + h_v_global)
        h_v_out = self.ffn_norm(h_v_comb + self.ffn(h_v_comb)) * nmask_f.unsqueeze(-1)
        return h_v_out, h_e_new


class GraphGPSRRWP(nn.Module):
    """
    Modern Global Graph Transformer baseline (GraphGPS + GRIT RRWP structural encodings).
    Takes full-OD initial flow features + RWSE/RRWP encodings, applies L hybrid
    local-MPNN + global-attention layers, and projects onto the exact hard budget manifold.
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        num_layers: int = 4,
        num_heads: int = 4,
        rrwp_steps: int = 8,
        logit_scale: float = 8.0,
        d_min: float = 1e-4,
        eps_reg: float = 0.0,
    ):
        super().__init__()
        self.rrwp_steps = rrwp_steps
        self.logit_scale = logit_scale
        self.d_min = d_min
        self.eps_reg = eps_reg

        self.node_enc = nn.Linear(5 + rrwp_steps, hidden_dim)
        self.edge_enc = nn.Linear(9 + rrwp_steps, hidden_dim)
        self.layers = nn.ModuleList(
            [GPSLayerWithRRWP(hidden_dim, num_heads=num_heads, rrwp_steps=rrwp_steps) for _ in range(num_layers)]
        )
        # Symmetric edge readout fusing final global node states + edge state
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, batch: GraphBatch, gamma: float = 1.0) -> torch.Tensor:
        nf, ef = _initial_flow_features(batch, gamma, self.eps_reg)
        rwse_node, rrwp_edge, rrwp_pair = compute_rrwp(
            batch.edge_index, batch.node_mask, batch.edge_mask,
            k_steps=self.rrwp_steps, dtype=nf.dtype,
        )
        h_v = self.node_enc(torch.cat([nf, rwse_node], dim=-1)) * batch.node_mask.unsqueeze(-1)
        h_e = self.edge_enc(torch.cat([ef, rrwp_edge], dim=-1)) * batch.edge_mask.unsqueeze(-1)

        for layer in self.layers:
            h_v, h_e = layer(h_v, h_e, rrwp_pair, batch.edge_index, batch.node_mask, batch.edge_mask)

        B, M, H = h_e.shape
        u, v = _canonical_endpoints(batch)
        hu = torch.gather(h_v, 1, u.unsqueeze(-1).expand(B, M, H))
        hv = torch.gather(h_v, 1, v.unsqueeze(-1).expand(B, M, H))
        edge_rep = torch.cat([h_e, 0.5 * (hu + hv), (hu - hv).abs()], dim=-1)
        logits = self.logit_scale * torch.tanh(self.head(edge_rep).squeeze(-1))
        return _project(logits.exp(), batch, gamma, self.d_min)


# ---------------------------------------------------------------------------
# 2. Learned Mirror Descent / Coordinate-Wise L2O (VeLO / muLO-inspired)
# ---------------------------------------------------------------------------

class LearnedMirrorDescentL2O(nn.Module):
    """
    Coordinate-wise Learned Optimizer on the constant-budget manifold (VeLO / muLO paradigm).
    Matches NeuralPhysarum's exact step count (T=15) and parameter budget (~5.5k params),
    but replaces forward physical observables with EXACT first-order budget-projected
    gradients nabla_{log D} J(D) and multi-timescale EMA moments (beta in {0.5, 0.9, 0.99}).
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        num_steps: int = 15,
        max_step: float = 1.5,
        d_min: float = 1e-4,
        eps_reg: float = 0.0,
    ):
        super().__init__()
        self.num_steps = num_steps
        self.max_step = max_step
        self.d_min = d_min
        self.eps_reg = eps_reg
        self.betas = (0.5, 0.9, 0.99)

        # 14 strictly scale-invariant coordinate-wise L2O features per edge:
        # [asinh(g/g_rms), 3*adam_ratio(m_j/sqrt(v_j)), 3*log(sqrt(v_j)/v_rms_j),
        #  3*asinh(m_j/g_rms), log(D/D0), log(L/L_mean), t/T, 1 - t/T]
        self.in_dim = 14
        self.opt_mlp = nn.Sequential(
            nn.Linear(self.in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2),  # (direction, log_magnitude) following VeLO/muLO
        )
        # Initialize near zero so epoch 0 starts as clean normalized mirror descent via skip
        nn.init.zeros_(self.opt_mlp[-1].bias)
        nn.init.normal_(self.opt_mlp[-1].weight, mean=0.0, std=0.01)
        # Learnable skip scale on the fast Adam-like normalized momentum
        self.raw_skip_lr = nn.Parameter(torch.tensor(math.log(0.25)))

    def forward(
        self,
        batch: GraphBatch,
        gamma: float = 1.0,
        lambda_fail: float = 0.0,
        d_fail_ratio: float = 1e-3,
        num_steps: Optional[int] = None,
        return_all_D: bool = False,
        n1_mode: str = "absolute_floor",
    ) -> Tuple[torch.Tensor, Optional[list]]:
        T = self.num_steps if num_steps is None else num_steps
        outer_grad = torch.is_grad_enabled()

        D0 = run_uniform(batch, gamma)
        D = D0
        log_D0 = D0.clamp_min(1e-12).log()

        mask_f = batch.edge_mask.to(D.dtype)
        count = mask_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
        l_mean = (batch.lengths * mask_f).sum(dim=-1, keepdim=True) / count
        log_l_rel = (batch.lengths / l_mean.clamp_min(1e-12)).clamp_min(1e-5).log()

        # Multi-timescale EMA states (detached optimization history, standard L2O)
        m_states = [torch.zeros_like(D) for _ in self.betas]
        v_states = [torch.zeros_like(D) for _ in self.betas]
        states = [] if return_all_D else None

        skip_lr = self.raw_skip_lr.exp().clamp(1e-3, 1.0)

        for step_idx in range(T):
            # 1. Exact first-order budget-projected log-gradient (detached from 2nd-order graph)
            with torch.enable_grad():
                probe = D.detach().requires_grad_(True)
                obj = compute_objective(
                    probe, batch, gamma=gamma, lambda_fail=lambda_fail,
                    d_fail_ratio=d_fail_ratio, eps_reg=self.eps_reg, n1_mode=n1_mode,
                )["total"]
                grad_D, = torch.autograd.grad(obj.sum(), probe, create_graph=False)
                g = _budget_log_gradient(probe.detach(), grad_D.detach(), batch.lengths, gamma)
                g = torch.where(batch.edge_mask, g, torch.zeros_like(g))

            g_rms = ((g.square() * mask_f).sum(dim=-1, keepdim=True) / count + 1e-12).sqrt()
            g_norm = g / g_rms

            # 2. Update multi-timescale bias-corrected EMA moments
            adam_ratios = []
            log_v_rels = []
            m_norms = []
            for j, beta in enumerate(self.betas):
                m_states[j] = beta * m_states[j] + (1.0 - beta) * g
                v_states[j] = beta * v_states[j] + (1.0 - beta) * g.square()
                bc = 1.0 - (beta ** (step_idx + 1))
                m_hat = m_states[j] / bc
                v_hat = (v_states[j] / bc).clamp_min(1e-16)
                s_hat = v_hat.sqrt()
                s_rms = ((v_hat * mask_f).sum(dim=-1, keepdim=True) / count + 1e-12).sqrt()

                adam_ratios.append((m_hat / (s_hat + 1e-6 * g_rms)).clamp(-5.0, 5.0))
                log_v_rels.append(((s_hat / s_rms).clamp_min(1e-5)).log())
                m_norms.append(torch.asinh((m_hat / g_rms).clamp(-50.0, 50.0)))

            frac = float(step_idx) / max(T - 1, 1)
            t_feat = torch.full_like(D, frac)
            t_rem = torch.full_like(D, 1.0 - frac)
            log_d_rel = (D.clamp_min(1e-12).log() - log_D0).clamp(-12.0, 12.0)

            phi = torch.stack(
                [
                    torch.asinh(g_norm.clamp(-50.0, 50.0)),
                    *adam_ratios,
                    *log_v_rels,
                    *m_norms,
                    log_d_rel,
                    log_l_rel,
                    t_feat,
                    t_rem,
                ],
                dim=-1,
            )
            phi = torch.where(batch.edge_mask.unsqueeze(-1), phi, torch.zeros_like(phi))

            # 3. VeLO/muLO multiplicative update: direction * exp(magnitude) + residual Adam skip
            out = self.opt_mlp(phi)
            d_dir = torch.tanh(out[..., 0])
            d_mag = (0.5 * torch.tanh(out[..., 1])).exp()
            # Residual skip uses fast momentum adam_ratios[0] (beta=0.5)
            delta = (-(skip_lr * adam_ratios[0]) + self.max_step * d_dir * d_mag).clamp(-2.5, 2.5)
            delta = torch.where(batch.edge_mask, delta, torch.zeros_like(delta))

            D = _project(D * delta.exp(), batch, gamma, self.d_min)
            if return_all_D and states is not None:
                states.append(D)

        return (D if outer_grad else D.detach()), states


# ---------------------------------------------------------------------------
# 3. FSNet-style projected refinement (Nguyen & Donti, arXiv:2506.00362)
# ---------------------------------------------------------------------------

class FSNetFaithful(nn.Module):
    """
    FSNet-inspired baseline for continuous hard-budget transport. The class name
    is retained for existing training and evaluation callers.

    1. Stage 1 (Amortized Neural Predictor):
       GraphGPS+RRWP (or MPNN) predicts unconstrained positive pre-correction conductances
       D_pre = exp(logits), which may violate the material budget constraint.
    2. Stage 2 (Budget Projection & Objective Refinement):
       Projects onto the exact budget manifold and takes K_corr damped
       RMS-preconditioned transport objective steps on that manifold.
    3. Composite Training Loss (helper method `fsnet_loss`):
       L = J(D_post) + rho_disp * mean_valid((log D_post - log D_pre_proj)^2)
           + rho_viol * mean((log(cost(D_pre) / B))^2)
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        num_layers: int = 3,
        num_heads: int = 4,
        rrwp_steps: int = 8,
        corr_steps: int = 5,
        init_step_size: float = 0.25,
        rho_disp: float = 0.05,
        rho_viol: float = 0.05,
        d_min: float = 1e-4,
        eps_reg: float = 0.0,
    ):
        super().__init__()
        self.corr_steps = corr_steps
        self.rho_disp = rho_disp
        self.rho_viol = rho_viol
        self.d_min = d_min
        self.eps_reg = eps_reg

        # Modern GPS+RRWP amortized predictor outputting unconstrained log-conductances
        self.rrwp_steps = rrwp_steps
        self.node_enc = nn.Linear(5 + rrwp_steps, hidden_dim)
        self.edge_enc = nn.Linear(9 + rrwp_steps, hidden_dim)
        self.layers = nn.ModuleList(
            [GPSLayerWithRRWP(hidden_dim, num_heads=num_heads, rrwp_steps=rrwp_steps) for _ in range(num_layers)]
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.log_lr = nn.Parameter(torch.full((max(1, corr_steps),), math.log(init_step_size)))
        self.last_aux: Dict[str, torch.Tensor] = {}

    def predict_unconstrained(self, batch: GraphBatch, gamma: float) -> torch.Tensor:
        nf, ef = _initial_flow_features(batch, gamma, self.eps_reg)
        rwse_node, rrwp_edge, rrwp_pair = compute_rrwp(
            batch.edge_index, batch.node_mask, batch.edge_mask,
            k_steps=self.rrwp_steps, dtype=nf.dtype,
        )
        h_v = self.node_enc(torch.cat([nf, rwse_node], dim=-1)) * batch.node_mask.unsqueeze(-1)
        h_e = self.edge_enc(torch.cat([ef, rrwp_edge], dim=-1)) * batch.edge_mask.unsqueeze(-1)
        for layer in self.layers:
            h_v, h_e = layer(h_v, h_e, rrwp_pair, batch.edge_index, batch.node_mask, batch.edge_mask)

        B, M, H = h_e.shape
        u, v = _canonical_endpoints(batch)
        hu = torch.gather(h_v, 1, u.unsqueeze(-1).expand(B, M, H))
        hv = torch.gather(h_v, 1, v.unsqueeze(-1).expand(B, M, H))
        logits = 8.0 * torch.tanh(self.head(torch.cat([h_e, 0.5 * (hu + hv), (hu - hv).abs()], dim=-1)).squeeze(-1))
        return torch.where(batch.edge_mask, logits.exp(), torch.zeros_like(logits))

    def forward(
        self,
        batch: GraphBatch,
        gamma: float = 1.0,
        lambda_fail: float = 0.0,
        d_fail_ratio: float = 1e-3,
        corr_steps: Optional[int] = None,
    ) -> torch.Tensor:
        steps = self.corr_steps if corr_steps is None else corr_steps
        outer_grad = torch.is_grad_enabled()

        # Stage 1: unconstrained neural prediction + budget violation tracking
        D_raw = self.predict_unconstrained(batch, gamma)
        mask_f = batch.edge_mask.to(D_raw.dtype)
        raw_cost = ((D_raw.clamp_min(1e-12).pow(gamma)) * batch.lengths * mask_f).sum(dim=-1)
        budget_viol = ((raw_cost / batch.budget.clamp_min(1e-12)).clamp_min(1e-8).log()).square().mean()

        # Exact manifold projection of initial guess
        D_pre = _project(D_raw, batch, gamma, self.d_min)
        D = D_pre

        count = mask_f.sum(dim=-1, keepdim=True).clamp_min(1.0)

        def objective(cand, graphs=batch):
            return compute_objective(cand, graphs, gamma, lambda_fail, d_fail_ratio, self.eps_reg)["total"]

        with torch.no_grad():
            cur_obj = objective(D)

        # Stage 2: Differentiable feasibility-seeking & objective refinement with monotone acceptance
        with torch.enable_grad():
            for s in range(steps):
                probe = D.detach().requires_grad_(True)
                grad_D, = torch.autograd.grad(objective(probe).sum(), probe, create_graph=False)
                grad = _budget_log_gradient(probe.detach(), grad_D.detach(), batch.lengths, gamma)
                grad = torch.where(batch.edge_mask, grad, torch.zeros_like(grad))
                grad_rms = ((grad.square() * mask_f).sum(dim=-1, keepdim=True) / count + 1e-12).sqrt()
                direction = (grad / grad_rms).clamp(-3.0, 3.0)

                idx = min(s, self.log_lr.numel() - 1)
                step = self.log_lr[idx].exp().clamp(1e-3, 1.0)
                cand = _project(D * (-step * direction).exp(), batch, gamma, self.d_min)
                with torch.no_grad():
                    cand_obj = objective(cand)
                    accept = torch.isfinite(cand_obj) & (cand_obj < cur_obj)
                    reject_idx = (~accept).nonzero(as_tuple=True)[0]
                if reject_idx.numel():
                    rej_batch = batch.slice(reject_idx)
                    damped = _project(
                        D[reject_idx] * (-0.25 * step * direction[reject_idx]).exp(),
                        rej_batch, gamma, self.d_min,
                    )
                    with torch.no_grad():
                        damped_obj = objective(damped, rej_batch)
                        retry = torch.isfinite(damped_obj) & (damped_obj < cur_obj[reject_idx])
                        accept[reject_idx] = retry
                        cand_obj[reject_idx] = damped_obj
                    cand = cand.index_copy(0, reject_idx, damped)

                D = torch.where(accept.unsqueeze(-1), cand, D)
                cur_obj = torch.where(accept, cand_obj, cur_obj)

        # FSNet displacement penalty between pre- and post-correction states (detached target)
        log_pre = D_pre.clamp_min(1e-12).log()
        log_post = D.detach().clamp_min(1e-12).log()
        disp_pen = (((log_post - log_pre).square() * mask_f).sum(dim=-1) / count.squeeze(-1)).mean()

        self.last_aux = {
            "displacement_penalty": disp_pen,
            "budget_violation": budget_viol,
        }
        return D if outer_grad else D.detach()

    def fsnet_loss(
        self,
        D_post: torch.Tensor,
        batch: GraphBatch,
        gamma: float,
        lambda_fail: float,
        d_fail_ratio: float = 1e-3,
    ) -> torch.Tensor:
        """FSNet composite loss: task objective + pre/post displacement + raw budget violation."""
        obj_mean = compute_objective(
            D_post, batch, gamma=gamma, lambda_fail=lambda_fail,
            d_fail_ratio=d_fail_ratio, eps_reg=self.eps_reg,
        )["total"].mean()
        disp = self.last_aux.get("displacement_penalty", obj_mean.new_zeros(()))
        viol = self.last_aux.get("budget_violation", obj_mean.new_zeros(()))
        return obj_mean + self.rho_disp * disp + self.rho_viol * viol
