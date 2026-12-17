"""Unified Physics-Updater Interface and Identity-Initialized Step-Scale Updater (Stage 5.1-5.3).

Core contracts (see docs/UNIFIED_UPDATER_SPEC.md):
  1. Exact Original GenFP Identity Recovery: When the final linear head is zero-initialized
     (scale_e == 1.0 identically), the rollout reproduces the domain's untouched analytical GenFP
     trajectory (including exact FP64 arithmetic order, clipping, and monotone backtracking
     safeguard on Linear Kirchhoff) step-by-step at every accepted iterate.
  2. Honest Stationarity Guarantee (Level A — Zero-Drive, Zero-History):
     Whenever the analytical base drive delta_base == 0 AND domain history (e.g. water EMA) == 0,
     delta_applied == 0 and the projected state remains stationary for any neural parameters theta.
     Active-boundary / all-pinned KKT stationarity under heterogeneous per-edge scaling is NOT
     claimed without explicit dual-feasible active-set projection (verified by explicit counterexample).
  3. Cross-Physics Zero-Autograd Interface: Domain adapters supply dimensionless,
     physically aligned edge observables (sum-of-abs stress_share denominator, tangent leverage,
     safe 0/0 / padding / empty-free-set guards) entirely inside @torch.no_grad().
  4. Constant Uniform Scale Control: `ConstantScaleUpdater` shares the exact same rollout path,
     enabling controlled equal-budget comparison against a val-tuned global step multiplier.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .datasets import GraphBatch
from .generalized_physarum import compute_transfer_impedance_quantities
from .hanoi_hydraulics import (
    HANOI_COST_COEFF,
    HANOI_COST_GAMMA,
    HANOI_D_MAX,
    HANOI_D_MIN,
    WaterNetworkBatch,
    compute_hanoi_objective,
    project_box_budget,
)
from .hanoi_models import compute_nonlinear_forward_sensitivities, run_uniform_water
from .physics import project_budget, uniform_conductance


UNIVERSAL_FEATURE_NAMES: Tuple[str, ...] = (
    "signed_drive",      # 0: asinh(delta_base / rms(delta_base))
    "kkt_force",         # 1: asinh(tau / tau_rms), tau = r_e - nu_bar
    "drive_consistency", # 2: clip(m_hat / (sqrt(v_hat) + 1e-3), -3, 3)
    "stress_share",      # 3: in [0, 1], non-nominal fault/constraint share of |r_e|
    "bottleneck_lev",    # 4: in [0, 1], effective / tangent leverage (1 = bridge)
    "bound_proximity",   # 5: in [0, 1], proximity to active lower/upper box bound
    "rel_cost_share",    # 6: clip(log(C_e / mean(C)), -4, 4)
    "global_residual",   # 7: clip(log(tau_rms / (mean(|r_e|) + 1e-12) + 1e-4), -6, 3)
)

FEATURE_SUBSETS: Dict[str, Tuple[int, ...]] = {
    "dynamics_4": (0, 1, 2, 7),
    "struct_6": (0, 1, 2, 4, 5, 7),
    "full_8": (0, 1, 2, 3, 4, 5, 6, 7),
}


@dataclass
class DomainStepFeedback:
    """Standardized zero-autograd physical feedback emitted by any TransportDomainAdapter."""

    delta_base: torch.Tensor       # [B, M] exact analytical GenFP log-step before clipping/scaling
    tau: torch.Tensor              # [B, M] tangent KKT force r_e - nu_bar (signed)
    r_abs_mean: torch.Tensor       # [B, 1] mean(|r_e|) over valid edges (safe scale even if nu_bar ~= 0)
    stress_share: torch.Tensor     # [B, M] in [0, 1]
    bottleneck_lev: torch.Tensor   # [B, M] in [0, 1]
    bound_proximity: torch.Tensor  # [B, M] in [0, 1]
    rel_cost_share: torch.Tensor   # [B, M] clipped to [-4, 4]
    edge_mask: torch.Tensor        # [B, M] bool
    max_log_step: Optional[float]  # exact clip matching analytical GenFP (None = unclipped, e.g. linear GenFP)
    state: Dict[str, Any]          # updated domain-internal state (e.g. water EMA)
    current_eval: Optional[Dict[str, torch.Tensor]] = None  # verified physics score of CURRENT design w_t (never w_{t+1})


class TransportDomainAdapter:
    """Minimal stateless interface connecting a physical transport domain to UnifiedStepScaleUpdater."""

    name: str = "base"

    def init_state(self, batch: Any) -> Tuple[torch.Tensor, Dict[str, Any]]:
        raise NotImplementedError

    @torch.no_grad()
    def step_feedback(
        self,
        w: torch.Tensor,
        batch: Any,
        domain_state: Dict[str, Any],
        step_idx: int,
        num_steps: int,
    ) -> DomainStepFeedback:
        raise NotImplementedError

    def apply_step(
        self,
        w: torch.Tensor,
        delta_applied: torch.Tensor,
        batch: Any,
        domain_state: Dict[str, Any],
        scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        raise NotImplementedError

    def finalize_state(self, w: torch.Tensor, batch: Any) -> torch.Tensor:
        """Convert internal solver state (e.g. FP64 linear conductance) to batch output dtype."""
        return w

    def compute_loss(self, w: torch.Tensor, batch: Any) -> Dict[str, torch.Tensor]:
        raise NotImplementedError


class WaterHydraulicsAdapter(TransportDomainAdapter):
    """Exact EPANET Hazen-Williams nonlinear hydraulics adapter (single or multi-reservoir).

    When scale_e == 1.0 identically, reproduces `run_nonlinear_gen_physarum_fp` bit-for-bit!
    """

    name = "water_hydraulics"

    def __init__(
        self,
        *,
        lambda_fail: float = 0.5,
        nom_head_weight: float = 500.0,
        n1_head_weight: float = 15.0,
        d_fail_ratio: float = 0.05,
        smooth_tau: float = 0.25,
        n1_h_min_offset: float = 10.0,
        d_min: float = HANOI_D_MIN,
        d_max: float = HANOI_D_MAX,
        step_scale: float = 0.35,
        max_log_step: float = 0.35,
        ema_beta: float = 0.5,
        gamma: float = HANOI_COST_GAMMA,
        cost_coeff: float = HANOI_COST_COEFF,
    ):
        self.lambda_fail = float(lambda_fail)
        self.nom_head_weight = float(nom_head_weight)
        self.n1_head_weight = float(n1_head_weight)
        self.d_fail_ratio = float(d_fail_ratio)
        self.smooth_tau = float(smooth_tau)
        self.n1_h_min_offset = float(n1_h_min_offset)
        self.d_min = float(d_min)
        self.d_max = float(d_max)
        self.step_scale = float(step_scale)
        self.max_log_step = float(max_log_step)
        self.ema_beta = float(ema_beta)
        self.gamma = float(gamma)
        self.cost_coeff = float(cost_coeff)

    def init_state(self, batch: WaterNetworkBatch) -> Tuple[torch.Tensor, Dict[str, Any]]:
        d0 = run_uniform_water(batch, d_min=self.d_min, d_max=self.d_max)
        return d0, {"ema": torch.zeros_like(d0)}

    @torch.no_grad()
    def step_feedback(
        self,
        w: torch.Tensor,
        batch: WaterNetworkBatch,
        domain_state: Dict[str, Any],
        step_idx: int,
        num_steps: int,
    ) -> DomainStepFeedback:
        d = w.detach()
        dtype = d.dtype
        mask = batch.edge_mask.bool()
        mask_f = mask.to(dtype)
        n_edges = mask_f.sum(dim=-1, keepdim=True).clamp_min(1.0)

        sens = compute_nonlinear_forward_sensitivities(
            d, batch,
            lambda_fail=self.lambda_fail,
            nom_head_weight=self.nom_head_weight,
            n1_head_weight=self.n1_head_weight,
            d_fail_ratio=self.d_fail_ratio,
            smooth_tau=self.smooth_tau,
            n1_h_min_offset=self.n1_h_min_offset,
            d_min=self.d_min,
            d_max=self.d_max,
            gamma=self.gamma,
            cost_coeff=self.cost_coeff,
            return_objective=True,
        )
        tau = sens["tangent_force"]
        tau_rms = torch.sqrt((tau * tau * mask_f).sum(dim=-1, keepdim=True) / n_edges).clamp_min(1e-12)
        g_norm = (tau / tau_rms) * mask_f

        ema = self.ema_beta * domain_state["ema"] + (1.0 - self.ema_beta) * g_norm
        decay = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * step_idx / max(num_steps, 1)))
        delta_base = (self.step_scale * decay * ema) * mask_f

        # Non-nominal stress share: sum-of-abs denominator prevents sign cancellation > 1
        r_nd = sens["r_nom_diss"].abs()
        r_nh = sens["r_nom_hpen"].abs()
        r_fd = sens["r_n1_diss"].abs()
        r_fh = sens["r_n1_hpen"].abs()
        r_sum = r_nd + r_nh + r_fd + r_fh
        stress_share = torch.where(
            r_sum > 1e-24,
            (r_nh + r_fd + r_fh) / r_sum.clamp_min(1e-24),
            torch.zeros_like(r_sum),
        ).clamp(0.0, 1.0) * mask_f

        r_abs_mean = (sens["r_total"].abs() * mask_f).sum(dim=-1, keepdim=True) / n_edges

        # Smooth box-bound proximity in [0, 1]: 1 when pinned at d_min or d_max, ~0 deep in interior
        log_d = d.clamp_min(1e-12).log()
        dist_lo = (log_d - math.log(self.d_min)).clamp_min(0.0)
        dist_hi = (math.log(self.d_max) - log_d).clamp_min(0.0)
        bound_prox = torch.maximum(torch.exp(-3.0 * dist_lo), torch.exp(-3.0 * dist_hi)) * mask_f

        # Relative edge material cost share log(C_e / mean(C))
        c_e = (self.cost_coeff * (d.clamp_min(1e-12) ** self.gamma) * batch.lengths).clamp_min(1e-24)
        c_mean = (c_e * mask_f).sum(dim=-1, keepdim=True) / n_edges
        rel_cost = (c_e / c_mean.clamp_min(1e-24)).clamp_min(1e-4).log().clamp(-4.0, 4.0) * mask_f

        return DomainStepFeedback(
            delta_base=delta_base,
            tau=tau * mask_f,
            r_abs_mean=r_abs_mean,
            stress_share=stress_share,
            bottleneck_lev=sens["leverage"].clamp(0.0, 1.0) * mask_f,
            bound_proximity=bound_prox,
            rel_cost_share=rel_cost,
            edge_mask=mask,
            max_log_step=self.max_log_step,
            state={"ema": ema},
            current_eval=sens["objective"],
        )

    def apply_step(
        self,
        w: torch.Tensor,
        delta_applied: torch.Tensor,
        batch: WaterNetworkBatch,
        domain_state: Dict[str, Any],
        scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return project_box_budget(
            w * delta_applied.exp(),
            batch.lengths,
            batch.budget,
            batch.edge_mask,
            d_min=self.d_min,
            d_max=self.d_max,
            gamma=self.gamma,
            cost_coeff=self.cost_coeff,
        )

    def compute_loss(self, w: torch.Tensor, batch: WaterNetworkBatch) -> Dict[str, torch.Tensor]:
        return compute_hanoi_objective(
            w, batch,
            lambda_fail=self.lambda_fail,
            nom_head_weight=self.nom_head_weight,
            n1_head_weight=self.n1_head_weight,
            d_fail_ratio=self.d_fail_ratio,
            smooth_tau=self.smooth_tau,
            n1_h_min_offset=self.n1_h_min_offset,
        )


class LinearKirchhoffAdapter(TransportDomainAdapter):
    """Exact Linear Kirchhoff + N-1 Transfer-Impedance adapter in native FP64.

    When `monotone_safeguard=True` (default, matching original `run_generalized_physarum_fixed_point`)
    and `scale_e == 1.0` identically, reproduces the untouched original FP64 arithmetic order,
    backtracking loop, and every accepted iterate bit-for-bit (`max_diff == 0.0`).
    Setting `monotone_safeguard=False` explicitly selects the un-safeguarded variant.
    """

    name = "linear_kirchhoff"

    def __init__(
        self,
        *,
        gamma: float = 0.5,
        lambda_fail: float = 0.5,
        damping: float = 0.5,
        d_min: float = 1e-4,
        d_fail_ratio: float = 1e-3,
        mode: str = "absolute_floor",
        weighting: str = "uniform",
        eps_reg: float = 0.0,
        monotone_safeguard: bool = True,
        max_log_step: Optional[float] = None,
    ):
        self.gamma = float(gamma)
        self.lambda_fail = float(lambda_fail)
        self.damping = float(damping)
        self.d_min = float(d_min)
        self.d_fail_ratio = float(d_fail_ratio)
        self.mode = mode
        self.weighting = weighting
        self.eps_reg = float(eps_reg)
        self.monotone_safeguard = bool(monotone_safeguard)
        self.max_log_step = max_log_step

    @torch.no_grad()
    def _eval_ti(self, D64: torch.Tensor, batch: GraphBatch) -> Dict[str, torch.Tensor]:
        L64 = batch.lengths.to(torch.float64)
        B64 = batch.budget.to(torch.float64)
        return compute_transfer_impedance_quantities(
            D64, L64, batch.edge_index, batch.demands, B64, self.gamma,
            node_mask=batch.node_mask, edge_mask=batch.edge_mask,
            lambda_fail=self.lambda_fail, d_fail_ratio=self.d_fail_ratio,
            mode=self.mode, weighting=self.weighting, eps_reg=self.eps_reg,
            return_float64=True, compute_second_order=False,
        )

    def init_state(self, batch: GraphBatch) -> Tuple[torch.Tensor, Dict[str, Any]]:
        L64 = batch.lengths.to(torch.float64)
        B64 = batch.budget.to(torch.float64)
        D0 = uniform_conductance(L64, B64, self.gamma, edge_mask=batch.edge_mask)
        info0 = self._eval_ti(D0, batch)
        return D0, {
            "info": info0,
            "total_backtracks": 0,
            "last_backtrack_steps": 0,
            "backtrack_events": 0,
        }

    def finalize_state(self, w: torch.Tensor, batch: GraphBatch) -> torch.Tensor:
        return w.to(batch.lengths.dtype)

    @torch.no_grad()
    def step_feedback(
        self,
        w: torch.Tensor,
        batch: GraphBatch,
        domain_state: Dict[str, Any],
        step_idx: int,
        num_steps: int,
    ) -> DomainStepFeedback:
        mask = batch.edge_mask.bool()
        mask64 = mask.to(torch.float64)
        n_edges64 = mask64.sum(dim=-1, keepdim=True).clamp_min(1.0)
        D64 = w.detach().to(torch.float64)
        L64 = batch.lengths.to(torch.float64)
        B64 = batch.budget.to(torch.float64)

        info = domain_state.get("info")
        if info is None:
            info = self._eval_ti(D64, batch)

        # Exact analytical GenFP target & FP64 log states (matching run_generalized_physarum_fixed_point)
        target_raw = info["tilde_q_rms2"].clamp_min(1e-30).pow(1.0 / (self.gamma + 1.0))
        D_star = project_budget(target_raw, L64, B64, self.gamma, edge_mask=mask, d_min=self.d_min)
        log_D = D64.clamp_min(1e-30).log()
        log_star = D_star.clamp_min(1e-30).log()
        delta_base = (self.damping * (log_star - log_D)) * mask64

        # Unified KKT excess r_e - nu_bar on the free interior set A = {D_e > d_min}
        r_e = info["kkt_ratio"] / self.gamma
        c_e = (D64.clamp_min(1e-30) ** self.gamma) * L64
        free = mask & (D64 > self.d_min * (1.0 + 1e-6))
        use_set = torch.where(free.any(dim=-1, keepdim=True), free, mask)
        p_w = c_e * use_set.to(torch.float64)
        p_w = p_w / p_w.sum(dim=-1, keepdim=True).clamp_min(1e-30)
        nu_bar = (p_w * r_e).sum(dim=-1, keepdim=True)
        tau = (r_e - nu_bar) * mask64
        r_abs_mean = (r_e.abs() * mask64).sum(dim=-1, keepdim=True) / n_edges64

        # Non-nominal fault stress share in [0, 1] using sum-of-abs denominator (prevents sign cancellation > 1)
        nom_abs = (1.0 - self.lambda_fail) * info["dp_rms2"].abs()
        n1_abs = self.lambda_fail * (
            info["N_term"].abs() + info["I_term"].abs() + info["B_term"].abs()
        )
        stress_denom = nom_abs + n1_abs
        stress_share = torch.where(
            stress_denom > 1e-24,
            n1_abs / stress_denom.clamp_min(1e-24),
            torch.zeros_like(n1_abs),
        ).clamp(0.0, 1.0) * mask64

        # Lower-bound proximity in [0, 1]
        dist_lo = (D64.clamp_min(1e-30).log() - math.log(self.d_min)).clamp_min(0.0)
        bound_prox = torch.exp(-2.0 * dist_lo) * mask64

        # Relative edge material cost share log(C_e / mean(C))
        c_mean = (c_e * mask64).sum(dim=-1, keepdim=True) / n_edges64
        rel_cost = (c_e / c_mean.clamp_min(1e-30)).clamp_min(1e-4).log().clamp(-4.0, 4.0) * mask64

        next_state = {
            "info": info,
            "log_D": log_D,
            "log_star": log_star,
            "total_backtracks": int(domain_state.get("total_backtracks", 0)),
            "last_backtrack_steps": int(domain_state.get("last_backtrack_steps", 0)),
            "backtrack_events": int(domain_state.get("backtrack_events", 0)),
        }
        current_eval = {
            "total": info["total_obj"].to(batch.lengths.dtype),
            "diss": info["total_diss"].to(batch.lengths.dtype),
            "n1": info["mean_n1"].to(batch.lengths.dtype),
            "nom_feasible_strict": torch.ones(info["total_obj"].shape, dtype=torch.bool, device=info["total_obj"].device),
        }
        return DomainStepFeedback(
            delta_base=delta_base,
            tau=tau,
            r_abs_mean=r_abs_mean,
            stress_share=stress_share,
            bottleneck_lev=info["ell_e"].clamp(0.0, 1.0) * mask64,
            bound_proximity=bound_prox,
            rel_cost_share=rel_cost,
            edge_mask=mask,
            max_log_step=self.max_log_step,
            state=next_state,
            current_eval=current_eval,
        )

    def _candidate_from_alpha(
        self,
        log_w: torch.Tensor,
        log_star: torch.Tensor,
        alpha_e: torch.Tensor,
        L64: torch.Tensor,
        B64: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        if self.max_log_step is None:
            raw = ((1.0 - alpha_e) * log_w + alpha_e * log_star).exp()
        else:
            step_log = (alpha_e * (log_star - log_w)).clamp(-self.max_log_step, self.max_log_step)
            raw = (log_w + step_log).exp()
        return project_budget(raw, L64, B64, self.gamma, edge_mask=mask, d_min=self.d_min)

    def apply_step(
        self,
        w: torch.Tensor,
        delta_applied: torch.Tensor,
        batch: GraphBatch,
        domain_state: Dict[str, Any],
        scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        L64 = batch.lengths.to(torch.float64)
        B64 = batch.budget.to(torch.float64)
        mask = batch.edge_mask.bool()
        D64 = w.to(torch.float64)

        # Direct fallback for standalone unit tests calling apply_step(w, delta_applied, batch, {})
        if scale is None or "log_D" not in domain_state or "log_star" not in domain_state:
            return project_budget(
                D64 * delta_applied.to(torch.float64).exp(),
                L64, B64, self.gamma, edge_mask=mask, d_min=self.d_min,
            ).to(w.dtype)

        log_D_det = domain_state["log_D"]
        log_star = domain_state["log_star"]
        prev_info = domain_state["info"]
        log_w = D64.clamp_min(1e-30).log() if torch.is_grad_enabled() else log_D_det
        scale64 = scale.to(torch.float64)

        cur_alpha = torch.full((D64.shape[0], 1), self.damping, dtype=torch.float64, device=D64.device)
        alpha_e = cur_alpha * scale64
        D_cand = self._candidate_from_alpha(log_w, log_star, alpha_e, L64, B64, mask)

        if not self.monotone_safeguard:
            domain_state["info"] = self._eval_ti(D_cand.detach(), batch)
            domain_state["last_backtrack_steps"] = 0
            return D_cand

        cand_info = self._eval_ti(D_cand.detach(), batch)
        accepted = cand_info["total_obj"] <= prev_info["total_obj"] + 1e-12
        if accepted.all():
            domain_state["info"] = cand_info
            domain_state["last_backtrack_steps"] = 0
            return D_cand

        # Exact 6-step per-graph monotone backtracking matching run_generalized_physarum_fixed_point
        with torch.no_grad():
            best_D = torch.where(accepted.unsqueeze(-1), D_cand.detach(), D64.detach())
            best_obj = torch.where(accepted, cand_info["total_obj"], prev_info["total_obj"])
            best_alpha_mult = torch.where(
                accepted.unsqueeze(-1),
                cur_alpha,
                torch.zeros_like(cur_alpha),
            )
            scale_det = scale64.detach()
            bt_steps = 0
            for _bt in range(6):
                if accepted.all():
                    break
                bt_steps += 1
                cur_alpha = torch.where(accepted.unsqueeze(-1), cur_alpha, 0.5 * cur_alpha)
                D_try = self._candidate_from_alpha(
                    log_D_det, log_star, cur_alpha * scale_det, L64, B64, mask,
                )
                try_info = self._eval_ti(D_try, batch)
                improve = (~accepted) & (try_info["total_obj"] <= best_obj + 1e-12)
                best_D = torch.where(improve.unsqueeze(-1), D_try, best_D)
                best_obj = torch.where(improve, try_info["total_obj"], best_obj)
                best_alpha_mult = torch.where(improve.unsqueeze(-1), cur_alpha, best_alpha_mult)
                accepted = accepted | improve

            domain_state["info"] = self._eval_ti(best_D, batch)
            domain_state["last_backtrack_steps"] = bt_steps
            domain_state["total_backtracks"] = int(domain_state.get("total_backtracks", 0)) + bt_steps
            domain_state["backtrack_events"] = int(domain_state.get("backtrack_events", 0)) + 1

        if not torch.is_grad_enabled():
            return best_D

        # Differentiable evaluation at the accepted per-graph backtracking factor during training
        D_acc = self._candidate_from_alpha(log_w, log_star, best_alpha_mult * scale64, L64, B64, mask)
        return torch.where(accepted.unsqueeze(-1), D_acc, D64)

    def compute_loss(self, w: torch.Tensor, batch: GraphBatch) -> Dict[str, torch.Tensor]:
        from . import baselines as base
        return base.compute_objective(
            w.to(batch.lengths.dtype), batch,
            gamma=self.gamma,
            lambda_fail=self.lambda_fail,
            d_fail_ratio=self.d_fail_ratio,
            eps_reg=self.eps_reg,
            n1_mode=self.mode,
        )


class UnifiedStepScaleUpdater(nn.Module):
    """Identity-initialized, physics-agnostic per-edge step-size multiplier over GenFP.

    Learns ONLY a strictly positive multiplier s_e in [1/s_max, s_max]:
        delta_applied = clip(s_e * delta_base, -max_log_step, +max_log_step)
    At initialization (final linear weight=0, bias=0), s_e == 1.0 everywhere, so the
    rollout reproduces the domain's untouched analytical GenFP trajectory identically.
    """

    def __init__(
        self,
        *,
        hidden_dim: int = 64,
        s_max: float = 3.0,
        feature_subset: str = "full_8",
        consistency_beta: float = 0.7,
    ):
        super().__init__()
        if s_max <= 1.0:
            raise ValueError(f"s_max must be > 1.0, got {s_max}")
        if feature_subset not in FEATURE_SUBSETS:
            raise ValueError(f"Unknown feature_subset '{feature_subset}'; expected one of {tuple(FEATURE_SUBSETS)}")
        self.hidden_dim = int(hidden_dim)
        self.s_max = float(s_max)
        self.log_s_max = math.log(self.s_max)
        self.feature_subset = feature_subset
        self.active_indices: Tuple[int, ...] = FEATURE_SUBSETS[feature_subset]
        self.in_dim = len(self.active_indices)
        self.consistency_beta = float(consistency_beta)
        self.last_domain_state: Dict[str, Any] = {}

        self.net = nn.Sequential(
            nn.Linear(self.in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        # STRICT ZERO INITIALIZATION -> exact identity recovery (scale_e == 1.0) at epoch 0!
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def init_updater_state(self, w0: torch.Tensor) -> Dict[str, Any]:
        net_dtype = self.net[0].weight.dtype
        return {
            "m_drive": torch.zeros(w0.shape, dtype=net_dtype, device=w0.device),
            "v_drive": torch.zeros(w0.shape, dtype=net_dtype, device=w0.device),
            "step": 0,
        }

    def build_features(
        self,
        fb: DomainStepFeedback,
        updater_state: Dict[str, Any],
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Assemble dimensionless features inside @torch.no_grad() with strict 0/0 & padding guards."""
        with torch.no_grad():
            net_dtype = self.net[0].weight.dtype
            mask = fb.edge_mask.bool()
            mask_f = mask.to(net_dtype)
            n_edges = mask_f.sum(dim=-1, keepdim=True).clamp_min(1.0)

            db = fb.delta_base.detach().to(net_dtype) * mask_f
            db_rms_raw = torch.sqrt((db * db * mask_f).sum(dim=-1, keepdim=True) / n_edges)
            db_norm = torch.where(
                db_rms_raw > 1e-12,
                db / db_rms_raw.clamp_min(1e-12),
                torch.zeros_like(db),
            ) * mask_f

            tau = fb.tau.detach().to(net_dtype) * mask_f
            tau_rms_raw = torch.sqrt((tau * tau * mask_f).sum(dim=-1, keepdim=True) / n_edges)
            tau_norm = torch.where(
                tau_rms_raw > 1e-12,
                tau / tau_rms_raw.clamp_min(1e-12),
                torch.zeros_like(tau),
            ) * mask_f

            step_next = int(updater_state["step"]) + 1
            beta = self.consistency_beta
            m_prev = updater_state["m_drive"].to(net_dtype)
            v_prev = updater_state["v_drive"].to(net_dtype)
            m_new = (beta * m_prev + (1.0 - beta) * db_norm) * mask_f
            v_new = (beta * v_prev + (1.0 - beta) * (db_norm * db_norm)) * mask_f
            bc = 1.0 - (beta ** step_next)
            m_hat = m_new / bc
            v_hat = (v_new / bc).clamp_min(0.0)
            consistency = (m_hat / (v_hat.sqrt() + 1e-3)).clamp(-3.0, 3.0) * mask_f

            # Graph-level KKT relative residual (strictly finite even when r_abs_mean == 0)
            r_abs = fb.r_abs_mean.detach().to(net_dtype)
            cv_kkt = torch.where(
                r_abs > 1e-12,
                tau_rms_raw / r_abs.clamp_min(1e-12),
                torch.zeros_like(tau_rms_raw),
            )
            glob_res = torch.log(cv_kkt + 1e-4).clamp(-6.0, 3.0).expand_as(db) * mask_f

            all_8 = [
                torch.asinh(db_norm),
                torch.asinh(tau_norm),
                consistency,
                fb.stress_share.detach().to(net_dtype).clamp(0.0, 1.0) * mask_f,
                fb.bottleneck_lev.detach().to(net_dtype).clamp(0.0, 1.0) * mask_f,
                fb.bound_proximity.detach().to(net_dtype).clamp(0.0, 1.0) * mask_f,
                fb.rel_cost_share.detach().to(net_dtype).clamp(-4.0, 4.0) * mask_f,
                glob_res,
            ]
            selected = [all_8[idx] for idx in self.active_indices]
            phi = torch.stack(selected, dim=-1) * mask_f.unsqueeze(-1)
            new_state = {"m_drive": m_new, "v_drive": v_new, "step": step_next}
            return phi, new_state

    def predict_scale(self, phi: torch.Tensor, edge_mask: torch.Tensor) -> torch.Tensor:
        """Predict strictly positive per-edge multiplier s_e in [1/s_max, s_max] (1.0 on init & padding)."""
        raw = self.net(phi).squeeze(-1)
        log_scale = self.log_s_max * torch.tanh(raw)
        scale = torch.exp(log_scale)
        return torch.where(edge_mask, scale, torch.ones_like(scale))

    def step_once(
        self,
        w: torch.Tensor,
        batch: Any,
        adapter: TransportDomainAdapter,
        domain_state: Dict[str, Any],
        updater_state: Dict[str, Any],
        step_idx: int,
        num_steps: int,
    ) -> Tuple[torch.Tensor, Dict[str, Any], Dict[str, Any], torch.Tensor]:
        """Single online-compatible physical feedback + scaled GenFP update step."""
        fb = adapter.step_feedback(w, batch, domain_state, step_idx, num_steps)
        phi, next_updater_state = self.build_features(fb, updater_state)
        scale_net = self.predict_scale(phi, fb.edge_mask)
        scale = scale_net.to(w.dtype)

        mask_f = fb.edge_mask.to(w.dtype)
        delta_scaled = scale * fb.delta_base.to(w.dtype)
        if fb.max_log_step is not None:
            delta_applied = delta_scaled.clamp(-fb.max_log_step, fb.max_log_step) * mask_f
        else:
            delta_applied = delta_scaled * mask_f

        w_next = adapter.apply_step(w, delta_applied, batch, fb.state, scale=scale)
        return w_next, fb.state, next_updater_state, scale

    def rollout(
        self,
        batch: Any,
        adapter: TransportDomainAdapter,
        *,
        num_steps: int = 15,
        return_all_w: bool = False,
        return_scales: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]], Optional[List[torch.Tensor]]]:
        """Unroll T steps on any TransportDomainAdapter (zero inference autograd under inference_mode)."""
        w, domain_state = adapter.init_state(batch)
        updater_state = self.init_updater_state(w)
        all_w: Optional[List[torch.Tensor]] = [] if return_all_w else None
        all_s: Optional[List[torch.Tensor]] = [] if return_scales else None

        for t in range(num_steps):
            w, domain_state, updater_state, scale = self.step_once(
                w, batch, adapter, domain_state, updater_state, t, num_steps
            )
            if all_w is not None:
                all_w.append(adapter.finalize_state(w, batch))
            if all_s is not None:
                all_s.append(scale.detach())

        self.last_domain_state = domain_state
        return adapter.finalize_state(w, batch), all_w, all_s


class UnifiedGraphScaleUpdater(UnifiedStepScaleUpdater):
    """Phase B: one learned scale per graph, broadcast over its valid edges."""

    def __init__(self, *, hidden_dim: int = 64):
        if not isinstance(hidden_dim, int) or isinstance(hidden_dim, bool) or hidden_dim <= 0:
            raise ValueError("hidden_dim must be a positive integer")
        super().__init__(hidden_dim=hidden_dim, s_max=5.0, feature_subset="dynamics_4")
        self.net = self.net[:-1]
        self.graph_readout = nn.Linear(2 * hidden_dim, 1)
        nn.init.zeros_(self.graph_readout.weight)
        nn.init.zeros_(self.graph_readout.bias)

    @staticmethod
    def _validate_mask(mask: torch.Tensor) -> None:
        if mask.ndim != 2 or mask.dtype != torch.bool or not mask.shape[0] or not mask.any(dim=1).all():
            raise ValueError("Every graph must have a nonempty Boolean valid-edge mask")

    def build_features(self, fb, updater_state):
        self._validate_mask(fb.edge_mask)
        for value in (fb.delta_base, fb.tau):
            if value.shape != fb.edge_mask.shape or not torch.isfinite(value[fb.edge_mask]).all():
                raise ValueError("Invalid GenFP feedback on a valid edge")
        if (fb.r_abs_mean.shape != (fb.edge_mask.shape[0], 1)
                or not torch.isfinite(fb.r_abs_mean).all() or (fb.r_abs_mean < 0).any()):
            raise ValueError("Invalid GenFP graph residual scale")
        clean_fb = replace(
            fb, delta_base=fb.delta_base.masked_fill(~fb.edge_mask, 0), tau=fb.tau.masked_fill(~fb.edge_mask, 0),
        )
        return super().build_features(clean_fb, updater_state)

    def pool(self, phi: torch.Tensor, edge_mask: torch.Tensor) -> torch.Tensor:
        self._validate_mask(edge_mask)
        if phi.shape != (*edge_mask.shape, self.in_dim) or not phi.is_floating_point():
            raise ValueError("Expected dynamics_4 features on the graph's edges")
        mask = edge_mask.unsqueeze(-1)
        clean_phi = phi.masked_fill(~mask, 0)
        if not torch.isfinite(clean_phi).all():
            raise ValueError("Invalid graph-policy feature on a valid edge")
        encoded = self.net(clean_phi)
        avg = encoded.masked_fill(~mask, 0).sum(dim=1) / edge_mask.sum(dim=1, keepdim=True)
        peak = encoded.masked_fill(~mask, -torch.inf).amax(dim=1)
        return torch.cat((avg, peak), dim=-1)

    def predict_scale(self, phi: torch.Tensor, edge_mask: torch.Tensor) -> torch.Tensor:
        raw = self.graph_readout(self.pool(phi, edge_mask))
        if raw.shape != (edge_mask.shape[0], 1) or not torch.isfinite(raw).all():
            raise ValueError("Expected one finite readout per graph")
        scale = torch.exp(self.log_s_max * torch.tanh(raw))
        return torch.where(edge_mask, scale, torch.ones_like(scale))


class ConstantScaleUpdater(nn.Module):
    """Zero-parameter uniform global step-scale control sharing the exact UnifiedStepScaleUpdater rollout.

    Setting `scale_value=1.0` reproduces untouched analytical GenFP identically; setting `scale_value=s_global`
    provides the controlled uniform-acceleration baseline required to isolate per-edge learning gains.
    """

    def __init__(self, scale_value: float = 1.0):
        super().__init__()
        if scale_value <= 0.0:
            raise ValueError(f"scale_value must be > 0, got {scale_value}")
        self.scale_value = float(scale_value)
        self.last_domain_state: Dict[str, Any] = {}

    def step_once(
        self,
        w: torch.Tensor,
        batch: Any,
        adapter: TransportDomainAdapter,
        domain_state: Dict[str, Any],
        step_idx: int,
        num_steps: int,
    ) -> Tuple[torch.Tensor, Dict[str, Any], torch.Tensor]:
        fb = adapter.step_feedback(w, batch, domain_state, step_idx, num_steps)
        scale = torch.where(
            fb.edge_mask,
            torch.full(w.shape, self.scale_value, dtype=w.dtype, device=w.device),
            torch.ones(w.shape, dtype=w.dtype, device=w.device),
        )
        mask_f = fb.edge_mask.to(w.dtype)
        delta_scaled = scale * fb.delta_base.to(w.dtype)
        if fb.max_log_step is not None:
            delta_applied = delta_scaled.clamp(-fb.max_log_step, fb.max_log_step) * mask_f
        else:
            delta_applied = delta_scaled * mask_f

        w_next = adapter.apply_step(w, delta_applied, batch, fb.state, scale=scale)
        return w_next, fb.state, scale

    def rollout(
        self,
        batch: Any,
        adapter: TransportDomainAdapter,
        *,
        num_steps: int = 15,
        return_all_w: bool = False,
        return_scales: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]], Optional[List[torch.Tensor]]]:
        w, domain_state = adapter.init_state(batch)
        all_w: Optional[List[torch.Tensor]] = [] if return_all_w else None
        all_s: Optional[List[torch.Tensor]] = [] if return_scales else None

        for t in range(num_steps):
            w, domain_state, scale = self.step_once(w, batch, adapter, domain_state, t, num_steps)
            if all_w is not None:
                all_w.append(adapter.finalize_state(w, batch))
            if all_s is not None:
                all_s.append(scale.detach())

        self.last_domain_state = domain_state
        return adapter.finalize_state(w, batch), all_w, all_s
