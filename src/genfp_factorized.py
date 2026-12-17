"""Factorized GenFP edge response: global step scale times zero-mean-log relative response.

Strictly preserves the existing GenFP theory, material coordinates, weighted entropic mirror
operator, and Armijo backtracking. Only changes how the positive per-edge response `s_e` is
parameterized prior to `material_mirror_step`:

    s_e = s_global * r_e,     where  mean_{e in E_valid}(log r_e) == 0  identically.

Supports four controlled ablation modes sharing the exact same 4-channel accepted-step
observation `(abundance, box_pos, norm_g, delta_g)`:
  1. `unit`:                   s_global = 1,             r_e = 1
  2. `fixed_global(c)`:        s_global = c,             r_e = 1
  3. `learned_global`:         s_global = exp(b tanh g), r_e = 1  (masked mean+max edge pooling)
  4. `frozen_global + rel`:    s_global = frozen(x, g),  r_e = exp(b_rel * centered(tanh z_e))
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .genfp_policy import _observations


DEFAULT_LOG_BOUND = math.log(5.0)


def _history_features(chart, shares, feedback, previous):
    """Build exact 4-channel edge observations `(abundance, pos, norm_g, delta_g)` without mutating history."""
    obs = _observations(chart, shares, feedback)
    benefit = obs[..., 2].detach()
    delta = torch.zeros_like(benefit) if previous is None else (benefit - previous)
    delta = torch.where(chart.edge_mask, delta, 0.0)
    feats = torch.cat((obs, delta.unsqueeze(-1)), dim=-1)
    return feats, benefit


def _universal_dynamics_features(chart, shares, feedback, state, *, ema_beta: float = 0.7):
    """Build 7 purely domain-agnostic material-dynamics channels from `(chart, shares, feedback)`.

    Channels (all strictly permutation-, padding-, and objective-scale-invariant, zero physics-specific terms):
      0: abundance          = log(|E| * x_e)
      1: box_pos            = (x_e - lower_e) / (upper_e - lower_e) in [0, 1]
      2: norm_g             = unweighted centered-RMS-normalized share benefit
      3: delta_g            = 1-step change in norm_g across accepted states
      4: weighted_drive     = asinh((g_e - nu_x) / rms_x(g)), where nu_x = sum_j x_j g_j (Theorem §4.1)
      5: ema_drive          = bias-corrected EMA (beta=0.7) of weighted_drive across accepted steps
      6: prev_log_dx        = asinh(log(x_t / x_{t-1}) / 0.25), 0 at step 0
    """
    mask = chart.edge_mask
    obs = _observations(chart, shares, feedback)
    benefit = obs[..., 2].detach()
    prev_benefit = None if state is None else state["benefit"]
    delta = torch.zeros_like(benefit) if prev_benefit is None else (benefit - prev_benefit)
    delta = torch.where(mask, delta, 0.0)

    g = feedback.share_benefit
    if feedback.left_share_benefit is not None:
        g = 0.5 * g + 0.5 * feedback.left_share_benefit
    g = torch.where(mask, g.double(), 0.0)
    scale = g.abs().amax(-1, keepdim=True)
    scaled = g / torch.where(scale > 0.0, scale, 1.0)
    x = torch.where(mask, shares.detach().double(), 0.0)
    x_sum = x.sum(-1, keepdim=True).clamp_min(1e-15)
    nu_x = (x * scaled).sum(-1, keepdim=True) / x_sum
    w_cent = torch.where(mask, scaled - nu_x, 0.0)
    w_rms = ((x * w_cent.square()).sum(-1, keepdim=True) / x_sum).sqrt()
    w_drive = torch.asinh(w_cent / torch.where(w_rms > 1e-12, w_rms, 1.0))
    w_drive = torch.where(mask, w_drive, 0.0).detach()

    if state is None:
        step = 1
        ema_raw = (1.0 - ema_beta) * w_drive
        prev_log_dx = torch.zeros_like(w_drive)
    else:
        step = state["step"] + 1
        ema_raw = ema_beta * state["ema_raw"] + (1.0 - ema_beta) * w_drive
        prev_x = state["shares"]
        ratio = torch.where(mask, x.clamp_min(1e-30) / prev_x.clamp_min(1e-30), 1.0)
        prev_log_dx = torch.where(mask, torch.asinh(ratio.log() / 0.25), 0.0).detach()
    ema_drive = torch.where(mask, ema_raw / (1.0 - ema_beta**step), 0.0).detach()

    feats = torch.cat(
        (obs, delta.unsqueeze(-1), w_drive.unsqueeze(-1), ema_drive.unsqueeze(-1), prev_log_dx.unsqueeze(-1)),
        dim=-1,
    )
    next_state = {"benefit": benefit, "ema_raw": ema_raw.detach(), "shares": x.detach(), "step": step}
    return feats, next_state


class ConstantGlobalScalePolicy(nn.Module):
    """Fixed positive scalar step scale `s_e = scale` on all valid edges (zero learnable parameters)."""

    def __init__(self, scale: float = 1.0):
        super().__init__()
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError("Global scale must be positive and finite")
        self.scale = float(scale)

    def forward(self, *args, **kwargs):
        raise RuntimeError("Bind the factorized policy to a fresh rollout before use")

    def global_scale(self, chart, shares, feats):
        return torch.full(
            (shares.shape[0], 1),
            self.scale,
            dtype=torch.float64,
            device=shares.device,
        )

    def bind_rollout(self):
        def respond(chart, shares, feedback):
            mask = chart.edge_mask
            return torch.where(mask, torch.full_like(shares.double(), self.scale), 1.0)

        return respond


class LearnedGlobalScalePolicy(nn.Module):
    """Graph-level step scale `s_global in [1/5, 5]` via masked mean+max pooling over valid edges.

    Zero-initialized final readout guarantees `s_global == 1.0` identically at initialization.
    Padding edges strictly never participate in mean or max reductions.
    """

    def __init__(self, width: int = 32, log_bound: float = DEFAULT_LOG_BOUND):
        super().__init__()
        if not math.isfinite(log_bound) or log_bound <= 0.0:
            raise ValueError("log_bound must be positive and finite")
        self.width = int(width)
        self.log_bound = float(log_bound)
        self.encoder = nn.Sequential(
            nn.Linear(4, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(2 * width, width),
            nn.SiLU(),
            nn.Linear(width, 1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, *args, **kwargs):
        raise RuntimeError("Bind the factorized policy to a fresh rollout before use")

    def global_scale(self, chart, shares, feats):
        mask = chart.edge_mask
        if not mask.any(-1).all():
            raise ValueError("Every graph must have at least one valid edge")
        B, M = mask.shape
        param = self.encoder[0].weight
        valid_h = self.encoder(feats[mask].to(param))
        H = valid_h.shape[-1]
        full_h = torch.zeros((B, M, H), dtype=valid_h.dtype, device=valid_h.device)
        full_h[mask] = valid_h
        count = mask.sum(dim=-1, keepdim=True).to(valid_h.dtype)
        h_mean = full_h.sum(dim=1) / count
        h_max = full_h.masked_fill(~mask.unsqueeze(-1), -torch.inf).amax(dim=1)
        pooled = torch.cat((h_mean, h_max), dim=-1)
        raw = self.head(pooled).double()
        log_g = self.log_bound * raw.tanh()
        return log_g.exp()  # [B, 1]

    def bind_rollout(self):
        previous = None

        def respond(chart, shares, feedback):
            nonlocal previous
            feats, benefit = _history_features(chart, shares, feedback, previous)
            previous = benefit
            s_global = self.global_scale(chart, shares, feats)
            return torch.where(chart.edge_mask, s_global.expand_as(shares.double()), 1.0)

        return respond


FEATURE_DIMS = {"history4": 4, "universal_dyn7": 7}
RELATIVE_HEAD_MODES = ("pointwise", "capacity", "neighborhood")


class _EdgeIncidence:
    """Bind valid edges to two endpoints, independent of padding and edge orientation."""

    def __init__(self, graph):
        edges, nodes, mask = graph.edge_index, graph.node_mask, graph.edge_mask
        if (
            mask.ndim != 2 or nodes.ndim != 2 or nodes.shape[0] != mask.shape[0]
            or mask.dtype != torch.bool or nodes.dtype != torch.bool
            or edges.shape != (mask.shape[0], 2, mask.shape[1]) or edges.dtype != torch.long
            or edges.device != mask.device or nodes.device != mask.device
            or nodes.shape[1] == 0 or not mask.any(-1).all()
        ):
            raise ValueError("Invalid graph incidence, node mask, or edge mask")
        endpoints = edges.transpose(1, 2)[mask]
        if ((endpoints < 0) | (endpoints >= nodes.shape[1])).any():
            raise ValueError("A valid edge endpoint is out of range")
        batch = mask.nonzero(as_tuple=True)[0]
        if not nodes[batch[:, None], endpoints].all() or (endpoints[:, 0] == endpoints[:, 1]).any():
            raise ValueError("Valid edges must join distinct valid nodes")
        self.mask = mask
        self.num_nodes = nodes.numel()
        self.endpoints = endpoints + batch[:, None] * nodes.shape[1]
        self.flat_endpoints = self.endpoints.flatten()
        degree = torch.bincount(self.flat_endpoints, minlength=self.num_nodes)
        self.count_other = degree[self.endpoints] - 1

    def mean_other(self, hidden):
        incident = hidden.new_zeros((self.num_nodes, hidden.shape[-1])).index_add(
            0, self.flat_endpoints, hidden.repeat_interleave(2, dim=0),
        )
        # Remove the target edge from each endpoint's neighborhood.
        count = self.count_other.unsqueeze(-1)
        neighbors = (incident[self.endpoints] - hidden[:, None]) / count.clamp_min(1)
        mean = torch.where(count > 0, neighbors, 0.0).mean(dim=1)
        return mean, (self.count_other > 0).any(dim=-1)


class CenteredRelativeEdgeHead(nn.Module):
    """Per-edge relative response `r_e` with EXACT zero mean log on valid edges: mean(log r_e) == 0.

    Parameterization on valid edges E_valid:
        q_e = tanh(z_e) in (-1, 1)
        v_e = 0.5 * (q_e - mean_{E_valid}(q)) in (-1, 1),   mean(v) == 0 identically
        r_e = exp(log_bound * v_e) in (exp(-log_bound), exp(log_bound))
    Zero-initialized final readout yields `z_e == 0 -> r_e == 1` identically.
    """

    def __init__(
        self, width: int = 32, log_bound: float = DEFAULT_LOG_BOUND, *,
        in_dim: int = 4, mode: str = "pointwise",
    ):
        super().__init__()
        if not math.isfinite(log_bound) or log_bound <= 0.0:
            raise ValueError("log_bound must be positive and finite")
        if mode not in RELATIVE_HEAD_MODES:
            raise ValueError(f"Unsupported relative head: {mode}")
        self.width = int(width)
        self.in_dim = int(in_dim)
        self.log_bound = float(log_bound)
        self.mode = mode
        self.net = nn.Sequential(
            nn.Linear(self.in_dim, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        if mode != "pointwise":
            # Preserve the backbone initialization and the subsequent CPU data shuffle.
            with torch.random.fork_rng(devices=[]):
                self.message_encoder = nn.Sequential(nn.Linear(self.in_dim, width), nn.SiLU())
                self.message_readout = nn.Linear(width, 1)
            nn.init.zeros_(self.message_readout.weight)
            nn.init.zeros_(self.message_readout.bias)

    def raw_logits(self, chart, feats, incidence=None):
        param = self.net[0].weight
        obs = feats[chart.edge_mask].to(param)
        raw = self.net(obs).flatten()
        if self.mode == "pointwise":
            return raw
        hidden = self.message_encoder(obs)
        if self.mode == "capacity":
            return raw + self.message_readout(hidden).flatten()
        if incidence is None:
            raise ValueError("The neighborhood response requires bound graph incidence")
        message, has_neighbors = incidence.mean_other(hidden)
        residual = self.message_readout(message).flatten()
        return raw + torch.where(has_neighbors, residual, 0.0)

    def relative_log_response(self, chart, shares, feats, *, incidence=None):
        mask = chart.edge_mask
        if not mask.any(-1).all():
            raise ValueError("Every graph must have at least one valid edge")
        raw = self.raw_logits(chart, feats, incidence).double()
        q_full = torch.zeros_like(shares.double()).masked_scatter(mask, raw.tanh())
        count = mask.sum(dim=-1, keepdim=True).double()
        q_mean = q_full.sum(dim=-1, keepdim=True) / count
        v = torch.where(mask, 0.5 * (q_full - q_mean), 0.0)
        return self.log_bound * v

    def relative_response(self, chart, shares, feats, *, incidence=None):
        log_r = self.relative_log_response(chart, shares, feats, incidence=incidence)
        return torch.where(chart.edge_mask, log_r.exp(), 1.0)


class FactorizedResponsePolicy(nn.Module):
    """Explicit factorized response `s_e = s_global * r_e` with frozen global scale and trainable relative head."""

    def __init__(
        self,
        global_policy: ConstantGlobalScalePolicy | LearnedGlobalScalePolicy,
        *,
        rel_width: int = 32,
        rel_log_bound: float = DEFAULT_LOG_BOUND,
        freeze_global: bool = True,
        feature_mode: str = "history4",
        relative_head_mode: str = "pointwise",
    ):
        super().__init__()
        if feature_mode not in FEATURE_DIMS:
            raise ValueError(f"Unsupported feature_mode: {feature_mode}")
        if relative_head_mode != "pointwise" and (
            feature_mode != "universal_dyn7" or not freeze_global
            or not isinstance(global_policy, ConstantGlobalScalePolicy)
        ):
            raise ValueError("Residual head controls require UniversalDyn7 and the same fixed global scale")
        self.feature_mode = feature_mode
        self.relative_head_mode = relative_head_mode
        self.global_policy = global_policy
        self.relative_head = CenteredRelativeEdgeHead(
            width=rel_width, log_bound=rel_log_bound, in_dim=FEATURE_DIMS[feature_mode],
            mode=relative_head_mode,
        )
        self.freeze_global = bool(freeze_global)
        if self.freeze_global:
            for p in self.global_policy.parameters():
                p.requires_grad_(False)

    def forward(self, *args, **kwargs):
        raise RuntimeError("Bind the factorized policy to a fresh rollout before use")

    def bind_rollout(self, *, graph=None, log_var_sink: list | None = None):
        state = None
        incidence = None
        if self.relative_head_mode == "neighborhood":
            if graph is None:
                raise ValueError("Bind the neighborhood response to a graph before the rollout")
            incidence = _EdgeIncidence(graph)

        def respond(chart, shares, feedback):
            nonlocal state
            if incidence is not None and state is None and not torch.equal(chart.edge_mask, incidence.mask):
                raise ValueError("Graph incidence and material edge masks differ")
            if self.feature_mode == "universal_dyn7":
                feats, state = _universal_dynamics_features(chart, shares, feedback, state)
                global_feats = feats[..., :4]
            else:
                feats, state = _history_features(chart, shares, feedback, state)
                global_feats = feats
            if self.freeze_global:
                with torch.no_grad():
                    s_global = self.global_policy.global_scale(chart, shares, global_feats)
            else:
                s_global = self.global_policy.global_scale(chart, shares, global_feats)
            log_r = self.relative_head.relative_log_response(chart, shares, feats, incidence=incidence)
            if log_var_sink is not None:
                log_var_sink.append(log_r[chart.edge_mask].square().mean())
            r_edge = torch.where(chart.edge_mask, log_r.exp(), 1.0)
            return torch.where(chart.edge_mask, s_global * r_edge, 1.0)

        return respond


def bind_response(policy, graph, *, log_var_sink=None):
    """Bind a fresh response policy, leaving the original unit path intact."""
    if policy is None:
        return None
    if isinstance(policy, FactorizedResponsePolicy):
        return policy.bind_rollout(graph=graph, log_var_sink=log_var_sink)
    return policy.bind_rollout()
