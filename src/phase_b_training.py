"""Training primitives for the two-domain Phase B graph policy."""

from __future__ import annotations

import math

import torch

from .unified_updater import LinearKirchhoffAdapter, UnifiedGraphScaleUpdater, WaterHydraulicsAdapter


def training_denominator(raw_train_ref: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Freeze a per-graph reference denominator from this domain's training set."""
    if raw_train_ref.ndim != 1 or not raw_train_ref.numel() or (
        not torch.isfinite(raw_train_ref).all() or (raw_train_ref < 0).any()
    ):
        raise ValueError("Expected finite nonnegative per-graph training references")
    eps = 1e-3 * float(raw_train_ref.detach().double().quantile(0.5))
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("The training reference median must be strictly positive")
    return raw_train_ref.detach().double().clamp_min(eps), eps


def domain_loss(model, adapter, batch, scale: torch.Tensor, *, steps: int = 15) -> torch.Tensor:
    if steps <= 0 or scale.shape != (batch.batch_size,) or scale.requires_grad:
        raise ValueError("Expected one frozen positive normalization denominator per graph")
    if not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Invalid normalization denominator")
    final, _, _ = model.rollout(batch, adapter, num_steps=steps)
    total = adapter.compute_loss(final, batch)["total"]
    if total.shape != scale.shape or not torch.isfinite(total).all():
        raise ValueError("Invalid per-graph task objective")
    return (total.double() / scale.to(total.device)).mean()


def joint_train_step(
    model: UnifiedGraphScaleUpdater, optimizer: torch.optim.Optimizer, linear, water, *, steps: int = 15,
    max_grad_norm: float | None = None,
) -> dict[str, float]:
    """Accumulate equal domain means, then update exactly once on the shared parameters."""
    if not isinstance(model, UnifiedGraphScaleUpdater) or not isinstance(linear[0], LinearKirchhoffAdapter) or not isinstance(water[0], WaterHydraulicsAdapter):
        raise TypeError("The joint step requires one graph policy and both physical adapters")
    params = tuple(p for p in model.parameters() if p.requires_grad)
    if not params or {id(p) for group in optimizer.param_groups for p in group["params"]} != {id(p) for p in params}:
        raise ValueError("Optimizer must own exactly the shared policy parameters")
    if max_grad_norm is not None and (not math.isfinite(max_grad_norm) or max_grad_norm <= 0):
        raise ValueError("Invalid gradient clipping bound")
    optimizer.zero_grad(set_to_none=True)
    metrics = {}
    for domain, (adapter, batch, scale) in (("linear", linear), ("water", water)):
        loss = domain_loss(model, adapter, batch, scale, steps=steps)
        grads = torch.autograd.grad(loss, params)
        grad_norm = torch.linalg.vector_norm(torch.stack([g.detach().norm() for g in grads]))
        if not torch.isfinite(grad_norm):
            optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError(f"Non-finite {domain} training gradient")
        metrics[f"{domain}_loss"] = float(loss.detach())
        metrics[f"{domain}_grad_norm"] = float(grad_norm)
        for param, grad in zip(params, grads):
            if param.grad is None:
                param.grad = grad.detach() * 0.5
            else:
                param.grad.add_(grad.detach(), alpha=0.5)
    if max_grad_norm is not None:
        torch.nn.utils.clip_grad_norm_(params, max_grad_norm, error_if_nonfinite=True)
    optimizer.step()
    return metrics
