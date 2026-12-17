"""Box-constrained exponential normalization on material shares."""

import torch

from .material_coordinates import MaterialCoordinates


class _BoxSoftmaxVJP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, shares, free):
        ctx.save_for_backward(torch.where(free, shares, 0.0))
        return shares

    @staticmethod
    def backward(ctx, upstream):
        (mass,) = ctx.saved_tensors
        total = mass.sum(-1, keepdim=True)
        mean = (mass * upstream).sum(-1, keepdim=True) / torch.where(total > 0, total, 1.0)
        return mass * (upstream - mean), None, None


@torch.no_grad()
def _normalize(logits, lo, hi, mask):
    z = logits.masked_fill(~mask, -torch.inf)
    z = z - z.amax(-1, keepdim=True)
    result = z.softmax(-1)
    constrained = ((result < lo) | (result > hi)).any(-1)
    if constrained.any():
        zz, lower, upper, valid = z[constrained], lo[constrained], hi[constrained], mask[constrained]
        log_lo = torch.where(valid, lower, 1.0).log()
        log_hi = torch.where(valid, upper, 1.0).log()
        left = (zz - log_hi).masked_fill(~valid, torch.inf).amin(-1, keepdim=True)
        right = (zz - log_lo).masked_fill(~valid, -torch.inf).amax(-1, keepdim=True)
        for _ in range(64):
            mid = 0.5 * left + 0.5 * right
            mass = (zz - mid).clamp(min=log_lo, max=log_hi).exp().clamp(min=lower, max=upper)
            too_high = mass.sum(-1, keepdim=True) > 1.0
            left = torch.where(too_high, mid, left)
            right = torch.where(too_high, right, mid)
        gap = zz - (0.5 * left + 0.5 * right)
        interior = gap.clamp(min=log_lo, max=log_hi).exp().clamp(min=lower, max=upper)
        clipped = torch.where(gap <= log_lo, lower, torch.where(gap >= log_hi, upper, interior))
        clipped = torch.where(lower.sum(-1, keepdim=True) >= 1.0, lower, clipped)
        clipped = torch.where(upper.sum(-1, keepdim=True) <= 1.0, upper, clipped)
        result[constrained] = clipped
    return result


def box_softmax(logits: torch.Tensor, chart: MaterialCoordinates) -> torch.Tensor:
    """Compute the unique feasible share vector and its stable-branch VJP."""
    mask = chart.edge_mask
    if logits.shape != mask.shape or logits.device != mask.device or not logits.is_floating_point():
        raise ValueError("Expected floating logits with one value per material coordinate")
    z = logits.double()
    lo, hi = chart.lower, chart.upper.clamp_max(1.0)
    if lo.requires_grad or hi.requires_grad:
        raise ValueError("Material bounds must be fixed during policy differentiation")
    if not torch.where(mask, z.isfinite(), True).all():
        raise ValueError("Valid material logits must be finite")
    shares = _normalize(z, lo, hi, mask)
    if (
        not shares.isfinite().all() or ((shares < lo) | (shares > hi)).any()
        or ((shares.sum(-1) - 1.0).abs() >= 1e-12).any()
    ):
        raise FloatingPointError("BoxSoftmax failed to resolve budget and bounds in float64")
    free = mask & (shares > lo) & (shares < hi)
    return _BoxSoftmaxVJP.apply(z, shares, free)
