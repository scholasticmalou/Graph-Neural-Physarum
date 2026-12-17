"""A fused CUDA implementation of the reference entropic material candidate."""

from __future__ import annotations

import math
from numbers import Real
import struct

import torch

from .material_coordinates import MaterialCoordinates
from .material_update import _BUDGET_ATOL, _MAX_INPUT_ATOL, _SUM_ROUNDOFF, MaterialCandidate, MaterialUpdateNumericsError


def _bits(value: float) -> int:
    return struct.unpack("<q", struct.pack("<d", float(value)))[0]


@torch.no_grad()
def cuda_material_mirror_step(
    chart: MaterialCoordinates, shares: torch.Tensor, share_benefit: torch.Tensor, *,
    eta: float, response: torch.Tensor | None = None, left_share_benefit: torch.Tensor | None = None,
    input_atol: float = 1e-10,
) -> MaterialCandidate:
    """Emit the same certified FP64 candidate with one device-side root solve."""
    mask = chart.edge_mask
    if not mask.is_cuda or mask.shape[-1] > 4096:
        raise ValueError("Fused material update requires CUDA and at most 4096 edges per graph")
    if not isinstance(eta, Real) or isinstance(eta, bool) or not math.isfinite(eta) or eta <= 0:
        raise ValueError("Material step eta must be positive and finite")
    if not math.isfinite(input_atol) or not 0 <= input_atol <= _MAX_INPUT_ATOL:
        raise ValueError("Invalid material input tolerance")
    fields = (shares, share_benefit, response, left_share_benefit, chart.lower, chart.upper)
    for field in fields:
        if field is not None and (field.shape != mask.shape or field.device != mask.device or not field.is_floating_point()):
            raise ValueError("Expected a floating value for each edge on the chart device")
        if field is not None and field.requires_grad:
            raise ValueError("Material step is forward only")

    try:
        import triton
        from ._material_cuda_kernel import material_root
    except ImportError as exc:
        raise RuntimeError("Fused material update requires the optional Triton runtime") from exc

    x, g = shares.double().contiguous(), share_benefit.double().contiguous()
    g_left = g if left_share_benefit is None else left_share_benefit.double().contiguous()
    s = g if response is None else response.double().contiguous()
    candidate = torch.empty_like(x)
    status = torch.empty((mask.shape[0],), dtype=torch.int32, device=mask.device)
    block = triton.next_power_of_2(mask.shape[-1])
    with torch.cuda.device(mask.device):
        material_root[(mask.shape[0],)](
            x, g, g_left, s, chart.lower.contiguous(), chart.upper.contiguous(), mask.contiguous(),
            candidate, status, _bits(eta), _bits(input_atol), mask.shape[-1], block,
            left_share_benefit is not None, response is not None,
            _BUDGET_ATOL - _SUM_ROUNDOFF, _SUM_ROUNDOFF, num_warps=1 if block <= 128 else 4,
            enable_fp_fusion=False,
        )
    budget = candidate.sum(-1) - 1.0
    box = torch.maximum(chart.lower - candidate, candidate - chart.upper).clamp_min(0.0).amax(-1)
    valid = torch.where(mask, torch.isfinite(candidate) & (candidate > 0.0), candidate == 0.0).all(-1)
    bad = ~valid | (budget.abs() > _BUDGET_ATOL) | (box != 0.0)
    code = torch.where((status == 0) & bad, 4, status).max().item()
    if code == 1:
        raise ValueError("Material shares fail budget, bounds, or padding validation")
    if code == 2:
        raise ValueError("Invalid material benefit, directional branch, or response")
    if code == 3:
        raise ValueError("Material box is empty at the required budget precision")
    if code:
        raise MaterialUpdateNumericsError("Fused CUDA budget multiplier could not be certified in FP64")
    return MaterialCandidate(candidate, budget, box)
