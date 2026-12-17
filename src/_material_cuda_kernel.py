"""Optional Triton kernel for the FP64 box-entropy dual root."""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _any(flag):
    return tl.max(flag.to(tl.int32), axis=0) != 0


@triton.jit
def material_root(
    X, G, G_LEFT, S, LOWER, UPPER, MASK, OUT, STATUS, eta_bits, input_tol_bits,
    edges: tl.constexpr, block: tl.constexpr, has_left: tl.constexpr, has_response: tl.constexpr,
    stop_tol: tl.constexpr, sum_roundoff: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, block)
    real = col < edges
    loc = row * edges + col
    eta = eta_bits.to(tl.int64).to(tl.float64, bitcast=True)
    input_tol = input_tol_bits.to(tl.int64).to(tl.float64, bitcast=True)
    inf = float("inf")
    valid = tl.load(MASK + loc, real, other=0)
    x = tl.load(X + loc, real, other=0.0)
    lo = tl.load(LOWER + loc, real, other=0.0)
    raw_hi = tl.load(UPPER + loc, real, other=0.0)
    hi = tl.minimum(raw_hi, 1.0)
    g = tl.load(G + loc, real, other=0.0)
    if has_left:
        g_left = tl.load(G_LEFT + loc, real, other=0.0)
    else:
        g_left = g
    if has_response:
        s = tl.load(S + loc, real, other=1.0)
    else:
        s = tl.full((block,), 1.0, tl.float64)

    lo_mass = tl.sum(lo, axis=0)
    hi_mass = tl.sum(hi, axis=0)
    x_bad = tl.where(valid, ~((tl.abs(x) < inf) & (x > 0.0)), x != 0.0)
    field_bad = valid & ~((tl.abs(g) < inf) & (tl.abs(g_left) < inf) & (g_left >= g) & (s > 0) & (s < inf))
    bound_bad = ~((tl.abs(lo) < inf) & (tl.abs(raw_hi) < inf) & (lo <= hi + sum_roundoff))
    bound_bad |= tl.where(valid, lo <= 0.0, (lo != 0.0) | (raw_hi != 0.0))
    status = 0
    if _any(bound_bad) | (lo_mass > 1.0 + sum_roundoff) | (hi_mass < 1.0 - sum_roundoff):
        status = 3
    elif _any(x_bad | (x < lo - input_tol) | (x > raw_hi + input_tol)) | (tl.abs(tl.sum(x, 0) - 1.0) > input_tol):
        status = 1
    elif _any(field_bad):
        status = 2

    candidate = tl.where((hi_mass <= 1.0) & (lo_mass < 1.0), hi, lo)
    if (status == 0) & (lo_mass < 1.0) & (hi_mass > 1.0):
        active = valid & (hi > lo)
        x_safe = tl.where(active, x, 1.0)
        s_safe = tl.where(active, s, 1.0)
        log_x = libdevice.log(x_safe)
        log_lo = libdevice.log(tl.where(active, lo, 1.0))
        log_hi = libdevice.log(tl.where(active, hi, 1.0))
        reference = 0.5 * tl.min(tl.where(active, g, inf), 0) + 0.5 * tl.max(tl.where(active, g_left, -inf), 0)
        scaled = tl.where(active, (g - reference) * eta, 0.0)
        scaled_left = tl.where(active, (g_left - reference) * eta, 0.0)
        lo_gap = (log_lo - log_x) / s_safe
        hi_gap = (log_hi - log_x) / s_safe
        left = tl.min(tl.where(active, scaled - hi_gap, inf), 0)
        right = tl.max(tl.where(active, scaled_left - lo_gap, -inf), 0)
        bad_gap = active & ~((tl.abs(lo_gap) < inf) & (tl.abs(hi_gap) < inf) & (lo_gap < hi_gap))
        if _any(bad_gap) | ~((tl.abs(left) < inf) & (tl.abs(right) < inf) & (left <= right)):
            status = 4
        else:
            step = 0
            converged = False
            # Stay on the device until a feasible root is found or the bracket fails.
            while (step < 128) & ~converged:
                mid = 0.5 * left + 0.5 * right
                gap = tl.maximum(scaled - mid, 0.0) + tl.minimum(scaled_left - mid, 0.0)
                log_y = log_x + s_safe * tl.minimum(tl.maximum(gap, lo_gap), hi_gap)
                y = libdevice.exp(tl.minimum(tl.maximum(log_y, log_lo), log_hi))
                y = tl.minimum(tl.maximum(y, lo), hi)
                y = tl.where(gap >= hi_gap, hi, y)
                y = tl.where(gap <= lo_gap, lo, y)
                pinned = (g_left > g) & (gap == 0.0)
                y = tl.where(pinned, tl.minimum(tl.maximum(x, lo), hi), y)
                candidate = tl.where(active, y, lo)
                residual = tl.sum(candidate, 0) - 1.0
                converged = tl.abs(residual) <= stop_tol
                left = tl.where(residual > 0.0, mid, left)
                right = tl.where(residual < 0.0, mid, right)
                step += 1
            if not converged:
                status = 4
    tl.store(OUT + loc, candidate, real)
    tl.store(STATUS + row, status)
