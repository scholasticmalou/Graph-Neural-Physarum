"""Projected gradient with momentum (Lapucci et al., JOTA 2026, Algorithm 2)."""

from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal, localcontext
import math
from time import perf_counter

import torch
from torch import Tensor


class _BudgetReached(Exception):
    pass


@dataclass(frozen=True)
class PGMMPoint:
    x: Tensor
    value: float
    stationarity: float
    time_ms: float
    evaluations: int
    gradients: int


@dataclass(frozen=True)
class PGMMResult:
    points: list[PGMMPoint]
    stop: str
    evaluations: int
    gradients: int
    time_ms: float


def _triangle_quadratic(t: float, u: float, w: float, p: float, q: float) -> tuple[float, float]:
    """Minimize a 2D quadratic on a,b >= 0, a+b <= 1, including indefinite models."""
    determinant = t * w - u * u
    if t > 0 and determinant > 0:
        a, b = (u * q - w * p) / determinant, (u * p - t * q) / determinant
        if a >= 0 and b >= 0 and a + b <= 1:
            return a, b

    candidates = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]
    if t > 0 and 0 < (a := -p / t) < 1:
        candidates.append((a, 0.0))
    if w > 0 and 0 < (b := -q / w) < 1:
        candidates.append((0.0, b))
    curvature = t - 2 * u + w
    if curvature > 0 and 0 < (a := (w - u - p + q) / curvature) < 1:
        candidates.append((a, 1 - a))
    return min(candidates, key=lambda z: (
        z[0] * (0.5 * t * z[0] + p + u * z[1]) + z[1] * (0.5 * w * z[1] + q)
    ))


def solve_pgmm(
    initial: Tensor,
    value: Callable[[Tensor], float],
    gradient: Callable[[Tensor], Tensor],
    project: Callable[[Tensor], Tensor],
    *,
    steps: int,
    max_evaluations: int = 100000,
    tolerance: float = 1e-5,
    max_time_ms: float = math.inf,
    on_accept: Callable[[Tensor], None] | None = None,
) -> PGMMResult:
    """Return every completed iterate with actual oracle counts and elapsed time."""
    if initial.ndim != 1 or initial.dtype != torch.float64:
        raise ValueError("PGMM requires a float64 vector")
    if steps < 0 or max_evaluations < 1 or tolerance < 0 or not max_time_ms > 0:
        raise ValueError("Invalid PGMM stopping budget")
    started = perf_counter()
    evaluations = gradients = 0
    points = []

    def elapsed():
        return 1000 * (perf_counter() - started)

    def score(z):
        nonlocal evaluations
        if evaluations >= max_evaluations:
            raise _BudgetReached("evaluations")
        if points and elapsed() >= max_time_ms:
            raise _BudgetReached("time")
        evaluations += 1
        v = float(value(z))
        if not math.isfinite(v):
            raise FloatingPointError("Nonfinite PGMM objective")
        return v

    def grad(z):
        nonlocal gradients
        gradients += 1
        g = gradient(z)
        if g.shape != z.shape or not torch.isfinite(g).all():
            raise FloatingPointError("Invalid PGMM gradient")
        return g

    x = project(initial)
    f = score(x)
    g = grad(x)
    norm = float((project(x - g) - x).abs().max())
    if on_accept is not None:
        on_accept(x)
    points.append(PGMMPoint(x, f, norm, elapsed(), evaluations, gradients))
    spectral = min(1e30, max(1e-30, 1 / norm)) if norm else 0.0
    previous_step = None
    reason = "iterations"
    try:
        for _ in range(steps):
            if norm <= tolerance:
                reason = "stationary"
                break
            if elapsed() >= max_time_ms:
                reason = "time"
                break
            descent = project(x - spectral * g) - x
            direction = descent
            if previous_step is not None:
                momentum = project(x + previous_step) - x
                dp, mp = map(float, (g @ descent, g @ momentum))
                f_m = score(x + 0.5 * momentum)
                f_d = score(x + 0.5 * descent)
                f_dm = score(x + 0.5 * descent + 0.5 * momentum)
                a, b = _triangle_quadratic(
                    8 * (f_d - f - 0.5 * dp), 4 * (f_dm + f - f_m - f_d),
                    8 * (f_m - f - 0.5 * mp), dp, mp,
                )
                direction = a * descent + b * momentum
                if float(direction @ g) > -1e-15:
                    direction = descent

            slope = float(g @ direction)
            step_size = 1.0
            while True:
                trial = x + step_size * direction
                ft = score(trial)
                if ft <= f + 1e-4 * step_size * slope:
                    break
                new_size = (-0.5 * step_size**2 * slope / (ft - f - step_size * slope)
                            if step_size > 0.1 else 0.0)
                step_size = new_size if 0.1 <= new_size <= 0.9 * step_size else 0.5 * step_size

            gt = grad(trial)
            previous_step = trial - x
            ss, sy = map(float, (previous_step @ previous_step, previous_step @ (gt - g)))
            spectral = min(1e30, max(1e-30, ss / sy)) if sy > 0 else 1e30
            x, f, g = trial, ft, gt
            norm = float((project(x - g) - x).abs().max())
            if on_accept is not None:
                on_accept(x)
            points.append(PGMMPoint(x, f, norm, elapsed(), evaluations, gradients))
            if norm <= tolerance:
                reason = "stationary"
                break
            if ss < 1e-15:
                reason = "small_step"
                break
    except _BudgetReached as exc:
        reason = str(exc)
    return PGMMResult(points, reason, evaluations, gradients, elapsed())


class ShareProjection:
    """Euclidean projection of material shares with either caps or lifted failures."""

    def __init__(self, lower: Tensor, *, upper: Tensor | None = None, failure_cap: Tensor | None = None):
        if lower.ndim != 1 or lower.numel() == 0 or not (torch.isfinite(lower) & (lower >= 0)).all():
            raise ValueError("Invalid material lower bounds")
        if upper is not None and failure_cap is not None:
            raise ValueError("Only one cap family is supported")
        for bounds in (upper, failure_cap):
            if bounds is not None and (bounds.shape != lower.shape or not torch.isfinite(bounds).all()):
                raise ValueError("Invalid share cap")
        self.lower, self.upper, self.failure_cap = lower, upper, failure_cap
        self.remaining = 1 - float(lower.sum())
        self.upper_fixed = False
        if self.remaining < 0 or (upper is not None and (upper < lower).any()):
            raise ValueError("Infeasible material shares")
        if upper is not None:
            upper_sum = float(upper.sum())
            if upper_sum < 1:
                raise ValueError("Budget exceeds total capacity at upper bounds")
            self.upper_fixed = upper_sum == 1
        if failure_cap is not None and (failure_cap <= 0).any():
            raise ValueError("Lifted oracle requires a positive residual conductance")

    def feasible(self, z: Tensor, *, tolerance: float = 2e-10) -> bool:
        lifted = self.failure_cap is not None
        m, lo = self.lower.numel(), self.lower
        if z.shape != (m * (2 if lifted else 1),) or not torch.isfinite(z).all():
            return False
        x = z[:m]
        if abs(float(x.sum()) - 1) > tolerance or (x < lo - tolerance).any():
            return False
        if self.upper is not None and (x > self.upper + tolerance).any():
            return False
        if lifted:
            cap = self.failure_cap
            y = z[m:]
            if ((y < torch.minimum(lo, cap) - tolerance) | (y > cap + tolerance) | (y > x + tolerance)).any():
                return False
        return True

    def _precise(self, z: Tensor) -> Tensor:
        # A large spectral step can make adjacent knots indistinguishable in float64.
        lo = list(map(Decimal, self.lower.tolist()))
        hi = None if self.upper is None else list(map(Decimal, self.upper.tolist()))
        cap = None if self.failure_cap is None else list(map(Decimal, self.failure_cap.tolist()))
        v = list(map(Decimal, z.tolist()))
        a, b = v[:len(lo)], v[len(lo):]
        zero, one, two = Decimal(0), Decimal(1), Decimal(2)
        with localcontext() as ctx:
            ctx.prec = max(50, max(x.adjusted() for x in v) + 50)
            left = min(a) - two if hi is None else min(u - h for u, h in zip(a, hi))
            right = max(a) + max(b + [zero]) + two
            for _ in range(1300):
                dual = (left + right) / two
                x = [max(u - dual, l) for u, l in zip(a, lo)]
                y = []
                if hi is not None:
                    x = [min(t, h) for t, h in zip(x, hi)]
                if cap is not None:
                    for i, (u, w, l, c) in enumerate(zip(a, b, lo, cap)):
                        t = max(min(w, c), min(l, c))
                        if t > x[i]:
                            x[i] = t = min(max((u - dual + w) / two, l), c)
                        y.append(t)
                delta = sum(x) - one
                if abs(delta) <= Decimal("2e-15"):
                    result = z.new_tensor([float(t) for t in x + y])
                    if self.feasible(result):
                        return result
                    break
                if delta > 0:
                    left = dual
                else:
                    right = dual
        raise FloatingPointError("Share projection lost feasibility at working precision")

    def __call__(self, z: Tensor) -> Tensor:
        lo, hi, cap = self.lower, self.upper, self.failure_cap
        m = lo.numel()
        if z.shape != (m * (2 if cap is not None else 1),) or not torch.isfinite(z).all():
            raise ValueError("Invalid material candidate")
        a = z[:m]
        ones = torch.ones_like(a)

        if self.remaining == 0:
            if cap is None:
                return lo.clone()
            pinned = torch.minimum(lo, cap)
            return torch.cat((lo, pinned))
        if self.upper_fixed:
            return hi.clone()
        if z.abs().amax() > 2**20:
            return self._precise(z)

        if cap is not None:
            b = z[m:]
            coupled = (cap > lo) & (b > lo)
            capped = b > cap
            # x(lambda)-lo is a sum of positive-part terms with these breakpoints/slopes.
            knots = torch.cat((
                torch.where(coupled, a + b - 2 * lo, a - lo),
                torch.where(capped, a - cap, a - b),
                a + b - 2 * cap,
            ))
            weights = torch.cat((
                torch.where(coupled, 0.5, ones),
                torch.where(coupled, torch.where(capped, ones, 0.5), 0.0),
                torch.where(coupled & capped, -0.5, 0.0) * ones,
            ))
        elif hi is not None:
            knots, weights = torch.cat((a - lo, a - hi)), torch.cat((ones, -ones))
        else:
            knots, weights = a - lo, ones

        knots, order = knots.sort(descending=True)
        slopes = weights[order].cumsum(0)
        sums = torch.cat((lo.new_zeros(1), ((knots[:-1] - knots[1:]) * slopes[:-1]).cumsum(0)))
        index = (sums < self.remaining).sum().reshape(1) - 1
        safe_index = index.clamp_min(0)
        slope, start, excess = (q.gather(0, safe_index).squeeze() for q in (slopes, knots, sums))
        shifted = (a - start) + (self.remaining - excess) / slope
        x = torch.maximum(shifted, lo)
        if cap is None:
            result = x if hi is None else torch.minimum(x, hi)
        else:
            y = torch.maximum(torch.minimum(b, cap), torch.minimum(lo, cap))
            diagonal = torch.minimum(torch.maximum((shifted + b) * 0.5, lo), cap)
            active = y > x
            result = torch.cat((torch.where(active, diagonal, x), torch.where(active, diagonal, y)))
        if not self.feasible(result):
            return self._precise(z)
        return result
