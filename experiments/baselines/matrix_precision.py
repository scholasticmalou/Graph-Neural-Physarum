"""Accelerate only FSNet's Decimal fallback. Preserve the original rounded material and VJP."""
from decimal import Decimal as D, localcontext
import math
from time import perf_counter

import numpy as np
from experiments.baselines import fsnet_water as fs

legacy = fs._decimal_row


def resolve(z,lo,hi):
    """Find the active set in float, certify it and the binary64 output in Decimal."""
    u,l,h = (np.asarray(a,dtype=np.float64) for a in (z,lo,hi))
    if not (np.all(l>0) and np.all(h>l) and l.sum()<1.-1.e-9 and h.sum()>1.+1.e-9):
        return None
    order = np.argsort(-u)
    pivot = int(np.searchsorted(np.cumsum((h-l)[order]),1.-l.sum()))
    if pivot==len(order):
        return None
    # At this pivot, the prefix's upper bounds cross the remaining material.
    # Only relative logits within the width of the log-box can be free.
    center = order[pivot]
    x = u-u[center]
    left,right = -np.log(h.max()),-np.log(l.min())
    for _ in range(48):
        mid = .5*(left+right)
        if np.clip(np.exp(np.clip(x-mid,-100.,1.)),l,h).sum()>1.:
            left = mid
        else:
            right = mid
    gap = x-(left+right)*.5
    low,high = gap<np.log(l),gap>np.log(h)
    free = np.flatnonzero(~(low|high))
    if not len(free):
        return None

    with localcontext() as ctx:
        ctx.prec = 66
        answer = np.where(high,h,l).tolist()
        remainder = D(1)-sum(D.from_float(answer[j]) for j in np.flatnonzero(low|high))
        if remainder<=0:
            return None
        origin = D.from_float(z[center])
        weights = [(D.from_float(z[j])-origin).exp() for j in free]
        factor = remainder/sum(weights)
        # Reject every near-breakpoint or inconsistent classification; the original
        # bisection remains the fallback. The dimensionless bounds here are O(1).
        if not D("1e-12")<factor<D("1e6") or l.min()<1.e-12:
            return None
        tau = -float(factor.ln())
        if ((x[low]-tau>np.log(l[low])-1.e-8).any() or
                (x[high]-tau<np.log(h[high])+1.e-8).any()):
            return None
        eps = D("2e-26")
        for i,w in zip(free,weights):
            exact = factor*w
            if not D.from_float(lo[i])+eps<exact<D.from_float(hi[i])-eps:
                return None
            # The legacy bisection stops with total error <1e-26. Each mass is
            # monotone in the same scalar, so the same bound applies componentwise.
            if float(exact-eps)!=float(exact+eps):
                return None
            answer[i] = float(exact)
        return answer


class FastDecimal:
    def __init__(self,checks=0):
        self.rows = self.fallback = self.matched = 0
        self.seconds = self.legacy_seconds = 0.
        self.checks = checks
        self.maximum = 0.

    def __call__(self,z,lo,hi):
        t = perf_counter()
        self.rows += 1
        self.maximum = max(self.maximum,max(map(abs,z)))
        answer = resolve(z,lo,hi)
        self.seconds += perf_counter()-t
        if answer is None or self.matched<self.checks:
            t = perf_counter()
            reference = legacy(z,lo,hi)
            self.legacy_seconds += perf_counter()-t
            if answer is None:
                self.fallback += 1
                return reference
            assert reference==answer
            self.matched += 1
        return answer
