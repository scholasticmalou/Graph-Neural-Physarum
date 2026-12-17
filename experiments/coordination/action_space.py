"""C2: affine QoS action sets and true sum-rate line search (offline only)."""

from dataclasses import dataclass, field
import heapq

import numpy as np
from scipy.optimize import linprog, minimize, nnls
from scipy.sparse import csc_matrix
from scipy.special import softmax

from .decision_audit import TARGET, interference, qos, rate_response

BUDGET = 10.
LEVELS = ("ray", "scale", "extend", "flip", "open")
LINE_TOL = 1e-6
EPS = 1e-10


def snap(x):
    return np.where(abs(x) < EPS, 0., np.where(abs(1-x) < EPS, 1., x))


def proposals(x, grad, k, m):
    def norm(a):
        return a / np.maximum(1e-12, abs(a) + np.median(abs(a)))

    def action(score):
        d = np.maximum(score, 0.)*(1-x) + np.minimum(score, 0.)*x
        return np.where(abs(d) <= EPS, 0., d)

    raw = norm(grad)
    d = action(raw)
    price = k.T @ softmax(-(m + k @ d)/.01)
    return {"R": d, "Q": action(norm(raw + norm(price)))}


def ray_interval(m, z, cap):
    # Round away machine errors of an active affine constraint, not rate violations.
    m = np.where(abs(m) <= 1e-12, 0., m)
    z = np.where(abs(z) <= 1e-14, 0., z)
    if ((m < 0) & (z == 0)).any():
        return None
    up, down = z > 0, z < 0
    lo = max(0., (-m[up]/z[up]).max(initial=0.))
    hi = min(cap, (-m[down]/z[down]).min(initial=cap))
    return None if lo > hi else (lo, hi)


def limits(x, d, name):
    """Bounds on displacement relative to the ORIGINAL common anchor."""
    if name == "scale":
        return np.minimum(d, 0.), np.maximum(d, 0.)
    if name == "extend":
        return np.where(d < 0, -x, 0.), np.where(d > 0, 1-x, 0.)
    if name == "flip":
        return np.where(d != 0, -x, 0.), np.where(d != 0, 1-x, 0.)
    if name == "open":
        return -x, 1-x
    raise ValueError(name)


def line_max(h, x, d, tol=LINE_TOL):
    """Certified to tol in sum-rate units up to FP error, over x+[0,1]d."""
    other = interference(h)
    # Work with positive endpoint values, even if one end turns off a strong link.
    a, b = 1+h@x, 1+h@(x+d)
    c, f = 1+other@x, 1+other@(x+d)
    log2 = np.log(2.)
    left, right = a/c, b/f
    r0, r1 = np.log2(left).sum(), np.log2(right).sum()
    best, where = (r0, 0.) if r0 >= r1 else (r1, 1.)
    todo = []
    calls = 2

    def push(lo, hi):
        nonlocal best, where, calls
        center = .5*(lo+hi)
        am = (1-center)*a + center*b
        cm = (1-center)*c + center*f
        val = np.log2(am/cm).sum()
        calls += 1
        if val > best:
            best, where = val, center
        # Numerator tangent minus denominator chord is affine on [lo,hi].
        slope = ((b-a)/am).sum()/log2
        base = np.log2(am).sum()
        upper = max(base+(t-center)*slope-np.log2((1-t)*c+t*f).sum()
                    for t in (lo, hi))
        if upper > best+tol:
            heapq.heappush(todo, (-upper, lo, hi))

    push(0., 1.)
    while todo and -todo[0][0] > best+tol:
        _, lo, hi = heapq.heappop(todo)
        mid = .5*(lo+hi)
        if not lo < mid < hi or calls > 50000:
            raise ArithmeticError("line bound did not close")
        push(lo, mid)
        push(mid, hi)
    return where, best, calls


@dataclass
class Scene:
    h: np.ndarray
    count: int
    bill: dict = field(default_factory=lambda: dict(lp=0, lines=0, evaluations=0,
                                                     responses=0, projections=0))

    def __post_init__(self):
        self.n = len(self.h)
        self.u, f, g = qos(self.h, self.count)
        self.k = np.column_stack([np.eye(self.count)-f, -g])
        # Scaling is row-wise, positive and cancels out of the constraints.
        self.scale = np.maximum(1., self.h.diagonal()[:self.count]**.5)
        self.rows = -self.scale[:, None]*self.k
        eye = np.eye(self.n)
        self.lp_box = csc_matrix(np.block([
            [self.rows, np.zeros_like(self.rows)], [eye, -eye], [-eye, -eye],
            [np.zeros((1, self.n)), np.ones((1, self.n))]]))

    def margin(self, p):
        return self.k @ p - self.u

    def state(self, p, check=True):
        self.bill["responses"] += 1
        if np.any((p < -EPS) | (p > 1+EPS)):
            raise ArithmeticError("out of power box")
        rates, jac = rate_response(self.h, p)
        low = rates[:self.count].min()
        if check and low < TARGET-1e-8:
            raise ArithmeticError(f"actual rate {low}, slack {self.margin(p).min()}")
        return rates.sum(), jac.sum(0), low

    def projection(self):
        """Euclidean closest point to full power. Verify primal and dual conditions."""
        self.bill["projections"] += 1
        full = np.ones(self.n)
        a = np.vstack((self.k, np.eye(self.n), -np.eye(self.n)))
        b = np.r_[self.u, np.zeros(self.n), -full]
        sizes = np.linalg.norm(a, axis=1)
        a, b = a / sizes[:, None], b / sizes
        res = minimize(lambda p: .5*np.sum((p-full)**2), full, jac=lambda p: p-full,
                       method="SLSQP", bounds=[(0., 1.)]*self.n,
                       constraints={"type": "ineq", "fun": lambda p: self.margin(p)/sizes[:self.count],
                                    "jac": lambda p: a[:self.count]},
                       options={"ftol": 1e-12, "maxiter": 500})
        active = (a@res.x-b) < 1e-9
        # Polish the active face, then verify a nonnegative normal-cone certificate.
        normals = a[active]
        p = snap(full + np.linalg.lstsq(normals, b[active]-normals@full, rcond=None)[0])
        _, err = nnls(normals.T, p-full) if active.any() else (None, np.linalg.norm(p-full))
        if err > 1e-7 or (a@p-b).min() < -1e-10 or abs(p-res.x).max() > 1e-7:
            raise ArithmeticError(f"projection KKT residual {err}, {res.message}")
        self.state(p)
        return p, float(err)

    def vertex(self, x, g, bounds, budget=None):
        """Maximize g @ delta on a box intersected with QoS and optional L1 cap."""
        self.bill["lp"] += 1
        lo, hi = bounds
        rhs = self.scale*self.margin(x)
        coeff = -g
        matrix = self.rows
        if budget is not None:
            coeff = np.r_[coeff, np.zeros(self.n)]
            lo = np.r_[lo, np.zeros(self.n)]
            hi = np.r_[hi, np.ones(self.n)]
            matrix = self.lp_box
            rhs = np.r_[rhs, np.zeros(2*self.n), budget]
        for method, presolve in (("highs", True), ("highs-ds", False), ("highs-ipm", False)):
            lp = linprog(coeff, A_ub=matrix, b_ub=rhs, bounds=np.column_stack([lo, hi]),
                         method=method, options={"presolve": presolve,
                                                  "primal_feasibility_tolerance": 1e-10,
                                                  "dual_feasibility_tolerance": 1e-10})
            if lp.success or (lp.status == 2 and budget is None):
                break
            self.bill["retries"] = self.bill.get("retries", 0)+1
        if lp.status == 2:
            return None
        if not lp.success:
            raise ArithmeticError(lp.message)
        point = snap(x + lp.x[:self.n])
        delta = point-x
        if (delta-lo[:self.n]).min() < -1.1e-10 or (delta-hi[:self.n]).max() > 1.1e-10:
            raise ArithmeticError("escaped displacement box")
        if budget is not None and abs(delta).sum() > budget+1e-8:
            raise ArithmeticError("movement budget exceeded")
        self.state(point)
        return point

    def step(self, current, end):
        t, value, calls = line_max(self.h, current, end-current)
        self.bill["lines"] += 1
        self.bill["evaluations"] += calls
        p = current+t*(end-current)
        actual, grad, _ = self.state(p)
        if abs(actual-value) > 1e-7:
            raise ArithmeticError("line value disagrees with rate calculation")
        return p, actual, grad

    def continuation(self, start, rounds=3):
        point = start.copy()
        for _ in range(rounds):
            _, grad, _ = self.state(point)
            end = self.vertex(point, grad, (-point, 1-point))
            point, _, _ = self.step(point, end)
        point = snap(point)
        self.state(point)
        return point

    def recover(self, x, d, name):
        # At full power every nonzero displacement is a decrease.
        if not (x == 1).all():
            raise ValueError("recovery LP requires full-power anchor")
        if name == "ray":
            interval = ray_interval(self.margin(x), self.k @ d, 1.)
            point = None if interval is None else x+interval[0]*d
        else:
            point = self.vertex(x, x, limits(x, d, name))
        if point is None:
            return {"reachable": 0}, None
        rate, _, low = self.state(point)
        cost = abs(point-x).sum()
        return dict(reachable=1, move=cost, steps=int(np.ceil(max(0., cost-1e-9)/BUDGET)),
                    rate=rate, minimum=low), point

    def improve(self, x, d, name, rounds=4):
        base, grad, _ = self.state(x)
        aux = {}
        if name == "ray":
            cap = min(1., BUDGET/max(EPS, abs(d).sum()))
            _, upper = ray_interval(self.margin(x), self.k@d, cap)
            end = x + upper*d
            aux = dict(alpha=upper, max_step_gain=self.state(end)[0]-base)
            linear = max(0., grad @ (end-x))
            point, value, _ = self.step(x, end)
            first = point
        else:
            bounds = limits(x, d, name)
            point = x
            for i in range(rounds):
                end = self.vertex(x, grad, bounds, BUDGET)
                if end is None:
                    raise ArithmeticError("feasible origin excluded")
                if i == 0:
                    linear = grad @ (end-x)
                point, value, grad = self.step(point, end)
                if i == 0:
                    first = point
        _, _, low = self.state(point)
        return dict(move=abs(point-x).sum(), rate=value, minimum=low, gain=value-base,
                    first_gain=self.state(first)[0]-base, linear=linear, **aux), point, first

    def necessity(self, x, d):
        _, grad, _ = self.state(x)
        gaps = {}
        for tag, suppress in (("no_new_up", 1), ("no_new_down", -1)):
            lo, hi = -x, 1-x
            (hi if suppress == 1 else lo)[d == 0] = 0.
            point = self.vertex(x, grad, (lo, hi), BUDGET)
            gaps[tag] = grad @ (point-x)
        return gaps
