"""Single-graph, steady conductive design with ambient radiative exchange (SI)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from src.material_coordinates import MaterialCoordinates

STEFAN_BOLTZMANN = 5.670374419e-8
BALANCE_TOL = 1e-9
SERVICE_TOL = 1e-6


@dataclass(frozen=True)
class ThermalNetwork:
    edges: tuple[tuple[int, int], ...]
    lengths: tuple[float, ...]
    heat: tuple[float, ...]   # W, applied at free nodes
    fixed: tuple[float, ...]  # K, zero denotes a free node
    area: tuple[float, ...]   # emissivity times radiating area, not design material
    ambient: float
    limit: tuple[float, ...]  # K, +inf denotes no service requirement
    budget: float = 1.
    minimum: float = .01
    maximum: float = 1.


@dataclass(frozen=True)
class ThermalState:
    temperature: torch.Tensor
    conduction: torch.Tensor
    radiation: torch.Tensor
    residual: torch.Tensor
    mean_rise: torch.Tensor | None
    margin: torch.Tensor
    ok: bool
    iterations: int
    trials: int


class ThermalSystem:
    """T0: G = native/length, material = length*native. Broken edges retain material."""

    def __init__(self, net: ThermalNetwork, device="cpu", disabled=()):
        n, e = len(net.heat), len(net.edges)
        if not n or not e or len(net.lengths) != e or any(
            len(a) != n for a in (net.area, net.fixed, net.limit)
        ):
            raise ValueError("inconsistent graph fields")
        if not math.isfinite(net.ambient) or net.ambient <= 0:
            raise ValueError("ambient temperature must be positive in K")
        if any(not math.isfinite(z) or z < 0 for z in (*net.area, *net.fixed, *net.heat)):
            raise ValueError("invalid temperature, heat or radiating area")
        if any(not (v > 0) for v in net.limit) or not any(math.isfinite(v) for v in net.limit):
            raise ValueError("expected a positive protected temperature limit")
        if all(net.fixed) or any(t and q for t, q in zip(net.fixed, net.heat)):
            raise ValueError("heat sources must be on free nodes")
        off = set(disabled)
        if not off.issubset(range(e)):
            raise ValueError("invalid failed edge index")
        adjacency = [set() for _ in range(n)]
        a = torch.zeros((e, n), dtype=torch.float64)
        for k, (u, v) in enumerate(net.edges):
            if not (0 <= u < n and 0 <= v < n and u != v):
                raise ValueError("invalid endpoints")
            if k not in off:
                a[k, u], a[k, v] = 1., -1.
                adjacency[u].add(v)
                adjacency[v].add(u)
        visited = {i for i in range(n) if net.fixed[i] or net.area[i]}
        todo = list(visited)
        while todo:
            more = adjacency[todo.pop()] - visited
            visited.update(more)
            todo.extend(more)
        if len(visited) != n:
            raise ValueError("unanchored thermal component")

        def tensor(values):
            return torch.as_tensor(values, dtype=torch.float64, device=device)
        self.A = a.to(device)
        self.fixed, self.heat, self.limit = map(tensor, (net.fixed, net.heat, net.limit))
        self.free = self.fixed == 0
        self.af = self.A[:, self.free]
        self.ambient = net.ambient
        self.rad = STEFAN_BOLTZMANN * tensor(net.area)
        lengths = tensor(net.lengths)[None]
        self.chart = MaterialCoordinates(lengths, tensor([net.budget]), torch.ones_like(lengths, dtype=torch.bool),
                                         1., net.minimum, net.maximum)

    def radiation(self, t):
        # Factor the fourth-power difference near the zero-flux operating point.
        return self.rad * (t - self.ambient) * (t + self.ambient) * (t.square() + self.ambient**2)

    def balance(self, t, g):
        return self.af.T @ (g * (self.A @ t)) + (self.radiation(t) - self.heat)[self.free]

    def jacobian(self, t, g):
        return self.af.T @ (g[:, None] * self.af) + torch.diag((4 * self.rad * t**3)[self.free])

    @torch.no_grad()
    def _equilibrate(self, g):
        t = torch.where(self.free, self.ambient, self.fixed)
        trials = 0
        for it in range(81):
            f = self.balance(t, g)
            if not torch.isfinite(f).all():
                raise ArithmeticError("invalid energy residual")
            if f.abs().max() <= BALANCE_TOL:
                return t, it, trials
            if it == 80:
                break
            step = torch.linalg.solve(self.jacobian(t, g), -f)
            for k in range(41):
                scale = 2.**(-k)
                u = t.clone()
                u[self.free] += scale * step
                trials += 1
                if (u > 0).all() and self.balance(u, g).norm() <= (1 - 1e-4 * scale) * f.norm():
                    t = u
                    break
            else:
                raise ArithmeticError("no positive temperature step reduces imbalance")
        raise ArithmeticError("thermal equilibrium did not converge")

    def solve(self, shares: torch.Tensor) -> ThermalState:
        if shares.ndim != 1 or shares.dtype != torch.float64:
            raise ValueError("expected one float64 share vector")
        self.chart.require_feasible(shares[None])
        g = (self.chart.to_native(shares[None]) / self.chart.lengths)[0]
        t, iterations, trials = self._equilibrate(g)
        if g.requires_grad and torch.is_grad_enabled():
            # Implicit first derivatives, including when Newton converges at iteration zero.
            r = self.balance(t, g)
            dt = torch.linalg.solve(self.jacobian(t, g.detach()), r.detach() - r)
            t = t.masked_scatter(self.free, t[self.free] + dt)
        q = g * (self.A @ t)
        rad = self.radiation(t)
        residual = (self.A.T @ q + rad - self.heat)[self.free]
        if not torch.isfinite(t).all() or not torch.isfinite(residual).all() or residual.abs().max() > BALANCE_TOL:
            raise ArithmeticError("uncertified final thermal state")
        total = self.heat.sum()
        mean = ((t-self.ambient) @ self.heat) / total if total > 0 else None
        margin = self.limit - t
        return ThermalState(t, q, rad, residual, mean, margin, bool(margin.min() >= -SERVICE_TOL),
                            iterations, trials)
