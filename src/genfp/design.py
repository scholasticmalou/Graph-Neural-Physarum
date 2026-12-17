"""Single operating state per graph. Each batch member has its own material budget."""
from collections import Counter
from typing import Protocol

import torch

from ..material_coordinates import MaterialCoordinates
from .evaluation import Delivery, Observation, Task
from .model import GenFP


class Physics(Protocol):
    chart: MaterialCoordinates
    initial: torch.Tensor

    def observe(self, x: torch.Tensor, *, reference: bool) -> Observation: ...


@torch.no_grad()
def design(model: GenFP, physics: Physics, task: Task, *, steps: int = 15) -> Delivery:
    """Run a fresh design path. Selection never feeds back into the neural state."""
    if not isinstance(steps, int) or steps < 0:
        raise ValueError("steps must be a nonnegative integer")
    x, chart = physics.initial, physics.chart
    if x.dtype != torch.float64 or x.device != next(model.parameters()).device:
        raise ValueError("Use float64 shares on the model device")
    bill = Counter(loaded=0, reference_solves=0, reference_columns=0, forward=0, transpose=0)
    history = None
    rows = []
    for t in range(steps + 1):
        chart.require_feasible(x)
        obs = physics.observe(x, reference=t < steps)
        if t == 0:
            start = obs
        eq = task.policy_input(obs)
        if not torch.equal(eq.top.edge_mask, chart.edge_mask):
            raise ValueError("Physical topology and material support disagree")
        cost, margin, success = task.score(obs, start)
        rows.append((x, cost, margin, success, obs.power, obs.potential))
        if t < steps:
            x, history, _ = model(eq, chart, x, history)
        bill.update(loaded=len(x), reference_solves=obs.reference_solves,
                    reference_columns=eq.response.calls["reference"],
                    forward=eq.response.calls["forward"], transpose=eq.response.calls["transpose"])
    tensors = [torch.stack(series) if series[0] is not None else None for series in zip(*rows)]
    return Delivery(*tensors, calls=dict(bill))
