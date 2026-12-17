"""Check that action scaling separates an overshoot from a locally wrong direction."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from diagnose_balerma_action_scale import FRACTIONS, classify, scaled_line


def _score(total, deficit=0.):
    return {"total": total, "nom_max_deficit": deficit}


@pytest.mark.parametrize(("objective", "slope", "expected"), [
    (lambda a: (a - .2) ** 2 + 1., -.4, "smaller_step_improves"),
    (lambda a: 1. + a, 1., "locally_uphill"),
    (lambda a: 1. + a * a, 0., "unresolved"),
])
def test_finite_step_outcome(objective, slope, expected):
    scores = [_score(objective(a)) for a in FRACTIONS]
    assert classify(scores, slope) == expected


def test_pressure_failure_cannot_count_as_improvement():
    scores = [_score(1.)] + [_score(.5, .01) for _ in FRACTIONS[1:]]
    assert classify(scores, -1.) == "unresolved"
    with pytest.raises(ValueError, match="failed"):
        classify([_score(1.) for _ in FRACTIONS], 0.)


def test_material_line_preserves_volume_and_exact_endpoints():
    x = torch.tensor([[.23, .36, .41]], dtype=torch.double)
    y = torch.tensor([[.32, .51, .17]], dtype=torch.double)
    z = scaled_line(x, y)
    torch.testing.assert_close(z[:1], x, rtol=0, atol=0)
    torch.testing.assert_close(z[-1:], y, rtol=0, atol=0)
    torch.testing.assert_close(z.sum(1), torch.ones_like(z[:, 0]), rtol=0, atol=1e-15)
    torch.testing.assert_close(.5 * (z - x).abs().sum(1), .24 * z.new_tensor(FRACTIONS), rtol=0, atol=1e-15)
