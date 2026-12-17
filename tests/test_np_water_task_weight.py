from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from diagnose_np_water_task_weight import (  # noqa: E402
    ADVERSE, REVERSE, classify, make_pair, movement, summarize, summary,
)


def state(nominal, fault, deficit=0.):
    return {"nom_obj": nominal, "total": nominal + .5 * fault, "nom_max_deficit": deficit}


def row(before, after, graph="g", seed=0):
    pair = make_pair(before, after, .02)
    return {"seed": seed, "step": 7, "inputs_sha256": graph, "small": pair, "full": pair}


def test_joint_can_improve_when_nominal_worsens():
    pair = make_pair(state(1., 8.), state(2., 2.), .02)
    assert pair["relative_deltas"] == pytest.approx([1., -.4])
    assert classify(pair["relative_deltas"], 1e-6) == ADVERSE
    reverse = make_pair(state(2., 2.), state(1., 8.), .02)
    assert classify(reverse["relative_deltas"], 1e-6) == REVERSE


def test_tolerance_uses_each_source_objective_and_retains_ties():
    assert classify(make_pair(state(1., 100.), state(1.0001, 100.), .02)["relative_deltas"],
                    1e-5) == "nominal_up_joint_flat"


def test_service_changes_are_separate_from_direction_counts():
    good, bad = state(1., 8.), state(2., 2., deficit=.01)
    s = summarize([row(good, bad), row(bad, good), row(good, state(2., 2.))], 1e-6, "small")
    assert s["service"] == {"lost": 1, "recovered": 1, "both": 1}
    assert s["signs"] == {ADVERSE: 1}


def test_graph_is_cluster_unit_and_gate_requires_cross_seed_consistency():
    a, b = state(1., 8.), state(2., 2.)
    rows = [row(a, b, seed=i) for i in range(4)] + [row(b, a, seed=4)]
    report = summary(rows)
    assert report["priority_gate"] == {"adverse_rate": .8, "seeds_adverse_exceeds_reverse": 4, "pass": True}
    assert report["1e-06"]["small"]["overall"]["graph_bootstrap_95"]["adverse_rate"] == [.8, .8]
    assert not summary(rows[1:])["priority_gate"]["pass"]
    assert not summary([row(a, state(2., 2., deficit=.02))])["priority_gate"]["pass"]


def test_small_step_preserves_actual_moved_material_proportions():
    x = torch.tensor([[.2, .3, .5]], dtype=torch.float64)
    y = torch.tensor([[.3, .4, .3]], dtype=torch.float64)
    assert movement(x, y).item() == pytest.approx(.2)
    assert movement(x, x + (y - x) / 64).item() == pytest.approx(.2 / 64)
