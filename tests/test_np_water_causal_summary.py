"""Check paired delivery, temporal windows and artifact rejection."""

import hashlib
import json

import numpy as np
import pytest

from experiments.summarize_np_water_causal import (
    contrast, late_counts, paired, read_arm, timing, two_way_ci, validate_evaluations,
)


def test_service_pairs_and_missing_costs():
    def row(key, cost, deficit):
        score = {"total": cost, "nom_max_deficit": deficit}
        return {"inputs_sha256": key, "anchors": {"15": score},
                "best_service": score if deficit == 0 else None}

    lhs = [row("a", 10, 0), row("b", 20, 1), row("c", 6, 0), row("d", 30, 1)]
    rhs = [row("a", 5, 0), row("b", 10, 0), row("c", 9, 1), row("d", 20, 1)]
    result = contrast([lhs], [list(reversed(rhs))], "15", 1e-4)
    assert result["both_lhs_only_rhs_only_neither"] == [1, 1, 1, 1]
    assert result["service_change_pp"]["mean"] == 0
    assert result["joint_service_cost_change_pct"]["mean"] == 100
    assert two_way_ci([[np.nan, np.nan]]) == {"mean": None, "ci95": None}
    with pytest.raises(ValueError, match="graph fingerprints"):
        paired(lhs, rhs[:-1])
    with pytest.raises(ValueError, match="graph fingerprints"):
        paired(lhs, rhs + rhs[:1])
    with pytest.raises(ValueError, match="Infinite"):
        two_way_ci([[np.inf]])


def test_late_windows_use_pre_action_service():
    path = [{"total": 1., "mean_n1_obj": 1., "nom_max_deficit": 0.} for _ in range(16)]
    path[6]["total"] = 2.
    path[11].update(total=2., mean_n1_obj=2.)
    runs = [{"evaluations": {"id": [{"path": path}]}}]
    early = late_counts(runs, "id", 1e-4, 5)
    late = late_counts(runs, "id", 1e-4, 10)
    assert (early["eligible"], early["total_rises"], early["n1_rises"]) == (5, 1, 0)
    assert (late["eligible"], late["total_rises"], late["both_rise"]) == (5, 1, 1)
    path[10]["nom_max_deficit"] = 0.1
    excluded = late_counts(runs, "id", 1e-4, 10)
    assert (excluded["eligible"], excluded["total_rises"]) == (4, 0)


def test_evaluation_path_rejects_bad_values_and_inconsistent_anchors():
    path = [{"total": float(step + 1), "nom_max_deficit": 0., "nom_diss_kw": 1.,
             "nom_min_pressure": 30., "mean_n1_obj": 2.} for step in range(16)]
    row = {"inputs_sha256": "graph", "path": path,
           "anchors": {str(step): path[step] for step in (5, 10, 15)},
           "best_service_step": 0, "best_service": path[0]}
    validate_evaluations([row], 1, full_path=True)
    path[12]["mean_n1_obj"] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        validate_evaluations([row], 1, full_path=True)
    path[12]["mean_n1_obj"] = 2.
    row["anchors"]["10"] = {**path[10], "total": 1.}
    with pytest.raises(ValueError, match="Anchor"):
        validate_evaluations([row], 1, full_path=True)
    with pytest.raises(ValueError, match="graph fingerprints"):
        validate_evaluations([row, row], 2, full_path=True)


def test_timing_checks_rollout_and_audit_gga_schedules():
    def gga(nominal, n1, scenarios):
        return {"total_calls": nominal + n1, "nominal_calls": nominal, "n1_calls": n1,
                "other_calls": 0, "total_batch_scenarios": scenarios * (nominal + n1),
                "nominal_batch_scenarios": scenarios * nominal,
                "n1_batch_scenarios": scenarios * n1}

    batch = {"graphs": 8, "adapt_seconds": 1., "audit_seconds": 2.,
             "adapt_gga": gga(15, 15, 24), "audit_gga": gga(16, 16, 24)}
    runs = [{"telemetry": {"id": [batch]}}]
    assert timing(runs, "id", 8, "exact")["adapt_n1_batch_scenarios_per_graph"] == 45
    batch["audit_gga"] = gga(16, 16, 25)
    with pytest.raises(ValueError, match="GGA schedule"):
        timing(runs, "id", 8, "exact")
    batch["adapt_gga"] = gga(15, 0, 24)
    batch["audit_gga"] = gga(16, 16, 24)
    assert timing(runs, "id", 8, "tangent")["adapt_n1_batch_scenarios_per_graph"] == 0


def test_weight_and_selection_rejection(tmp_path):
    folder = tmp_path / "tangent0"
    folder.mkdir()
    weights = folder / "best_e35.pt"
    weights.write_bytes(b"summary hash fixture")
    history = [{"epoch": epoch, "service_t15": 10, "mean_log_ratio_t15": float(35 - epoch)}
               for epoch in range(36)]
    protocol = {"seed": 0, "pressure": "tangent", "adapter": {"d_fail_ratio": 0.05},
                "hydraulic_fault_ratio": None, "updates": 280, "run": history,
                "best_epoch": 35, "selection_refs_sha256": "fixture",
                "checkpoint_sha256": hashlib.sha256(weights.read_bytes()).hexdigest()}
    path = folder / "protocol_e35.json"
    path.write_text(json.dumps(protocol), encoding="utf-8")
    assert read_arm(tmp_path, "tangent", 0, 35)["best_epoch"] == 35
    protocol["best_epoch"] = 0
    path.write_text(json.dumps(protocol), encoding="utf-8")
    with pytest.raises(ValueError, match="Selection key"):
        read_arm(tmp_path, "tangent", 0, 35)
    weights.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Incomplete or mismatched"):
        read_arm(tmp_path, "tangent", 0, 35)
