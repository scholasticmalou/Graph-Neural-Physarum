"""Check complete FSNet water rows and separate service from paired design quality."""

import argparse
import math
from pathlib import Path
from statistics import fmean

from run_neural_physarum_v2 import _write_json
from summarize_np_water_causal import SERVICE_TOL_M, paired, read
from train_np_water_anchors import SCORE_KEYS


EXPECTED = {"id": 24, "ood42": 16, "hanoi": 1, "pescara": 1, "zhijiang": 1, "modena": 1, "balerma": 1}


def _score(row):
    score = row["anchors"]["15"]
    status = row["status"]
    if status == "hydraulic_failure" and score is None and row["error"]:
        return None
    if (status != "scored" or not score or any(not math.isfinite(score[k]) for k in SCORE_KEYS)
            or score["total"] <= 0 or score["nom_max_deficit"] < 0):
        raise ValueError("Unrecognized or invalid water result")
    if "material" in row:
        x = row["material"]
        if any(not math.isfinite(v) or v < 0 for v in x) or abs(math.fsum(x) - 1.) > 1e-10:
            raise ValueError("A reported candidate violates the material ledger")
    return score


def _qualified(score):
    return score is not None and score["nom_max_deficit"] <= SERVICE_TOL_M


def _stats(groups, *, fault):
    items = [_score(r) for g in groups for r in g]
    finite = [r for r in items if r is not None]
    service = [r for r in finite if _qualified(r)]

    def mean(rows, key):
        return fmean(r[key] for r in rows) if rows else None

    return {"attempted": len(items), "scored": len(finite), "service": len(service),
            "mean_deficit_m": mean(finite, "nom_max_deficit"), "mean_total_all": mean(finite, "total"),
            "mean_total_qualified": mean(service, "total"),
            "mean_dissipation_qualified": mean(service, "nom_diss_kw"),
            "mean_n1_qualified": mean(service, "mean_n1_obj") if fault else None}


def _contrast(left, right, *, fault):
    cells = {"both": 0, "fsnet_only": 0, "rhs_only": 0, "neither": 0}
    delta, n1, per_seed = [], [], []
    for a, b in zip(left, right, strict=True):
        aa, bb = paired(a, b)
        current = []
        for x, y in ((_score(aa[k]), _score(bb[k])) for k in sorted(aa)):
            lx, ry = _qualified(x), _qualified(y)
            cells[("both" if ry else "fsnet_only") if lx else ("rhs_only" if ry else "neither")] += 1
            if lx and ry:
                current.append(100. * (x["total"] / y["total"] - 1.))
                if fault:
                    if y["mean_n1_obj"] <= 0:
                        raise ValueError("Cannot divide by a nonpositive N-1 objective")
                    n1.append(100. * (x["mean_n1_obj"] / y["mean_n1_obj"] - 1.))
        delta.extend(current)
        per_seed.append(fmean(current) if current else None)
    return {"service_cells": cells, "total_delta_pct": fmean(delta) if delta else None,
            "n1_delta_pct": fmean(n1) if n1 else None, "per_seed_total_delta_pct": per_seed}


def summarize(payload):
    if payload["service_tolerance_m"] != SERVICE_TOL_M or set(payload["cases"]) != set(EXPECTED):
        raise ValueError("Incomplete task suite or wrong service threshold")
    output = {}
    for name, count in EXPECTED.items():
        case = payload["cases"][name]
        if set(case["rows"]) != {"fsnet", "np", "unit", "fixed"}:
            raise ValueError("Missing requested method rows")
        groups = {m: [rr] if m in ("unit", "fixed") else rr for m, rr in case["rows"].items()}
        fault = case["adapter"]["lambda_fail"] > 0.
        if fault != (name not in ("modena", "balerma")):
            raise ValueError("Real-network failure objective differs from protocol")
        for method, rr in groups.items():
            if len(rr) != (2 if method in ("fsnet", "np") else 1):
                raise ValueError("Missing model/seed results")
            for r in rr:
                if len(r) != count:
                    raise ValueError(f"Wrong graph count for {name}/{method}")
                paired(groups["fsnet"][0], r)
        output[name] = {
            "lambda_fail": case["adapter"]["lambda_fail"], "n_graphs": count,
            "methods": {method: _stats(rr, fault=fault) for method, rr in groups.items()},
            "fsnet_vs": {r: _contrast(groups["fsnet"], groups[r] if r == "np" else groups[r] * 2, fault=fault)
                         for r in ("np", "unit", "fixed")},
        }
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("comparison", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    _write_json(a.out, summarize(read(a.comparison)))
