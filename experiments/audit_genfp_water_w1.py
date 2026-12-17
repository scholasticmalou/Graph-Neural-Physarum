"""Audit frozen zero-arm paths and bootstrap W1 costs by topology, not seed rows."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def end_rows(run, split):
    return run["checkpoints"]["24"]["evals"][split]["rows"]


def passed(p):
    return p["nom_max_deficit"] <= 1e-4


def audit(root, archive):
    zero, probe, prior = ({s: read(folder / f"{role}{s}" / "run.json") for s in (0,1)}
                          for role, folder in (("zero", root), ("probe", root), ("D_match", archive)))
    out = {}
    for split in ("id", "ood"):
        out[split] = []
        for h in (0,1):
            max_relative_replay_drift = 0.
            service_changes = direction_changes = 0
            topology = {}
            for seed in (0,1):
                z, w, r = (end_rows(d[seed],split) for d in (zero,probe,prior))
                for a, b, c in zip(z,w,r,strict=True):
                    if a["witness"] != b["witness"] or b["witness"] != c["witness"]:
                        raise ValueError("Different topology or finite-move label across paired arms")
                    for p, q in zip(a["paths"][h], c["paths"][h], strict=True):
                        service_changes += passed(p) != passed(q)
                        change = abs(p["total"]-q["total"]) / max(1., abs(q["total"]))
                        max_relative_replay_drift = max(max_relative_replay_drift, change)
                    direction_changes += a["correct_sign"][h] != c["correct_sign"][h]
                    p, q = a["paths"][h][-1], b["paths"][h][-1]
                    if passed(p) and passed(q):
                        key = a["witness"]["graph"]
                        topology.setdefault(key, []).append(math.log(q["total"]/p["total"]))
            pooled = np.array([np.mean(x) for x in topology.values()])
            if pooled.size == 0:
                raise ValueError("No common-service topology for this slice")
            rng = np.random.default_rng(61124)
            boot = pooled[rng.integers(len(pooled), size=(10000,len(pooled)))].mean(-1)
            out[split].append({"common_topologies": len(pooled),
                               "topology_delta_pct": float(100*np.expm1(pooled.mean())),
                               "topology_ci95_pct": (100*np.expm1(np.quantile(boot,[.025,.975]))).tolist(),
                               "max_relative_zero_replay_drift": max_relative_replay_drift,
                               "archive_service_status_changes": service_changes,
                               "archive_direction_status_changes": direction_changes})
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--archive", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    opt = p.parse_args()
    opt.out.write_text(json.dumps(audit(opt.root, opt.archive), indent=2, allow_nan=False) + "\n",
                       encoding="utf-8")
