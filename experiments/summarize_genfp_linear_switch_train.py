"""Topology-paired summaries for the frozen Stage L-Train evaluation."""

import argparse
import json
from pathlib import Path

import numpy as np


SEEDS = (0, 1)
ARMS = ("frozen", "static", "switch", "unit")


def percent_ratio(numer, denom):
    return float(np.expm1(np.log(np.asarray(numer) / denom).mean()) * 100.)


def topology_ci(rows, arm, control, *, cumulative):
    series = lambda p: np.sum(p["cost"]) if cumulative else p["cost"][-1]
    grouped = [np.mean([np.log(series(r[arm])/series(r[control])) for r in rows if r["index"] == i])
               for i in range(8)]
    a = np.asarray(grouped)
    rng = np.random.default_rng(19713)
    draws = a[rng.integers(0, len(a), size=(10000, len(a)))].mean(axis=1)
    return {"lo": float(np.expm1(np.quantile(draws, .025)) * 100.),
            "hi": float(np.expm1(np.quantile(draws, .975)) * 100.),
            "wins": int((a < -1e-9).sum()), "topologies": len(grouped)}


def stats(rows, arm):
    p = [r[arm] for r in rows]
    c = np.asarray([a["cost"] for a in p])
    z = c[:, 0]
    net = np.asarray([sum(abs(a-b) for a, b in zip(y["states"][-1], y["states"][0], strict=True))*.5 for y in p])
    moved = np.asarray([x["material"] for x in p])
    length = min(c.shape[-1], 9)
    if length != 9 or (moved > .25+1e-12).any() or max(x["evaluations"] for x in p) > 9:
        raise ValueError("Budget violation in summary")
    out = {"T_vs_no_move_pct": percent_ratio(c[:, -1], z), "AUC_vs_no_move_pct": percent_ratio(c.mean(1), z),
           "moved_pct_median": float(np.median(moved)*100.), "net_pct_median": float(np.median(net)*100.),
           "extra_pct_median": float(np.median(moved-net)*100.),
           "win_no_move": int((c[:, -1] < z-1e-12).sum()), "rows": len(rows)}
    if arm != "unit":
        out["first_new_beats_old"] = sum(x["first"]["new"] < x["first"]["old"]-1e-12 for x in p)
        out["first_new_beats_idle"] = sum(x["first"]["new"] < float(r)-1e-12 for x, r in zip(p, z))
        out["first_matched_pct_median"] = float(np.median([x["common_first_material"] for x in p])*100.)
    if not arm.startswith("own") and arm != "unit":
        for ref in ("unit", "frozen", "static"):
            if arm == ref:
                continue
            u = np.asarray([r[ref]["cost"] for r in rows])
            out[f"T_vs_{ref}_pct"] = percent_ratio(c[:, -1], u[:, -1])
            out[f"AUC_vs_{ref}_pct"] = percent_ratio(c.sum(1), u.sum(1))
            out[f"T_beats_{ref}"] = int((c[:, -1] < u[:, -1]-1e-12).sum())
            out[f"T_vs_{ref}_boot95_pct"] = topology_ci(rows, arm, ref, cumulative=False)
            out[f"AUC_vs_{ref}_boot95_pct"] = topology_ci(rows, arm, ref, cumulative=True)
    return out


def summarize(path):
    raw = json.loads(path.read_text(encoding="utf-8"))
    out = {"paired": {}, "own_prefix": {}, "by_seed": {}, "training": raw["manifest"]}
    for n in (20, 40):
        p = [r for r in raw["rows"] if r["n"] == n]
        needed = {(i, j, s) for i in range(8) for j in ("A_to_B", "B_to_A") for s in SEEDS}
        if len(p) != len(needed) or {(r["index"], r["direction"], r["seed"]) for r in p} != needed:
            raise ValueError("Incomplete topology/seed/demand pairing")
        out["paired"][n] = {a: stats(p, a) for a in ARMS}
        out["own_prefix"][n] = {a: stats(p, a) for a in ("own_static", "own_switch")}
        out["by_seed"][n] = {s: {a: stats([r for r in p if r["seed"] == s], a) for a in ARMS} for s in SEEDS}
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evaluation", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(summarize(args.evaluation), indent=2, allow_nan=False) + "\n", encoding="utf-8")
