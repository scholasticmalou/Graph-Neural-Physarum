"""Run the pre-registered C2 audit, checkpointing independent draw records."""

import csv
import hashlib
import json
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy

from .action_space import LEVELS, Scene, proposals
from .decision_audit import (C, COUNT, SEED, TARGET, direct_lp, eliminate,
                             paired_gains, qos)

ORIGINAL = Path("archive/genfp_coordination_20261216/cases.csv")
PROTOCOL = Path("experiments/protocols/GENFP_COORDINATION_C2_2026-12-16.md")
HERE = Path(__file__).parent
OUTPUT = Path("c2")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_ladder(rows, stage):
    if stage == "A":
        cost = [r.get("move", np.inf) for r in rows]
        if any(a+1e-7 < b for a, b in zip(cost, cost[1:])) or cost[-1] == np.inf:
            raise ArithmeticError(f"non-nested minimum costs {cost}")
        if cost[2] != cost[3]:
            raise ArithmeticError("full-power sign invariant")
    else:
        g = [r["linear"] for r in rows]
        if min(g) < -1e-6 or min(np.diff(g)) < -1e-6:
            raise ArithmeticError(f"non-nested marginal opportunities {g}")
        for key in ("no_new_up", "no_new_down"):
            if not g[3]-1e-6 <= rows[-1][key] <= g[-1]+1e-6:
                raise ArithmeticError("unidentified activation")


def run_one(job):
    seed, i, h, expected = job
    label = f"{seed}_{i:03d}"
    save = OUTPUT / "draws" / (label+".json")
    sig = hashlib.sha256(h.astype("<f8").tobytes()).hexdigest()
    if save.is_file():
        old = json.loads(save.read_text())
        assert old["graph"]["sha256"] == sig
        return old
    start = time.perf_counter()
    ref = direct_lp(h, C)
    _, a, _ = eliminate(*qos(h, C))
    possible = a is not None and a.max() <= 1+1e-10
    assert possible == (ref is not None)
    if expected:
        assert expected["sha256"] == sig and int(expected["feasible"]) == int(possible)
    s = Scene(h, C)
    full = np.ones(len(h))
    total, _, low = s.state(full, check=False)
    graph = dict(seed=seed, draw=i, sha256=sig, feasible=int(possible),
                 full_rate=total, full_minimum=low, start_ok=int(low >= TARGET-1e-8))
    result, arrays = dict(graph=graph, rows=[]), {}
    if possible:
        s.state(ref)
        b, residual = s.projection()
        c = s.continuation(b)
        graph.update(kkt=residual, bc_move=abs(b-c).sum())
        for stage, x in (("A", full), ("B", b), ("C", c)):
            if stage == "A" and graph["start_ok"]:
                continue
            base, grad, initial = s.state(x, check=stage != "A")
            arrays[stage] = x
            margin = s.margin(x)
            candidates = proposals(x, grad, s.k, margin)
            if stage == "A":
                candidates["off"] = -x
            for proposal, d in candidates.items():
                label = f"{stage}_{proposal}"
                arrays[label] = d
                rows = []
                for arm in LEVELS:
                    if stage == "A":
                        stat, point = s.recover(x, d, arm)
                    else:
                        stat, point, first = s.improve(x, d, arm)
                        arrays[f"{label}_{arm}_first"] = first
                        if arm == "open":
                            stat.update(s.necessity(x, d))
                    if point is not None:
                        arrays[f"{label}_{arm}"] = point
                    rows.append(dict(seed=seed, draw=i, stage=stage, proposal=proposal,
                                     arm=arm, support=int((d != 0).sum()), base=base,
                                     initial=initial, planned=abs(d).sum(),
                                     active=int((margin <= 1e-9).sum()), **stat))
                check_ladder(rows, stage)
                if proposal == "off":
                    assert rows[0]["reachable"] == 0
                    assert abs(rows[1]["move"]-rows[-1]["move"]) < 1e-7
                result["rows"].extend(rows)
        np.savez_compressed(save.with_suffix(".npz"), **arrays)
    graph.update(seconds=time.perf_counter()-start, **s.bill)
    tmp = save.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False), encoding="utf8")
    tmp.replace(save)
    return result


def jobs():
    with ORIGINAL.open(encoding="utf8") as src:
        known = {int(row["draw"]): row for row in csv.DictReader(src) if row["side"] == "2000"}
    assert len(known) == COUNT
    for seed in (SEED, SEED+1):
        rng = np.random.default_rng(seed)
        for i in range(COUNT):
            h = dict(paired_gains(rng))[2000]
            yield seed, i, h, known[i] if seed == SEED else None


def write_csv(name, rows):
    keys = dict.fromkeys(k for r in rows for k in r)
    with (OUTPUT/name).open("x", encoding="utf8", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def checked(job):
    try:
        return run_one(job)
    except Exception as err:
        raise RuntimeError(f"problem in {job[:2]}") from err


def main():
    start = time.perf_counter()
    meta = dict(python=platform.python_version(), scipy=scipy.__version__, numpy=np.__version__,
                workers=3, threads=os.getenv("OPENBLAS_NUM_THREADS"),
                sha256={p.name: digest(p) for p in (Path(__file__), HERE/"action_space.py",
                                                    HERE/"decision_audit.py", PROTOCOL, ORIGINAL)})
    (OUTPUT/"draws").mkdir(parents=True, exist_ok=True)
    record = OUTPUT/"config.json"
    if record.exists():
        if json.loads(record.read_text()) != meta:
            raise RuntimeError("Run changed; start a separate directory")
    else:
        record.write_text(json.dumps(meta, indent=2))
    results = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for i, result in enumerate(pool.map(checked, jobs()), 1):
            results.append(result)
            if i % 32 == 0:
                print(i, "cases", len([r for r in results if r["rows"]]), "feasible")
    write_csv("graphs.csv", [r["graph"] for r in results])
    write_csv("actions.csv", [row for r in results for row in r["rows"]])
    timing = dict(elapsed=time.perf_counter()-start,
                  graph_seconds=sum(r["graph"]["seconds"] for r in results))
    (OUTPUT/"complete.json").write_text(json.dumps(timing, indent=2))
    print(timing)


if __name__ == "__main__":
    main()
