"""Post hoc C2 attribution: does Q simply expose more power coordinates?"""
import csv

import numpy as np

from .action_space import Scene
from .decision_audit import C, SEED
from .run_c2 import jobs, OUTPUT, write_csv


def main():
    with (OUTPUT/"decomposition.csv").open() as f:
        original = {(int(r["seed"]), int(r["draw"]), r["proposal"]): float(r["missing"])
                    for r in csv.DictReader(f) if r["stage"] == "A"}
    rows = []
    for seed, i, h, _ in jobs():
        if (seed, i, "Q") not in original:
            continue
        scene = Scene(h, C)
        with np.load(OUTPUT/"draws"/f"{seed}_{i:03d}.npz") as data:
            x = data["A"]
            qmask = data["A_Q"] != 0
            k = int(qmask.sum())
            _, grad, _ = scene.state(x, check=False)
            priority = np.argsort(grad, kind="stable")
            if 0 < k < len(h):
                assert grad[priority[k-1]] < grad[priority[k]]
            omitted = np.ones(len(h))
            omitted[priority[:k]] = 0.
            p = scene.vertex(x, omitted, (-x, 1-x))
            lost = (1-p) @ omitted
            minimum = abs(data["A_R_open"]-x).sum()
            q = original[seed, i, "Q"]
            rows.append(dict(seed=seed, draw=i, k=k, overlap=int(qmask[priority[:k]].sum()),
                             missing_R=original[seed, i, "R"], missing_matched=lost,
                             missing_Q=q, minimum=minimum, diff_pct=100*(lost-q)/minimum))
    write_csv("support.csv", rows)
    for seed in (SEED, SEED+1):
        batch = [r for r in rows if r["seed"] == seed]
        delta = np.array([r["diff_pct"] for r in batch])
        boot = np.random.default_rng(16202026).choice(delta, size=(10000, len(batch)))
        print(seed, "positive negative mean CI", (delta > 1e-6).sum(), (delta < -1e-6).sum(),
              delta.mean(), np.quantile(boot.mean(axis=1), [.025, .975]))
        for field in ("missing_R", "missing_matched", "missing_Q"):
            raw = np.array([r[field] for r in batch])
            print(field, "reachable", (raw < 1e-8).sum(), "median", np.median(raw),
                  np.median(raw / [r["minimum"] for r in batch]))


if __name__ == "__main__":
    main()
