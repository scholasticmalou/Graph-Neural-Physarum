"""Post-table decomposition on saved C2 actions; no refitting or new proposals."""

import json
from pathlib import Path

import numpy as np

from .action_space import Scene
from .decision_audit import C, SEED
from .run_c2 import jobs, OUTPUT, write_csv


def recheck():
    rows = []
    for seed, i, h, _ in jobs():
        stem = OUTPUT / "draws" / f"{seed}_{i:03d}"
        rec = json.loads(stem.with_suffix(".json").read_text())
        if not rec["graph"]["feasible"]:
            continue
        s = Scene(h, C)
        with np.load(stem.with_suffix(".npz")) as data:
            for prop in "RQ":
                row = dict(seed=seed, draw=i, proposal=prop)
                x, d = data["A"], data[f"A_{prop}"]
                mask = d == 0
                p = s.vertex(x, mask.astype(float), (-x, 1-x))
                missing = (1-p[mask]).sum()
                minimum = abs(x-data[f"A_{prop}_open"]).sum()
                if (missing < 1e-8) != (f"A_{prop}_extend" in data):
                    raise ArithmeticError("support test inconsistent with original LP")
                rows.append(dict(**row, stage="A", missing=missing,
                                 fraction=missing/minimum, minimum=minimum))
                for stage in "BC":
                    x, d = data[stage], data[f"{stage}_{prop}"]
                    base = s.state(x)[0]
                    margin = s.margin(x)
                    active = margin <= 1e-10
                    effect = (s.k@d)[active].min(initial=0.)
                    for suffix in ("_first", ""):
                        moves = [data[f"{stage}_{prop}_{a}{suffix}"]-x for a in ("scale", "extend")]
                        sizes = np.array([abs(delta).sum() for delta in moves])
                        same = [move*sizes.min()/max(size, 1e-16)
                                for move, size in zip(moves, sizes)]
                        assert abs(abs(same[0]).sum()-abs(same[1]).sum()) < 1e-9
                        def gains(changes):
                            return np.array([100*(s.state(x+delta)[0]/base-1) for delta in changes])
                        raw, matched = gains(moves), gains(same)
                        rows.append(dict(**row, stage=stage, iteration=1 if suffix else 4,
                                         active=int(active.sum()), effect=effect,
                                         scale_move=sizes[0], extend_move=sizes[1],
                                         raw=raw[1]-raw[0], matched=matched[1]-matched[0],
                                         scale_pct=matched[0], extend_pct=matched[1]))
    write_csv("decomposition.csv", rows)
    for seed in (SEED, SEED+1):
        for p in "RQ":
            sub = [r for r in rows if r["seed"] == seed and r["proposal"] == p]
            a = [r for r in sub if r["stage"] == "A"]
            print(seed, p, "missing min,med,max,median fraction",
                  *np.round(np.quantile([r["missing"] for r in a], [0,.5,1]), 4),
                  round(np.median([r["fraction"] for r in a]), 4))
            rng = np.random.default_rng(16202026)
            boot = rng.integers(len(a), size=(10000, len(a)))
            for scene in "BC":
                for it in (1, 4):
                    t = [r for r in sub if r["stage"] == scene and r["iteration"] == it]
                    raw = np.array([r["raw"] for r in t])
                    matched = np.array([r["matched"] for r in t])
                    ci = np.quantile(matched[boot].mean(axis=1), [.025, .975])
                    print(scene,it,"raw,matched,CI",*np.round([raw.mean(),matched.mean(),*ci],4),
                          "W/L", (matched >= .1).sum(), (matched <= -.1).sum(),
                          "hurt", sum(r["effect"] < -1e-8 for r in t))


if __name__ == "__main__":
    recheck()
