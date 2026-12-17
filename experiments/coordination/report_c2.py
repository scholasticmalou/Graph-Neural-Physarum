"""C2 independent replay checks and paired, within-draw summaries."""

import csv
import json
from pathlib import Path
import sys

import numpy as np

from .action_space import LEVELS, limits, BUDGET
from .decision_audit import C, COUNT, SEED, TARGET
from .run_c2 import jobs


def verify(dst):
    with (dst/"actions.csv").open() as f:
        table = {(int(r["seed"]), int(r["draw"]), r["stage"], r["proposal"], r["arm"]): r
                 for r in csv.DictReader(f)}
    n, maxerr = 0, 0.
    for seed, i, h, _ in jobs():
        stem = dst/"draws"/f"{seed}_{i:03d}"
        rec = json.loads(stem.with_suffix(".json").read_text())
        graph = rec["graph"]
        if graph["feasible"] == 0:
            assert not rec["rows"]
            continue
        full = np.ones(len(h))
        cross = h.copy()
        np.fill_diagonal(cross, 0.)
        with np.load(stem.with_suffix(".npz")) as data:
            for r in rec["rows"]:
                stage, prop, arm = r["stage"], r["proposal"], r["arm"]
                row = table.pop((seed, i, stage, prop, arm))
                name = f"{stage}_{prop}_{arm}"
                if not r.get("reachable", True):
                    assert name not in data
                    continue
                x, d = data[stage], data[f"{stage}_{prop}"]
                for key in ([name] if stage == "A" else [name, name+"_first"]):
                    p = data[key]
                    move = p-x
                    assert p.min() >= -1e-10 and p.max() <= 1+1e-10
                    if arm == "ray":
                        t = move @ d / max(d @ d, 1e-30)
                        assert -1e-8 <= t <= 1+1e-8 and abs(move-t*d).max() < 1e-8
                    else:
                        lo, hi = limits(x, d, arm)
                        assert np.all(move >= lo-1e-9) and np.all(move <= hi+1e-9)
                    if stage != "A":
                        assert abs(move).sum() <= BUDGET+1e-8
                    # Independent ratio evaluation, including every intermediate witness.
                    rates = np.log2(1+h.diagonal()*p/(full+cross@p))
                    assert rates[:C].min() >= TARGET-1e-8
                    if key == name:
                        target = float(row["rate"])
                        assert abs(float(row["move"])-abs(move).sum()) < 1e-8
                    else:
                        target = float(row["first_gain"])+r["base"]
                    maxerr = max(maxerr, abs(target-rates.sum()))
                    n += 1
    assert not table and maxerr < 1e-7
    return dict(replayed=n, rate_error=maxerr)


def paired(rel, control, fresh, boot):
    diff = rel[fresh] - rel[control]
    ci = np.quantile(diff[boot].mean(axis=1), [.025, .975])
    return dict(old=control, new=fresh, wins=int((diff >= .1).sum()),
                losses=int((diff <= -.1).sum()), mean_pp=diff.mean(),
                median_pp=np.median(diff), low=ci[0], high=ci[1])


def summarize(dst):
    with (dst/"graphs.csv").open() as f:
        graphs = list(csv.DictReader(f))
    with (dst/"actions.csv").open() as f:
        rows = list(csv.DictReader(f))
    rng = np.random.default_rng(16202026)
    report = []
    for seed in (SEED, SEED+1):
        batch = [r for r in graphs if int(r["seed"]) == seed]
        assert len(batch) == COUNT
        valid = [r for r in batch if int(r["feasible"])]
        n = len(valid)
        print("seed", seed, "valid", n, "already OK", sum(int(r["start_ok"]) for r in batch),
              "B=C", sum(float(r["bc_move"]) <= 1e-8 for r in valid),
              "max KKT", max(float(r["kkt"]) for r in valid))
        print("bill", {key:sum(int(r[key]) for r in batch)
                       for key in ("projections", "lp", "responses", "lines", "evaluations")})
        boot = rng.integers(n, size=(10000, n))
        for stage, names in (("A", ("R", "Q", "off")), ("B", "RQ"), ("C", "RQ")):
            for prop in names:
                tab = [r for r in rows if int(r["seed"]) == seed
                       and r["stage"] == stage and r["proposal"] == prop]
                arms = {name: [r for r in tab if r["arm"] == name] for name in LEVELS}
                for arm in arms.values():
                    assert [r["draw"] for r in arm] == [r["draw"] for r in valid]
                def vals(arm, key):
                    return np.array([float(r[key]) if r[key] else np.nan for r in arms[arm]])

                info = dict(seed=seed, stage=stage, proposal=prop, n=n)
                print(stage, prop, "support", np.median(vals("ray", "support")))
                if stage == "A":
                    for arm in LEVELS:
                        keep = vals(arm, "reachable") == 1
                        m = vals(arm, "move")[keep]
                        st = vals(arm, "steps")[keep]
                        sub = dict(**info, arm=arm, reachable=len(m))
                        if len(m):
                            sub.update(median_move=np.median(m), mean_move=m.mean(),
                                       gap=(m-vals("open", "move")[keep]).mean(),
                                       median_steps=np.median(st), within_one=int((st <= 1).sum()))
                        report.append(sub)
                        print(arm, len(m), "mean,med,steps,one,gap",
                              *[round(sub[k], 3) for k in ("mean_move", "median_move", "median_steps",
                                                          "within_one", "gap") if k in sub])
                    continue
                base = vals("ray", "base")
                blocked = vals("ray", "alpha") <= 1e-8
                linear = {a:vals(a, "linear") for a in LEVELS}
                rel = {a:100*vals(a, "gain")/base for a in LEVELS}
                print("base", round(base.mean(), 3), "blocked", blocked.sum(),
                      "max_step_loss", (vals("ray", "max_step_gain") < -1e-6).sum())
                print("arm gain% mean L1 marginal+ beat-ray-cert wins-blocked")
                for j, arm in enumerate(LEVELS):
                    adds = linear[arm] - (linear[LEVELS[j-1]] if j else 0)
                    positive = vals(arm, "gain") > vals("ray", "gain")+1.1e-6
                    sub = dict(**info, arm=arm, blocked=int(blocked.sum()),
                               support=np.median(vals(arm, "support")), base=base.mean(),
                               mean_pct=rel[arm].mean(), gain=vals(arm, "gain").mean(),
                               first_pct=np.mean(100*vals(arm, "first_gain")/base),
                               move=vals(arm, "move").mean(), marginal=int((adds > 1e-6).sum()),
                               beats_line=int(positive.sum()),
                               on_blocked=int((blocked & (rel[arm] >= .1)).sum()))
                    if arm == "open":
                        for name in ("no_new_up", "no_new_down"):
                            sub[name] = int(((linear[arm] - vals(arm, name)) > 1e-6).sum())
                    report.append(sub)
                    print(arm, *[round(sub[k], 3) for k in ("mean_pct", "move", "marginal",
                                 "beats_line", "on_blocked", "no_new_up", "no_new_down") if k in sub])
                for old, new in [*zip(LEVELS[:-1], LEVELS[1:]), ("scale", "open")]:
                    pair = paired(rel, old, new, boot)
                    report.append(dict(**info, **pair))
                    print(old, new, *[round(pair[k], 3) for k in
                                      ("wins", "losses", "mean_pp", "low", "high")])
    with (dst/"paired.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in report for k in r)))
        writer.writeheader()
        writer.writerows(report)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    print("check", verify(folder))
    summarize(folder)
