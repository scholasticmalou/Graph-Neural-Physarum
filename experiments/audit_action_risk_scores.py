"""Read-only audit of sealed validation scores. No model loading or threshold changes."""
from collections import Counter, defaultdict
from itertools import groupby, product
from pathlib import Path
import csv
import hashlib
import json
import math
import random
import statistics

ROOT = Path(__file__).resolve().parents[1] / "results"
NAME = "GENFP_ACTION_RISK_GATE_2026-12-13"


def ranking(rows, tier):
    # A tied score enters as a whole. Keep the least FP cost for each attainable TP.
    tp = fp = 0
    cost = {0: 0}
    weighted = []
    for _, block in groupby(sorted(rows, key=lambda r: -r[tier]), key=lambda r: r[tier]):
        labels = [r["y"] for r in block]
        hits = sum(labels)
        tp += hits
        fp += len(labels) - hits
        cost.setdefault(tp, fp)
        weighted.append(hits * tp / (tp + fp))
    return math.fsum(weighted) / tp, cost


def ceiling(rows, tier):
    # Deliberately optimistic: separate cutoffs and a shared FP allowance, no PPV floor.
    costs = [ranking([r for r in rows if r["seed"] == s], tier)[1] for s in (0, 1)]
    pos = sum(r["y"] for r in rows)
    neg = len(rows) - pos
    budget = neg // 500
    best, needed = 0, neg
    for (tp0, fp0), (tp1, fp1) in product(*(v.items() for v in costs)):
        if fp0 + fp1 <= budget:
            best = max(best, tp0 + tp1)
        if 10 * (tp0 + tp1) >= 9 * pos:
            needed = min(needed, fp0 + fp1)
    return dict(fp_budget=budget, max_tp=best, max_recall=best / pos,
                min_fp_at_90=needed, min_fpr_at_90=needed / neg)


def contrast(rows, keys):
    # Both probes face the same resampled topologies, with all their correlated decisions.
    by_key = defaultdict(Counter)
    for r in rows:
        by_key[r["key"]]["n"] += 1
        by_key[r["key"]]["delta"] += r["M_alarm"] - r["F_alarm"]
    counts = [(by_key[k]["n"], by_key[k]["delta"]) for k in keys]
    rng = random.Random(112917)
    samples = []
    for _ in range(2000):
        n, diff = zip(*rng.choices(counts, k=len(keys)))
        if sum(n):
            samples.append(sum(diff) / sum(n))
    qs = statistics.quantiles(samples, n=40, method="inclusive")
    return dict(delta_M_F=sum(d for _, d in counts) / len(rows), ci95=[qs[0], qs[-1]])


def audit():
    doc = json.loads((ROOT / (NAME + ".json")).read_bytes())
    path = ROOT / (NAME + "_scores.csv")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == doc["csv"]
    assert hashlib.sha256((ROOT / (NAME + "_curves.npz")).read_bytes()).hexdigest() == doc["pr"]
    episodes = defaultdict(list)
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            for k in ("seed", "step"):
                r[k] = int(r[k])
            for k in ("level", "m", "d", "G", "F", "M"):
                r[k] = float(r[k])
            for k in ("eligible", "y", "G_alarm", "F_alarm", "M_alarm"):
                assert r[k] in ("True", "False")
                r[k] = r[k] == "True"
            assert r["eligible"] == (r["m"] > 0) and r["y"] == (r["d"] > 1e-4)
            for tier in "GFM":
                locked = doc["pre"]["models"][tier + str(r["seed"])]
                assert r[tier + "_alarm"] == (r[tier] >= locked["threshold"])
            episodes[r["key"], r["seed"], r["level"]].append(r)
    keys = sorted({k[0] for k in episodes})
    assert len(keys) == 800 and len(episodes) == 4800
    eligible, first, repeat = [], [], []
    for trajectory in episodes.values():
        assert [r["step"] for r in trajectory] == list(range(1, 16))
        rows = [r for r in trajectory if r["eligible"]]
        eligible.extend(rows)
        danger = [r for r in rows if r["y"]]
        first.extend(danger[:1])
        repeat.extend(danger[1:])
    assert len(eligible) == doc["eligible"]
    checked = {}
    for tier in "GFM":
        target = doc["validation"][tier]["main"]
        alarm = tier + "_alarm"
        tp = sum(r[alarm] and r["y"] for r in eligible)
        fp = sum(r[alarm] and not r["y"] for r in eligible)
        ap, _ = ranking(eligible, tier)
        assert (tp, fp) == (target["all"]["tp"], target["all"]["fp"])
        assert abs(ap - target["all"]["ap"]) < 1e-12
        assert sum(r[alarm] for r in first) == target["episodes"]["initial_recalled"]
        checked[tier] = dict(tp=tp, fp=fp, ap=ap, optimistic=ceiling(eligible, tier))
    groups = {}
    for group, rows in (("all", first + repeat), ("first", first), ("repeat", repeat),
                        ("first_out", [r for r in first if r["m"] >= .02]),
                        ("first_deep", [r for r in first if r["d"] >= 1]),
                        ("first_deep_out", [r for r in first if r["m"] >= .02 and r["d"] >= 1])):
        hits = {t: sum(r[t + "_alarm"] for r in rows) for t in "GFM"}
        groups[group] = dict(n=len(rows), hits=hits, graphs=len({r["key"] for r in rows}),
                             **contrast(rows, keys))
    return dict(source=doc["csv"], checked=checked, groups=groups,
                first_steps=Counter(r["step"] for r in first))


if __name__ == "__main__":
    report = json.dumps(audit(), indent=2, allow_nan=False)
    (ROOT / (NAME + "_audit.json")).write_text(report + "\n", encoding="utf8")
    print(report)
