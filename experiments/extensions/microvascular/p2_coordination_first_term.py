"""Post hoc X9b: rank known T1 outcomes with the same hypothetical suffix.

No simulation: the difference of instantaneous shaped terms is affine in
the common suffix discount, so its minimum is attained at 1/T or 1.
"""
import csv
import hashlib
import math
from pathlib import Path
from statistics import fmean
import sys


STEM = "GENFP_MICRO_COORDINATION_2026-12-15"
INPUT = "651fb8ea45db783aedcfd596b42d8f1a5250535440e0f6270ad3f630f6ecc2d9"
DELTA = .02
T = 15


def terms(slack, percent):
    u = (slack - DELTA) / DELTA
    debit = DELTA * (max(-u, 0.) + math.log1p(math.exp(-abs(u))))
    credit = (.5 + .5 * math.tanh(u / 2)) / (2 + percent / 100)
    return debit, credit


def contrast(row):
    debit, credit = terms(float(row["slack"]), float(row["pct"]))
    old_debit, old_credit = terms(float(row["old_slack"]), float(row["old_pct"]))
    slope = old_credit - credit
    return min(debit - old_debit + slope * f for f in (1 / T, 1.))


def summarize(arm, side, group, rows):
    minima = [contrast(row) for row in rows]
    def col(key):
        return [float(row[key]) for row in rows]

    return dict(arm=arm, side=side, group=group, n=len(rows),
                strictly_prefer_old=sum(v > 1.e-12 for v in minima),
                minimum_gap=min(minima), old_min_slack=min(col("old_slack")),
                min_slack=min(col("slack")), mean_old_pct=fmean(col("old_pct")),
                mean_pct=fmean(col("pct")),
                old_higher_margin=sum(a > b for a, b in zip(col("old_slack"), col("slack"))))


def main(source, dest):
    file = source / (STEM + "_FIRST_CASES.csv")
    assert hashlib.sha256(file.read_bytes()).hexdigest() == INPUT
    with file.open(encoding="utf8", newline="") as fp:
        cases = list(csv.DictReader(fp))
    result = []
    for arm in sorted({row["arm"] for row in cases}):
        for side in ("D", "N"):
            rows = [r for r in cases if r["arm"] == arm and r["side"] == side]
            assert len({(r["seed"], r["part"], r["index"]) for r in rows}) == len(rows) == 80
            result.append(summarize(arm, side, "all", rows))
            misses = [r for r in rows if float(r["pct"]) >= -1.e-6 and float(r["slack"]) >= 0]
            if misses:
                result.append(summarize(arm, side, "no_saving_feasible", misses))
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / (STEM + "_FIRST_TERM.csv")).open("x", encoding="utf8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
