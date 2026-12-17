"""Preflight the P1 definitions on the sealed P0 report. No model or solver calls."""
from collections import Counter
import csv
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[2] / "results"
NAME = "GENFP_ABSOLUTE_SERVICE_P0_2026-12-14"
REPORT_DIGEST = "deffed3eedbe72d4681cf39f530931d7c4375577ebfb6588edcdd1a65d118d51"


def partition(states):
    """Include T0, so loss of initial service counts even if it never returns."""
    if not states or set(states) - {"0", "1"}:
        raise ValueError("expected a binary trajectory")
    if "1" not in states:
        return "never"
    if "10" not in states:
        return "held"
    return "returned" if states[-1] == "1" else "lost"


def check_definitions():
    examples = {"000": "never", "001": "held", "111": "held", "100": "lost",
                "101": "returned", "010101": "returned", "1010": "lost"}
    for s, expected in examples.items():
        assert partition(s) == expected
        assert int(s[0]) + s.count("01") - s.count("10") == int(s[-1])
    for bad in ("", "010?", "1102"):
        try:
            partition(bad)
        except ValueError:
            continue
        raise AssertionError(bad)

    # A round trip on two edges costs 0.2 each way, despite zero net change.
    a, b = Fraction(3, 5), Fraction(2, 5)
    assert abs(a-b) <= Fraction(1, 4) < 2*abs(a-b)


def check():
    check_definitions()
    report = BASE / (NAME + ".json")
    assert sha256(report.read_bytes()).hexdigest() == REPORT_DIGEST
    book = json.loads(report.read_text(encoding="utf-8"))
    path = BASE / (NAME + "_PATHS.csv")
    assert sha256(path.read_bytes()).hexdigest() == book["tables"][path.name]
    groups, seen = {}, set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            s, task = row["states"], row["task"]
            label = row["regime"] + "_" + row["arm"]
            key = task, label, row["key"], row["head"], row["seed"]
            assert key not in seen
            seen.add(key)
            assert len(s) == 16 and (s[0] == "1") == (task == "nominal")
            assert int(row["ok"]) == int(s[-1])
            assert int(row["ever"]) == int("1" in s[1:])
            assert int(row["crosses"]) == s.count("10")
            assert int(s[0]) + s.count("01") - s.count("10") == int(s[-1])
            c = groups.setdefault((task, label), Counter())
            c[partition(s)] += 1
            c["exits"] += s.count("10")
            if row["arm"] == "sec":
                t = int(row["stop_t"])
                assert 0 <= t <= 15
                assert (int(row["alarms"]) > 0) == (t < 15)
                assert t == 15 or s[t] == "1"
                ceiling = int(s[-1] == "1" or int(row["alarms"]) > 0)
                assert ceiling == int(row["stop_ok"]) == int(s[t])
                c["stop_bound"] += ceiling
                c["alarms"] += int(row["alarms"])
    assert len(seen) == 9600 and len(groups) == 12
    print("task arm never held returned lost exits alarm_only_ceiling")
    for (task, label), c in sorted(groups.items()):
        ref = book["metrics"][task]["all"][label]
        counts = [c[k] for k in ("never", "held", "returned", "lost")]
        assert sum(counts) == ref["n"] == 800
        assert c["held"] + c["returned"] == ref["ok"]
        assert c["returned"] + c["lost"] == ref["reopen"]
        assert c["lost"] == ref["relost"]
        if label.endswith("_sec"):
            assert c["stop_bound"] == ref["alarm"]["ok"]
            assert c["alarms"] == ref["alarm"]["alarms"]
            assert c["exits"] == ref["alarm"]["crosses"]
        print(task, label, *counts, c["exits"], c.get("stop_bound", "-"))
    print("PASS: 9600 P0 trajectories, four-way partition and stopping ceiling.")


if __name__ == "__main__":
    check()
