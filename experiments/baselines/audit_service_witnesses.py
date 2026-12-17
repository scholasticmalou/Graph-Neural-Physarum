"""Find already delivered feasible alternatives, not the minimum cost of repair."""
import csv
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[2] / "results"


def read(name):
    with (RESULTS / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def water():
    data = read("GENFP_FORMAL_WATER_2026-12-14_ROWS.csv")
    records = [r for r in data if r["task"] in ("wide", "tight")]
    by = {(r["task"], r["graph"], r["init"], r["method"], r["seed"]): r for r in records}
    assert len(by) == len(records) == 960
    for (task, graph, start, arm, seed), r in by.items():
        if arm != "plain" or r["ok"] != "False":
            continue
        for alt, s in (("plain", str(1-int(seed))), ("fs", seed)):
            other = by[task, graph, start, alt, s]
            assert other["key"] == r["key"] and other["head"] == r["head"]
            assert r["start_J"] == other["start_J"] and r["start"] == other["start"]
            yield dict(domain="water", task=task, key=r["key"], condition=r["head"],
                       start=start, actor=arm+seed, alternative=alt+s, gap=float(r["gap"]),
                       unit="kW", power=float(r["kW"]), alt_power=float(other["kW"]),
                       alt_ok=other["ok"]=="True")


def micro():
    data = read("GENFP_MICRO_O_2026-12-14_ENDPOINTS.csv")
    records = [r for r in data if r["task"].startswith("event_")]
    by = {(r["task"], r["graph"], r["event"], r["id"], r["arm"]): r for r in records}
    assert len(by) == len(records) == 79*7
    for (task, graph, event, idx, arm), r in by.items():
        if arm not in ("o0", "o1") or r["ok"] != "False":
            continue
        for alt in ("o1" if arm == "o0" else "o0", "unit"):
            other = by[task,graph,event,idx,alt]
            assert r["targets"] == other["targets"]
            yield dict(domain="micro", task=task, key=graph, condition=event,
                       start=idx, actor=arm, alternative=alt, gap=float(r["gap"]),
                       unit="nW", power=float(r["power"]), alt_power=float(other["power"]),
                       alt_ok=other["ok"]=="True")


if __name__ == "__main__":
    rows = [*water(), *micro()]
    for r in rows:
        r["witness_delta_pct"] = 100*(r["alt_power"]/r["power"]-1) if r["alt_ok"] else None
    with (RESULTS/"GENFP_SERVICE_WITNESSES_2026-12-14.csv").open("x",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "comparisons")
