"""Publish sealed X4b/c metrics. No Torch, inference or access to held-out anatomy."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np


STEM = "GENFP_MICRO_FACTORS_2026-12-15"
HERE = Path(__file__).parent
PANEL = ("id_24", "ood_42")
LABELS = ("r", "rq", "sq0", "hist_h", "hist_sq", "o_h", "p_h", "o_sq", "p_sq")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf8", newline="") as f:
        yield from csv.DictReader(f)


def table(path, records):
    with path.open("x", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(out, list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def curves(root, scores):
    """Rebuild all count definitions from the 16 states, not just the final summary."""
    pair = defaultdict(dict)
    cases = defaultdict(dict)
    for v in rows(root/"steps.csv"):
        label = v["arm"]
        if label not in LABELS or v["split"] == "equal_pressure_24":
            continue
        side = v["side"]
        key = v["split"], v["seed"], v["index"], v["graph"]
        i = int(v["t"])
        if v["split"] in PANEL:
            if side == "M":
                continue
            power = float(v["power"])
            if i == 0:
                pair[label][key, side] = power
            pair[label][key, side, i] = bool(int(v["ok"])) and power/pair[label][key, side] < 1-1e-8
        else:
            assert v["split"] in ("event_id_24", "event_ood_42") and side == "D"
            data = cases[label].setdefault(key, [])
            assert len(data) == i
            data.append(int(v["ok"]))
    result = []
    for name in LABELS:
        keys = [k[0] for k in pair[name] if len(k) == 2 and k[1] == "D"]
        occ = np.asarray(list(cases[name].values()), bool)
        assert len(keys) == 80 and occ.shape == (158, 16) and not occ[:, 0].any()
        ever = np.maximum.accumulate(occ, axis=1)
        held = ever & ~np.maximum.accumulate(ever & ~occ, axis=1)
        for t in range(1, 16):
            both = sum(pair[name][k, "D", t] and pair[name][k, "N", t] for k in keys)
            result.append(dict(label=name, step=t, both=both, recovered=occ[:, t].sum(),
                               ever=ever[:, t].sum(), held=held[:, t].sum(),
                               regained=(occ[:, t] & ~held[:, t]).sum()))
        check = scores[f"event/D/{name}/all"]
        assert [result[-1][k] for k in ("recovered", "ever", "held", "regained")] == [
            check[k] for k in ("ok", "ever", "held", "returned")]
        assert all(result[t-16]["both"] == scores[f"main/pair/{name}/all"][f"own{t}"] for t in (1, 15))
    return result


def selection(root):
    """Difference in response between the archived F cohorts, clustered by topology."""
    hist = [v for v in rows(root/"readout.csv") if v["split"].startswith("event_")
            and v["ok"] == v["good_s"] == "1"]
    graphs = sorted({v["graph"] for v in rows(root/"readout.csv") if v["split"].startswith("event_")})
    assert len(graphs) == 40
    draws = np.random.default_rng(1214).multinomial(40, [1/40]*40, size=5000)
    W = np.vstack((np.ones(40), draws))
    out = {}
    for arm in ("h", "sq"):
        columns = {}
        for cohort, flag, n in (("risk", "0", 181), ("safe", "1", 571)):
            mat = np.zeros((len(graphs), 6))
            for r in hist:
                if r["good_f"] != flag:
                    continue
                old, new = [float(r[stage+"_"+arm]) for stage in ("o", "p")]
                t0, t1 = [float(r[stage+"_"+arm+"_trend"]) for stage in ("o", "p")]
                mat[graphs.index(r["graph"])] += (1, old, new, new-old, abs(t1)-abs(t0), t1-t0)
            counts = W @ mat
            assert counts[0, 0] == n and (counts[:, 0] > 0).all()
            for j, k in enumerate(("O", "P", "change", "abs_trend_change", "signed_trend_change"), 1):
                columns[cohort+"_"+k] = counts[:, j]/counts[:, 0]
        for k in ("O", "P", "change", "abs_trend_change", "signed_trend_change"):
            columns["safe_minus_risk_"+k] = columns["safe_"+k] - columns["risk_"+k]
        out[arm] = {k: {"mean": float(x[0]), "ci": np.quantile(x[1:], [.025, .975]).tolist()}
                    for k, x in columns.items()}
    return out


def within(root):
    """Match risk and safe steps within an F event and seed; each event gets one vote."""
    group = defaultdict(lambda: [[], []])
    for v in rows(root/"readout.csv"):
        if v["split"].startswith("event_") and v["ok"] == v["good_s"] == "1":
            k = (v["graph"], v["split"], v["index"], int(v["seed"]))
            group[k][int(v["good_f"])].append(v)
    matched = {k: pair for k, pair in group.items() if all(pair)}
    results = []
    for arm in ("h", "sq"):
        for seed in (0, 1, "all"):
            keys = [k for k in matched if seed == "all" or k[-1] == seed]
            top = sorted({k[0] for k in keys})
            W = np.random.default_rng(1214).multinomial(len(top), [1/len(top)]*len(top), size=5000)
            W = np.vstack([np.ones(len(top)), W])[:, [top.index(k[0]) for k in keys]]
            W /= W.sum(1, keepdims=True)
            values = {}
            for stage in ("o", "p"):
                lab = stage+"_"+arm
                arrays = {q: np.array([[np.mean([float(v[lab+q]) for v in side])
                                       for side in matched[k]] for k in keys]) for q in ("", "_trend")}
                for key, val in (("actual", arrays[""]), ("blank", arrays[""]-arrays["_trend"]),
                                 ("trend", arrays["_trend"])):
                    values[stage+"_"+key] = W @ (val[:, 1]-val[:, 0])
            for part in ("actual", "blank", "trend"):
                values["change_"+part] = values["p_"+part]-values["o_"+part]
            np.testing.assert_allclose(values["change_actual"], values["change_blank"]+values["change_trend"],
                                       rtol=0, atol=1.e-14)
            for name, vec in values.items():
                lo, hi = np.quantile(vec[1:], [.025, .975])
                results.append(dict(arm=arm, seed=seed, graphs=len(top), events=len(keys),
                                    statistic=name, mean=vec[0], lo=lo, hi=hi))
    return results


def release(root, dest):
    base = root/"analysis"
    entries = ["gate_cpu", "gate_cuda", "prefix_short", "prefix", "matched", "admission",
               "environment", "environment_probe", "refinement_log", "batch", "jacobian",
               "power", "sealed", "finished", "analysis/report", "check/verified"]
    files = {k: root/(k+".json") for k in entries}
    panels = {k: read(path) for k, path in files.items()}
    seal, end, verified = [panels[k] for k in ("sealed", "finished", "check/verified")]
    stat = panels["analysis/report"]
    assert not panels["admission"]["admit"] and seal["stages"] == ["o", "p"]
    assert seal["proof"] == sha(files["admission"]) and len(seal["runs"]) == 8
    assert sha(files["sealed"]) == end["lock"]["seal"] == verified["seal"]
    assert sha(files["finished"]) == stat["sources"] == verified["source"]
    assert end["readout"] == sha(root/"readout.csv") and len(end["files"]) == 60
    assert panels["batch"]["data"] == sha(root/"batch.csv")
    for key, sig in stat["files"].items():
        assert sha(base/key) == sig
    for key, sig in end["files"].items():
        assert sha(root/"runs"/key) == sig
    for key, meta in seal["runs"].items():
        assert sha(root/key/"e24.pt") == meta["weight"]
        assert sha(root/key/"history.json") == meta["history"]
    for key, script in (("analysis/report", "stats"), ("check/verified", "verify"),
                        ("jacobian", "jacobian"), ("environment_probe", "environment")):
        assert panels[key]["code"] == sha(HERE/f"p2_factors_{script}.py")
    assert sum(v["steps"] for v in verified["replay"].values()) == 48780
    assert sum(int(r["all_systems"]) for r in rows(base/"time.csv")) == 52032
    assert sum(int(r["observations"]) for r in rows(base/"train.csv")) == 196608
    assert all(not v["passed"] for v in stat["gates"].values())
    series = curves(base, stat["scores"])
    effect = selection(root)
    dest.mkdir(exist_ok=False)
    def file(k):
        return dest/(STEM+"_"+k+".csv")
    table(file("CURVES"), series)
    for stem in ("scores", "time", "train", "trend", "phase", "pairs", "paths", "batch"):
        src = (root if stem == "batch" else base)/(stem+".csv")
        file(stem.upper()).write_bytes(src.read_bytes())
    boot = [dict(arm=a, statistic=k, mean=y["mean"], lo=y["ci"][0], hi=y["ci"][1])
            for a, tab in effect.items() for k, y in tab.items()]
    table(file("SELECTIVITY"), boot)
    table(file("WITHIN"), within(root))
    summary = dict(origin={k:sha(path) for k,path in files.items()},
                   programs={p.name:sha(p) for p in sorted(HERE.glob("p2_factors*.py"))},
                   data={p.name:sha(p) for p in sorted(dest.glob("*.csv"))},
                   preregistration=sha(HERE.parents[1]/"protocols"/(STEM+".md")),
                   pairs=stat["paired"], windows=stat["windows"], energy=stat["energy"],
                   gates=stat["gates"], sensitivity=effect, checks=verified["replay"],
                   timing_gate=panels["admission"]["scores"], jacobian=panels["jacobian"]["records"],
                   zero_flow=panels["environment_probe"], correction=panels["refinement_log"],
                   rollout={k:end[k] for k in ("peak", "seconds", "drift", "sensitivity_error")})
    with (dest/(STEM+".json")).open("x",encoding="utf8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, allow_nan=False)
    for arm, m in effect.items():
        print(arm, m["safe_minus_risk_change"])
    print(summary["preregistration"], len(series), len(summary["data"]))


if __name__ == "__main__":
    release(Path(sys.argv[1]), Path(sys.argv[2]))
