"""Recheck X21 against the archived cuts and publish descriptive one-step counts."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import median, mean

HOME = Path(__file__).resolve().parents[3]
ROOT = HOME / "archive/micro_action_witness_20261215"
BASE = ROOT / "replay"
NAME = "GENFP_MICRO_ACTION_WITNESS_2026-12-15"
CUTS = "GENFP_MICRO_DIRECT_ADOPTION_2026-12-15_CUTS.csv"
SEAL = "fa29987df0afdc3e6889f180e85d65f6078cb27e63b28fe6c7fa67a3cb8d8272"
ARMS = ("R", "Q", "Qfix", "V", "Vhalf")
LEVELS = ("first", "stable")


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def csv_rows(file):
    with file.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def table(key, rows):
    path = HOME / "results" / f"{NAME}_{key}.csv"
    with path.open("w", encoding="utf8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    print(key, len(rows), digest(path))


def benefit(r, frac=.5):
    return (r["margin"] >= 0 and r["gain"] > 1e-8 and
            r["gain"] >= frac * max(0., r["original_gain"]))


def key(r):
    return tuple(r[f] for f in ("batch", "side", "seed", "j", "t"))


def verified():
    stamp = BASE / "complete.json"
    assert digest(stamp) == SEAL
    meta = json.loads(stamp.read_text())
    lock = meta["lock"]
    for file, attr in [(Path(__file__).with_name("p2_x21_replay.py"), "source"),
                       (HOME / "experiments/protocols" / (NAME + ".md"), "spec"),
                       (HOME / "results" / CUTS, "cuts")]:
        assert digest(file) == digest(ROOT / file.name) == lock[attr]
    refs = {key(r): r for r in csv_rows(ROOT / CUTS) if r["side"] == "event" or
            (r["side"] == "N" and r["batch"] == "300")}
    cases = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    costs = []
    seen = set()
    cols = "param original_move original_gain before distance rate tv raw_pred estimated adjusted margin gain power target_before target_pred target_true target_delta turnover quota"
    for name, h in meta["jobs"].items():
        rec = BASE / f"{name}.json"
        assert digest(rec) == h
        job = json.loads(rec.read_text())
        path = rec.with_suffix(".csv")
        assert job["lock"] == lock and digest(path) == job["csv"]
        count = 0
        for r in csv_rows(path):
            ref = refs[key(r)]
            assert all(r[c] == ref[c] for c in ("group", "occluded", "graph", "before"))
            for col in cols.split():
                r[col] = float(r[col])
            assert abs(r["original_gain"] + float(ref["change"])) < 1e-9
            assert abs(r["original_move"] - float(ref["move"])) < 1e-10
            assert (int(r["n_bad"]) == 0) == (r["margin"] >= 0)
            assert int(r["half"]) == benefit(r)
            assert 0. <= r["rate"] <= 1. and 0. <= r["quota"] <= 1.
            if r["arm"] == "original":
                assert key(r) not in seen
                seen.add(key(r))
                assert abs(r["gain"] - r["original_gain"]) < 1e-9
                assert abs(r["margin"] - float(ref["after"])) < 1e-8
                assert abs(r["raw_pred"] - float(ref["proposal_forecast"])) < 1e-8
                assert not ref["forecast"] or abs(r["estimated"] - float(ref["forecast"])) < 1e-8
                assert r["turnover"] < 1e-10 and (r["margin"] < 0) == (r["group"] == "first")
            ratio = {"V": 1., "Vhalf": .5, "R": r["param"]}.get(r["arm"])
            if ratio is not None:
                assert abs(r["tv"] - ratio * r["original_move"]) < 2e-12
            cases[r["pair"]][r["group"]][r["arm"]].append(r)
            count += 1
        assert job["cost"]["all_systems"] == job["cost"]["equilibria"] == count
        assert not job["cost"]["adjoints"]
        assert sum(job["skipped"].values()) + count == 41 * job["states"]
        costs.append(dict(job=name, states=job["states"], systems=count,
                          setup=job["source"]["setup"].get("equilibria", 0),
                          preview_slots=job["preview_slots"], aux=job["auxiliary_slots"],
                          seconds=job["seconds"], solve_s=job["solve_s"], preview_s=job["preview_s"],
                          residual=job["cost"]["peak_mass"], **job["skipped"], **job["errors"]))
    assert len(cases) == 180 and len(seen) == 360 and len(costs) == 12
    assert all(key(r) in seen for r in refs.values() if r["group"] == "first")
    for group in cases.values():
        assert set(group) == set(LEVELS)
        for a in group.values():
            b = a["original"][0]
            assert len(a["original"]) == 1 and len(a["R"]) == len(a["Q"]) == len(a["Qfix"]) == 8
            for arm in ARMS:
                assert len(set(r["param"] for r in a[arm])) == len(a[arm])
                for r in a[arm]:
                    assert key(r) == key(b)
                    assert abs(r["power"] / b["power"] * (1-b["gain"]) - (1-r["gain"])) < 1e-9
                    p = r["param"]
                    quota = b["quota"] if arm == "R" else b["quota"] + abs(p) * ((p > 0) - b["quota"])
                    assert abs(r["quota"] - quota) < 1e-12
                    if arm == "Qfix":
                        assert abs(r["rate"] - b["rate"]) < 1e-12
    table("COST", costs)
    print("wall", meta["seconds"], "sums", {k: sum(j[k] for j in costs) for k in
          ("states", "systems", "setup", "V", "Vhalf", "preview_slots", "aux", "seconds", "solve_s", "preview_s")})
    print("peaks", {k: max(j[k] for j in costs) for k in ("residual", "mass", "move", "x", "power", "preview")})
    return cases


def choice(rows):
    # Keep the original in the pool, preferring the smaller change in a tie.
    return max(rows, key=lambda r: (r["estimated"], -abs(r["param"])))


def best(rows):
    return max((r["gain"] for r in rows if r["margin"] >= 0), default=None)


def win(a, b):
    return float(a > b + 1e-12) if abs(a-b) > 1e-12 else .5


def med(seq):
    seq = list(seq)
    return median(seq) if seq else None


def detail(group):
    orig = group["original"][0]
    res = dict(orig)
    for arm in (*ARMS, "all"):
        opts = group[arm] if arm != "all" else sum((group[k] for k in ARMS), [])
        good = [r for r in opts if benefit(r)]
        selected = choice([orig, *opts])
        res.update({arm+"_"+k: v for k,v in dict(
            valid=len(opts), safe=int(any(r["margin"] >= 0 for r in opts)),
            gain=best(opts), joint=int(any(benefit(r, 0) for r in opts)), half=int(bool(good)),
            deep=int(any(benefit(r, .9) for r in opts)),
            ordered=int(any(r["estimated"] > orig["estimated"] + 1e-12 for r in good)),
            top=selected["arm"], top_u=selected["param"], top_safe=int(selected["margin"] >= 0),
            top_half=int(benefit(selected)), top_gain=selected["gain"],
            harmed=int(any(r["margin"] < 0 for r in opts)),
            best_u=max(good, key=lambda r:r["gain"])["param"] if good else None,
            best_margin=max(good, key=lambda r:r["gain"])["margin"] if good else None,
            ordered_fraction=mean(win(r["estimated"], orig["estimated"]) for r in good) if good else None,
        ).items()})
    half = next(r for r in group["R"] if r["param"] == .5)
    res["rhalf"] = int(benefit(half))
    for field in ("margin", "estimated", "target_true", "target_pred", "gain"):
        res["half_"+field] = half[field]
    res["vhalf_only"] = int(res["Vhalf_half"] and not res["rhalf"])
    return res

def audit_scale(cases):
    """Post-hoc continuous benefits and same-vessel direction; no extra physics."""
    out = []
    for side in ("event", "N"):
        for group in LEVELS:
            batch = [c[group] for c in cases.values() if c[group]["original"][0]["side"] == side]
            for label in ("total", "seed0", "seed1", "300") if side == "event" else ("total", "seed0", "seed1"):
                sub = [a for a in batch if label in ("total", "seed"+a["original"][0]["seed"],
                                                     a["original"][0]["batch"])]
                def rad(a, u):
                    return next(r for r in a["R"] if r["param"] == u)
                def baseline(a):
                    return a["original"][0]
                pos = [a for a in sub if baseline(a)["gain"] > 1e-8]
                def ratio(a, z):
                    return z["gain"] / baseline(a)["gain"]
                common = [a for a in pos if rad(a, .5)["margin"] >= 0 and best(a["Vhalf"]) is not None]
                delta = [(best(a["Vhalf"])-rad(a, .5)["gain"])/baseline(a)["gain"] for a in common]
                crossing = [a for a in sub if rad(a, .5)["margin"] >= 0]
                false_dir = [a for a in crossing if baseline(a)["estimated"] > rad(a, .5)["estimated"]+1e-12]
                # Target is fixed to the true worst pipe of the original action, never used to decide.
                harmed = [a for a in crossing if baseline(a)["target_true"] < rad(a, .5)["target_true"]-1e-12]
                held = [a for a in pos if rad(a, .5)["margin"] >= 0]
                def best_ratio(a, arms):
                    return max([0.] + [z["gain"] for k in arms for z in a[k] if z["margin"] >= 0])/baseline(a)["gain"]
                up = [a for a in sub if baseline(a)["target_delta"] > 0]
                out.append(dict(side=side, group=group, panel=label, n=len(sub), positive=len(pos),
                       t15_alarm=sum(baseline(a)["estimated"] < 0 and baseline(a)["t"]=="15" for a in sub),
                       reversed_positive=sum(baseline(a)["estimated"] > rad(a,.5)["estimated"]+1e-12 for a in held),
                       added_predict_rise=sum(baseline(a)["target_pred"] >= baseline(a)["target_before"] for a in up),
                       half_safe=len(crossing), prefer_original=len(false_dir), target_harmed=len(harmed),
                       target_wrong=sum(baseline(a)["target_pred"] > rad(a,.5)["target_pred"]+1e-12 for a in harmed),
                       pos_half_safe=len(held), median_half=med(ratio(a,rad(a,.5)) for a in held),
                       near_half=sum(.49 <= ratio(a,rad(a,.5)) < .5 for a in held),
                       pos_625_safe=sum(rad(a,.625)["margin"]>=0 for a in pos),
                       median_625=med(ratio(a,rad(a,.625)) for a in pos if rad(a,.625)["margin"]>=0),
                       common=len(common), vh_over_half_median=med(delta), vh_over_half_point1=sum(x>.1 for x in delta),
                       shift_positive_only=sum(any(benefit(z) and z["param"]>0 for z in a["Vhalf"])
                           and not any(benefit(z) and z["param"]<0 for z in a["Vhalf"]) for a in sub),
                       shift_negative_only=sum(any(benefit(z) and z["param"]<0 for z in a["Vhalf"])
                           and not any(benefit(z) and z["param"]>0 for z in a["Vhalf"]) for a in sub),
                       R_med=med(best_ratio(a,["R"]) for a in pos),
                       all_med=med(best_ratio(a,ARMS) for a in pos),
                       R_or_Vhalf=sum(any(benefit(z) for k in ("R","Vhalf") for z in a[k]) for a in sub),
                       all_better=sum(best_ratio(a,ARMS) >= 1 for a in pos)))
    table("SCALE", out)


def analyze(cases):
    details = [detail(g[l]) for g in cases.values() for l in LEVELS]
    table("STATES", details)
    risks = [r for r in details if r["group"] == "first"]
    safe = {r["pair"]:r for r in details if r["group"] == "stable"}
    arms, cross, rankings, actions = [], [], [], []
    for side in ("event", "N"):
        base = [r for r in risks if r["side"] == side]
        assert len(base) == (150 if side == "event" else 30)
        panels = ["total","seed0","seed1"]
        if side == "event":
            panels.extend(["id_24","ood_42","42","150","300"])
        for panel in panels:
            f = [r for r in base if panel in ("total", "seed"+r["seed"], r["batch"])]
            s = [safe[r["pair"]] for r in f]
            n = len(f)
            basecols = dict(side=side, panel=panel, n=n)
            for arm in (*ARMS, "all"):
                def vals(field, rows=f):
                    return [r[arm+"_"+field] for r in rows]
                row = dict(**basecols, arm=arm, eligible=sum(v>0 for v in vals("valid")),
                           variants=sum(vals("valid")),
                           **{k:sum(vals(k)) for k in ("safe","joint","half","deep","ordered","top_safe","top_half")},
                           half_pos=sum(r[arm+"_half"] and r["gain"] > 1e-8 for r in f),
                           order_avg=mean([v for v in vals("ordered_fraction") if v is not None] or [0.]),
                           harm_any=sum(vals("harmed",s)), harm_top=n-sum(vals("top_safe",s)),
                           top_changed=sum(t != "original" for t in vals("top",s)),
                           lower=sum(v is not None and v < 0 for v in vals("best_u")),
                           higher=sum(v is not None and v > 0 for v in vals("best_u")))
                arms.append(row)
            cross.append(dict(**basecols, positive=sum(r["gain"] > 1e-8 for r in f),
                 **{word:sum((r["R_half"],r["V_half"]) == bits for r in f)
                    for word,bits in zip(("both","r_only","v_only","neither"), ((1,1),(1,0),(0,1),(0,0)))},
                 rhalf=sum(r["rhalf"] for r in f), vhalf_add=sum(r["vhalf_only"] for r in f),
                 vhalf_over_R=sum(r["Vhalf_half"] and not r["R_half"] for r in f),
                 q_only=sum(r["Q_half"] and not r["Qfix_half"] for r in f),
                 qfix_only=sum(r["Qfix_half"] and not r["Q_half"] for r in f),
                 missed=sum(not r["all_half"] for r in f),
                 own_increase=sum(r["target_delta"]>0 for r in f),
                 target_pred_nondecreasing=sum(r["target_pred"] >= r["target_before"] for r in f),
                 negative_target=sum(r["target_pred"]<0 for r in f),
                 active=sum(r["before"]<.02 for r in f), T15=sum(r["t"]=="15" for r in f),
                 same_graph=sum(a["graph"]==b["graph"] for a,b in zip(f,s)),
                 gap=med(abs(a["before"]-b["before"]) for a,b in zip(f,s)),
                 max_gap=max(abs(a["before"]-b["before"]) for a,b in zip(f,s)),
                 max_adj=max(abs(a["estimated"]-a["adjusted"]) for a in f)))
            for field in ("before","raw_pred","estimated","adjusted","raw_drop","actual_drop","tv"):
                def value(r):
                    if field == "actual_drop":
                        return r["estimated"]-r["before"]
                    if field == "raw_drop":
                        return r["raw_pred"]-r["before"]
                    if field == "tv":
                        return -r["tv"]
                    return r[field]
                test = field in ("raw_pred","estimated","adjusted")
                rankings.append(dict(**basecols, field=field,
                    alarm=sum(value(r)<0 for r in f) if test else None,
                    false_alarm=sum(value(r)<0 for r in s) if test else None,
                    pairs=sum(win(value(b),value(a)) for a,b in zip(f,s)),
                    failure=med(value(r) for r in f), safe=med(value(r) for r in s)))
            if panel != "total":
                continue
            for arm in ARMS:
                for p in sorted({z["param"] for r in f for z in cases[r["pair"]]["first"][arm]}):
                    def option(level):
                        return [z for r in f for z in cases[r["pair"]][level][arm] if z["param"]==p]
                    test, ctr = option("first"), option("stable")
                    actions.append(dict(side=side, arm=arm, param=p, valid=len(test),
                        safe=sum(z["margin"]>=0 for z in test), joint=sum(benefit(z,0) for z in test),
                        half=sum(benefit(z) for z in test), deep=sum(benefit(z,.9) for z in test),
                        median_move_ratio=med(z["tv"]/z["original_move"] for z in test),
                        ctrl_valid=len(ctr), ctrl_harm=sum(z["margin"]<0 for z in ctr),
                        ctrl_loss=sum(z["gain"]<=1e-8<z["original_gain"] for z in ctr)))
    for key, rows in [("ARMS",arms),("CROSS",cross),("RANK",rankings),("ACTIONS",actions)]:
        table(key, rows)
    audit_scale(cases)


if __name__ == "__main__":
    analyze(verified())
