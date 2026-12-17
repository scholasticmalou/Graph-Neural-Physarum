"""Replay U13 NN and U11 MD/BT on shared U15 linear inputs; no policy invocation."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.baselines.shared_tasks import INPUTS, U11, U11_INDEX, case, verified
from experiments.baselines.linear_metrics import (EPS, advantage, equal_first, power_lower_bound,
                                                  prefix, replay, tradeoff)
from src.determinism import sha256_file

BUNDLE = ROOT / "archive/genfp_shared_tasks_20261216"
REPORT = U11.parent / "report"
BUDGETS = (2, 4, 6, 8, 11, 16)
U15 = "8d5f8a86ccd156a305f36ea6e24da706fd279e79516f6b22d11618490515c265"
PATHS = "510711d0222e4f699d71e699c69edd711921e4e7a8b454368c2a09ec79a5ab9e"
BILLS = "7b8394f8bebcd06caf24a893e8e2479c183216e05197ea940dec55bacd6e1efb"


def write_csv(path, rows):
    fields = dict.fromkeys(k for r in rows for k in r)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def group(rows, *keys):
    out = defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in keys)].append(r)
    return out


def history():
    with gzip.open(verified(REPORT / "paths.csv.gz", PATHS), "rt") as f:
        for r in csv.DictReader(f):
            if r["packet"].startswith(("elec", "paired")):
                m = r["arm"]
                if m == "shared":
                    m += r["seed"]
                elif m not in ("MD", "BT") or r["seed"] != "0":
                    continue
                yield (m, r["case"], int(r["t"]) + 1), r


def tracks(fixture, ref, block, block_meta):
    for seed in (0, 1):
        d = fixture["truth"][seed]
        if d["source"] != block_meta[f"equal{seed}"]["reference"]:
            raise ValueError("Archived trajectory not in the signed U11 comparisons")
        yield f"shared{seed}", d["x"], torch.ones_like(d["ok"], dtype=torch.bool), d["j"], d["ok"]
    for arm in ("MD", "BT"):
        fields = (torch.from_numpy(ref[f"{block}/{arm}/{k}"]) for k in ("x", "take", "j", "ok"))
        yield arm, *fields


def check_previous(old, data, i, indices):
    for key in ("last", "best"):
        t = int(indices[key][i])
        if int(old[f"{key}_at"]) != t:
            raise ValueError(f"Different {key} selection: {old['case']}, {old['arm']}, {old['t']}")
        if bool(data["success"][t, i]) != (old[f"{key}_win"] == "True"):
            raise ValueError("Different delivery outcome")
    if int(indices["losses"][i]) != int(old["lost"]) or int(indices["rejected"][i]) != int(old["rejected"]):
        raise ValueError("Different accepted history")


def stop_rows(ids, method, data, old, lower):
    for budget, indices in prefix(data, BUDGETS):
        for i, meta in enumerate(ids):
            key = method, meta["case"], budget
            check_previous(old.pop(key), data, i, indices)
            for rule in ("best", "last"):
                t = int(indices[rule][i])
                r = dict(**meta, method=method, budget=budget, selection=rule, paid_at=t+1,
                         p0=data["p"][0,i], travel=indices["travel"][i],
                         rejected=indices["rejected"][i], losses=indices["losses"][i])
                for k in ("p", "cost", "ok", "success", "flow_tv", "share_eff", "net"):
                    r[k] = data[k][t,i].item()
                r["log_ratio"] = np.log(r["p"] / r["p0"])
                if lower is None:
                    r.update(u0=data["u"][0,i], u=data["u"][t,i],
                             delta_u=data["u"][t,i] - data["u"][0,i],
                             guard_ok=bool(data["guard_ok"][t,i]), excess=data["excess"][t,i])
                else:
                    r.update(lower=lower[i], gap_upper=r["p"]/lower[i]-1.)
                yield r


def paired_checks(ids, x, data, linear, method):
    by_graph = group([dict(slot=i, **v) for i, v in enumerate(ids)], "graph")
    pairs = []
    for records in by_graph.values():
        slots = {r["weight"]:r["slot"] for r in records}
        pairs.append((slots[1.], slots[0.]))
    p, u, q, v, mass, valid = equal_first(linear, x[1], pairs)
    for k, (i, j) in enumerate(pairs):
        a, b = advantage(p[k].item(), u[k].item(), q[k].item(), v[k].item(), data["p"][0,i])
        yield dict(graph=ids[i]["graph"], task=ids[i]["task"], nodes=ids[i]["nodes"],
                   method=method, mass=mass[k].item(), power_adv=a, source_adv=b,
                   ok=valid[k].item(), own=bool(valid[k] and min(a,b) > EPS))


def comparisons(rows):
    pairs = []
    functions = [r for r in rows if r["weight"] is not None]
    context = ("method", "graph", "nodes", "budget", "selection")
    for key, block in group(functions, *context, "task").items():
        pairs.append(dict(zip((*context, "task"), key), **tradeoff(block)))
    for block in group(functions, *context, "weight").values():
        guard, plain = sorted(block, key=lambda r:r["task"])
        if guard["guard_ok"] != guard["ok"] or not plain["ok"]:
            raise ValueError("Wrong guard mask")
        guard["plain_violation"] = not plain["guard_ok"]
        guard["guard_delta"] = guard["cost"] - plain["cost"] if guard["ok"] else None
    return pairs


def check_twin(plain, guarded):
    # The physical configuration is identical. Only the validity mask may change.
    def collect(d):
        return {k: v for k,v in d.items() if k != "service"}
    torch.testing.assert_close(plain["initial"], guarded["initial"], rtol=0, atol=0)
    x, y = plain["inputs"], guarded["inputs"]
    torch.testing.assert_close(collect(x), collect(y), rtol=0, atol=0)
    if x["service"]["mask"].any() or not (y["service"]["mask"].sum(1) == 1).all():
        raise ValueError("Expected guard-off and single-guard tasks")


def run(inputs):
    manifest = json.loads(verified(BUNDLE / "manifest.json", U15).read_bytes())
    jobs = torch.load(verified(BUNDLE / "public/tasks.pt", manifest["public"]),
                      weights_only=True, map_location="cpu")
    with verified(BUNDLE / "cases.csv", manifest["cases"]).open() as f:
        meta = {}
        for r in csv.DictReader(f):
            if r["kind"] not in ("paired", "elec"):
                continue
            r = dict(r, nodes=int(r["nodes"]), weight=float(r["weight"]) if r["weight"] else None)
            meta[r["case"]] = r
    src = json.loads(verified(inputs / "index.json", INPUTS).read_bytes())["files"]
    control = json.loads(verified(U11 / "complete.json", U11_INDEX).read_bytes())["files"]
    old, rows, equal = dict(history()), [], []
    maxerror = 0.
    for name, packet in jobs.items():
        kind = packet["kind"]
        if kind not in ("paired", "elec"):
            continue
        saved = torch.load(verified(inputs / (name+".pt"), src[name]),
                           map_location="cpu", weights_only=True)
        info = json.loads(verified(U11 / (name+".json"), control[name]).read_bytes())
        with np.load(verified(U11 / (name+".npz"), info["data"])) as ref:
            for b, sample in packet["blocks"].items():
                linear, task = case(kind, b, sample)
                ids = [meta[f"{name}/{b}/{i}"] for i in range(len(linear.initial))]
                spec = info["blocks"][b]
                if [v["graph"] for v in ids] != [f"{kind}:{g}" for g in spec["keys"]]:
                    raise ValueError("Mismatched base graph keys")
                guard, lower = None, None
                if kind == "paired":
                    off, on = (jobs[name[:-1]+s]["blocks"][b] for s in ("0","1"))
                    check_twin(off, on)
                    guard = case(kind, b, on)[0].service
                    if task.power_weight.tolist() != [v["weight"] for v in ids]:
                        raise ValueError("Mismatched functional weights")
                else:
                    lower = power_lower_bound(linear).numpy()
                for method,x,take,cost,ok in tracks(saved["blocks"][b],ref,b,spec):
                    data = replay(linear, task, x, take, guard)
                    np.testing.assert_allclose(data["cost"], cost.numpy(), atol=1.e-10, rtol=1.e-9)
                    np.testing.assert_array_equal(data["ok"], ok.numpy())
                    maxerror = max(maxerror, np.abs(data["cost"] - cost.numpy()).max())
                    if lower is not None:
                        if not ((lower > 0).all() and (data["p"] >= lower - 1.e-10).all()):
                            raise ValueError("Invalid physical lower bound")
                    else:
                        equal.extend(paired_checks(ids, x, data, linear, method))
                    rows.extend(stop_rows(ids, method, data, old, lower))
    if old or len(rows) != 768*4*6*2 or len(equal) != 128*4:
        raise ValueError("Missing rows or prefixes")
    return rows, comparisons(rows), equal, maxerror

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path, help="private signed U13 replay inputs")
    p.add_argument("out", type=Path, help="new report directory")
    args = p.parse_args()
    torch.set_num_threads(1)
    rows, pairs, equal, maxerror = run(args.inputs)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / "designs.csv.gz", rows)
    write_csv(out / "endpoints.csv.gz", pairs)
    write_csv(out / "first_equal.csv", equal)
    with verified(REPORT / "ledger.csv", BILLS).open() as f:
        bills = [r for r in csv.DictReader(f) if r["packet"].startswith(("paired", "elec"))
                 and r["arm"] in ("shared", "MD", "BT")]
    write_csv(out / "bills.csv", bills)
    frames = sum(int(float(r["solves"])) * int(r["number"]) for r in bills)
    if frames != 49152:
        raise ValueError("Incorrect solution accounting")
    audit = dict(torch=str(torch.__version__), numpy=np.__version__,
                 source=dict(bundle=U15, candidates=INPUTS, reference=U11_INDEX, prefixes=PATHS, ledger=BILLS),
                 replay=frames, prefix_checks=len(rows)//2, first_equal_solves=len(equal)*2,
                 bound_solves=2*128, max_abs_error=float(maxerror),
                 files={f.name:sha256_file(f) for f in sorted(out.iterdir())},
                 code={f:sha256_file(Path(__file__).with_name(f)) for f in ("linear_metrics.py", "score_linear.py")})
    (out/"audit.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf8")
    print("PASS", frames, "equilibria;", len(rows)//2, "prefixes; max error", maxerror)


if __name__ == "__main__":
    main()
