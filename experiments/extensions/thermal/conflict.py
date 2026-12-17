"""T1-C: preregistered conflict witnesses on the S development subset, no training."""
import csv
from dataclasses import replace
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import scipy

HERE = Path(__file__).resolve().parent
BASE = Path(os.environ["GENFP_THERMAL_T1"])
sys.path.insert(0, str(BASE/"experiments/extensions/thermal"))
from panel import encode, generate, independent, material_mirror_step, sha, torch, ThermalSystem, SERVICE_TOL

STEM = "GENFP_THERMAL_CONFLICT_2026-12-16"
OUTPUT = HERE/"report"
MANIFEST = BASE/"output/input_manifest.csv"
DIGEST = "5c369dc70f1b256c81721e2bc6ffe5ccc8c9886cb9322681eae14a308648811a"
TV = .05
ANGLES = 128


def table(label, records):
    path = OUTPUT/f"{STEM}_{label}.csv"
    with path.open("x", encoding="utf8", newline="") as handle:
        cols = dict.fromkeys(k for d in records for k in d)
        out = csv.DictWriter(handle, fieldnames=cols, lineterminator="\n")
        out.writeheader()
        out.writerows(records)
    return sha(path.read_bytes())


def source():
    assert __debug__ and sha(MANIFEST.read_bytes()) == DIGEST
    meta = json.loads((BASE/"output/complete.json").read_text())
    for path, h in meta["source"].items():
        assert sha((BASE/path).read_bytes()) == h
    return dict(code=sha(Path(__file__).read_bytes()), protocol=sha((HERE/(STEM+".md")).read_bytes()),
                manifest=DIGEST, origin=meta["source"], torch=str(torch.__version__),
                numpy=np.__version__, python=platform.python_version(), scipy=scipy.__version__)


def inputs():
    with MANIFEST.open() as fh:
        dev = [v for v in csv.DictReader(fh) if v["split"] == "dev"]
    assert len(dev) == 96 and len(set(d["graph_id"] for d in dev)) == 24
    for row in dev:
        wl, cond, data, net = next(z for z in generate(int(row["seed"]), int(row["n"]))
                                  if z[1] == row["condition_id"])
        assert wl == row["wl"] and sha(encode(data)) == row["sha256"]
        yield row, net


def location(row, net):
    weak = net.heat.index(6.)
    selected = []
    for (i, j), length in zip(net.edges, net.lengths, strict=True):
        if weak in (i, j):
            other = i+j-weak
            if net.fixed[other] == 0 and net.heat[other] == 0:
                selected.append((float(length), other))
    length, node = min(selected, default=(None, None))
    return dict(graph=row["graph_id"], n=int(row["n"]), weak=weak, node=node,
                candidates=len(selected), length=length, limit=305.)


def freeze():
    src = source()
    by_graph = {}
    for row, net in inputs():
        d = location(row, net)
        assert d == by_graph.setdefault(d["graph"], d)
    OUTPUT.mkdir()
    h = table("LOCATIONS", list(by_graph.values()))
    lock = dict(source=src, locations=h)
    (OUTPUT/"frozen.json").write_bytes(encode(lock))
    print("Frozen before response:", len(by_graph), "graphs", h, flush=True)


def supports(x, grad):
    # Both sign budgets are exhausted on disjoint supports, in decreasing/increasing order.
    centered = grad - grad.mean(0)
    normalized = centered / torch.linalg.vector_norm(centered, dim=0)
    assert torch.isfinite(normalized).all()
    seen = set()
    for k in range(ANGLES):
        angle = k*2*np.pi/ANGLES
        score = normalized @ x.new_tensor([-np.cos(angle), np.sin(angle)])
        idx = torch.argsort(score, descending=True, stable=True)
        def allocate(order, width):
            cap = width*x[order]
            amount = torch.minimum(cap, (TV-(cap.cumsum(0)-cap)).clamp_min(0.))
            return torch.zeros_like(x).scatter_(0, order, amount)
        plus, minus = allocate(idx, 2.), allocate(idx.flip(0), .8)
        assert not (plus*minus).any()
        y = x+plus-minus
        assert abs(float((y-x).abs().sum()*.5)-TV) < 1e-12 and abs(y.sum()-1) < 1e-12
        key = tuple(y.numpy().round(14))
        if key not in seen:
            seen.add(key)
            yield k, y


def linearization(sysg, net, x, state, node):
    g = net.budget*x/sysg.chart.lengths[0].square()
    jac = sysg.jacobian(state.temperature, g)
    unit = torch.zeros_like(sysg.heat)
    unit[node] = 1.
    w = torch.stack([sysg.heat/sysg.heat.sum(), unit], 1)
    potentials = torch.linalg.solve(jac.T, w[sysg.free])
    return -(net.budget/sysg.chart.lengths[0].square()*(sysg.A @ state.temperature))[:, None]*(sysg.af @ potentials)


def row_state(sysg, x, y, initial, state, grad, node, k):
    t = state.temperature
    excess = (t-sysg.limit).masked_fill(~sysg.free, -torch.inf)
    others = excess.clone()
    others[node] = -torch.inf
    pred = (y-x) @ grad
    reaction = (sysg.A.T @ state.conduction)[~sysg.free].sum()
    err = abs(float(reaction+sysg.heat.sum()-state.radiation[sysg.free].sum()))
    assert err < len(t)*1e-9 and abs(float(y.sum())-1) < 1e-12
    return dict(direction=k, tv=float((y-x).abs().sum()/2), ok=int(state.ok), J=float(state.mean_rise),
                gain=float(initial.mean_rise-state.mean_rise), temp=float(t[node]), gap=float(excess[node]),
                max_other=float(others.max()), over=int((excess > SERVICE_TOL).sum()),
                peak=float(t[sysg.free].max()), predicted_gain=-float(pred[0]),
                predicted_temp=float(initial.temperature[node]+pred[1]), energy_W=err,
                residual_W=float(state.residual.abs().max()), iterations=state.iterations, trials=state.trials)


def witnesses(first, choices):
    if not first["ok"]:
        return [], [], []
    harms = [r for r in choices if r["gain"] >= .01 and r["gap"] > SERVICE_TOL and r["max_other"] <= SERVICE_TOL]
    safe = [r for r in choices if r["gain"] >= .01 and r["ok"]]
    pairs = []
    for a in harms:
        for b in safe:
            if b["gain"] < .9*a["gain"]:
                continue
            cost = abs(b["J"]-a["J"])
            robust = min(a["gap"], -b["gap"]) >= .01
            near = cost <= .10
            key = (not (near and robust), -min(a["gain"], b["gain"]), cost, a["direction"], b["direction"])
            pairs.append((key, a, b, near, robust))
    return harms, safe, sorted(pairs, key=lambda item: item[0])


def thermal_case(meta, net, history):
    node = meta["node"]
    start = perf_counter()
    sysg = ThermalSystem(net)
    x = torch.tensor(net.lengths, dtype=torch.float64)/net.budget
    first = sysg.solve(x)
    grad = linearization(sysg, net, x, first, node)
    mirror = material_mirror_step(sysg.chart, x[None], -grad[:, 0][None], eta=.02).shares[0]
    ys = [(-2, x), (-1, mirror), *list(supports(x, grad))]
    rows, fields = [], []
    for k, y in ys:
        st = first if k == -2 else sysg.solve(y)
        rows.append(row_state(sysg, x, y, first, st, grad, node, k))
        fields.append((y, st.temperature, st.conduction, st.radiation))
    base, mirror_step, pure = rows[:3]
    assert pure["direction"] == 0
    prior = history[meta["load"], meta["graph"], meta["condition"]]
    for name, val in (("rise_K", base["J"]), ("gain_K", mirror_step["gain"]), ("moved_tv", mirror_step["tv"])):
        assert abs(float(prior[name])-val) < 1e-9
    harm, safe, pairs = witnesses(base, rows[2:])
    eq = dict(**meta, eligible=base["ok"], initial_J=base["J"], initial_temp=base["temp"],
              initial_peak=base["peak"], initial_other=base["max_other"], trials=len(rows)-2,
              harm=len(harm), safe=len(safe), pairs=len(pairs), paired=int(bool(pairs)),
              near=int(any(p[3] for p in pairs)), robust=int(any(p[4] for p in pairs)),
              both=int(any(p[3] and p[4] for p in pairs)), pure_risk=int(pure in harm),
              pure_alt=int(any(p[1] == pure for p in pairs)),
              pure_gain=pure["gain"], pure_temp=pure["temp"], mirror_gain=mirror_step["gain"],
              mirror_risk=int(base["ok"] and mirror_step["gain"] > 0 and mirror_step["gap"] > SERVICE_TOL
                              and mirror_step["max_other"] <= SERVICE_TOL))
    pos = {r["direction"]: j for j, r in enumerate(rows)}
    checks = [0]
    if pairs:
        _, a, b, _, _ = pairs[0]
        checks.extend((pos[a["direction"]], pos[b["direction"]]))
        eq.update(harm_k=a["direction"], safe_k=b["direction"], harm_gain=a["gain"], safe_gain=b["gain"],
                  retain=b["gain"]/a["gain"], harm_temp=a["temp"], safe_temp=b["temp"],
                  harm_temp_hat=a["predicted_temp"], safe_temp_hat=b["predicted_temp"],
                  harm_gain_hat=a["predicted_gain"], safe_gain_hat=b["predicted_gain"],
                  max_other=max(a["max_other"], b["max_other"]))
    ys, ts, flux, rad = [torch.stack(seq).numpy() for seq in zip(*fields, strict=True)]
    # Finite differences and independent per-edge balances do not use the model derivative.
    du = ys[2]-ys[0]
    du /= np.linalg.norm(du)
    def diff(sign):
        y = ys[0]+sign*1e-6*du
        sysg.chart.require_feasible(torch.tensor(y[None]))
        return independent(net, y)
    fd = (diff(1)-diff(-1))/(2e-6)
    exact = du @ grad.numpy()
    delta = np.abs(exact-[fd @ np.array(net.heat)/sum(net.heat), fd[node]])
    fd_error = float(np.max(delta/np.maximum(1., np.abs(exact))))
    independent_error = max(float(np.max(abs(independent(net, ys[j])-ts[j]))) for j in checks)
    assert independent_error < 1e-7 and fd_error <= 2e-5, (meta, independent_error, fd_error)
    path = HERE/"fields"/(meta["name"]+".npz")
    np.savez_compressed(path, share=ys, temperature=ts, flow=flux, radiation=rad, grad=grad.numpy(),
                        direction=np.array(list(pos)), edges=np.array(net.edges))
    eq.update(newton=sum(r["iterations"] for r in rows), solves=len(rows), independent=len(checks)+2,
              energy_max=max(r["energy_W"] for r in rows), residual_max=max(r["residual_W"] for r in rows),
              fd=fd_error, ref=independent_error, seconds=perf_counter()-start, raw=sha(path.read_bytes()))
    return eq, [dict(name=meta["name"], **r) for r in rows]


def simulate():
    frozen = json.loads((OUTPUT/"frozen.json").read_text())
    assert frozen["source"] == source()
    index = OUTPUT/f"{STEM}_LOCATIONS.csv"
    assert sha(index.read_bytes()) == frozen["locations"]
    with index.open() as f:
        records = {d["graph"]: d for d in csv.DictReader(f)}
    history = {}
    for load, key in ((36, "output/dev.csv"), (72, "stress/dev72.csv")):
        with (BASE/key).open() as f:
            for r in csv.DictReader(f):
                history[load, r["graph_id"], r["condition_id"]] = r
    assert len(history) == 192
    dest = HERE/"fields"
    dest.mkdir(exist_ok=True)
    cases, actions = [], []
    for row, net in inputs():
        loc = location(row, net)
        graph, cond = row["graph_id"], row["condition_id"]
        assert all(str(v if v is not None else "") == records[graph][k] for k, v in loc.items())
        if loc["node"] is None:
            continue
        limit = list(net.limit)
        limit[loc["node"]] = loc["limit"]
        for load in (36, 72):
            n = replace(net, heat=tuple(q*(load/36) for q in net.heat), limit=tuple(limit))
            assert not n.heat[loc["node"]] and not n.fixed[loc["node"]]
            meta = dict(**loc, name=f"{graph}_{cond}_{load}", condition=cond, load=load, seed=row["seed"],
                        original=row["sha256"], area=n.area[loc["node"]])
            result, choices = thermal_case(meta, n, history)
            actions.extend(choices)
            cases.append(result)
        if len(cases) % 48 == 0:
            print(len(cases), "completed", flush=True)
    assert len(cases) == 8*sum(r["node"] != "" for r in records.values())
    assert len(actions) == sum(c["solves"] for c in cases)
    return cases, actions


def swap_cases(cases):
    swap = []
    index = {c["name"]: c for c in cases}
    systems = {(r["graph_id"], c): net for r, net in inputs() for c in [r["condition_id"]]}
    for c in cases:
        if not c["paired"]:
            continue
        graph, load = c["graph"], c["load"]
        cond = c["condition"][:-1]+str(1-int(c["condition"][-1]))
        matched = index[f"{graph}_{cond}_{load}"]
        net = systems[graph, cond]
        limit = list(net.limit)
        limit[c["node"]] = 305.
        sysg = ThermalSystem(replace(net, heat=tuple(q*(load/36) for q in net.heat), limit=tuple(limit)))
        with np.load(HERE/"fields"/(c["name"]+".npz")) as packet:
            for kind in ("harm", "safe"):
                idx = np.nonzero(packet["direction"] == c[kind+"_k"])[0].item()
                y = torch.from_numpy(packet["share"][idx])
                st = sysg.solve(y)
                temp = float(st.temperature[c["node"]])
                balance = (sysg.A.T @ st.conduction)[~sysg.free].sum()+sysg.heat.sum()-st.radiation[sysg.free].sum()
                assert abs(balance) < len(net.heat)*1e-9
                swap.append(dict(name=c["name"], graph=graph, load=load, side=kind,
                                 destination=matched["name"], eligible=matched["eligible"],
                                 origin_temp=c[kind+"_temp"], origin_gain=c[kind+"_gain"], temp=temp,
                                 ok=int(st.ok), gain=matched["initial_J"]-float(st.mean_rise),
                                 exceeds=int(temp > 305.+SERVICE_TOL), iterations=st.iterations,
                                 residual=float(st.residual.abs().max()), energy=abs(float(balance))))
                prefix = HERE/"fields"/f"swap_{c['name']}_{kind}.npz"
                np.savez_compressed(prefix, share=y.numpy(), temperature=st.temperature.numpy(),
                                    flow=st.conduction.numpy(), radiation=st.radiation.numpy())
                swap[-1]["raw"] = sha(prefix.read_bytes())
    return swap


def run():
    clock = perf_counter()
    assert not (OUTPUT/"complete.json").exists()
    cases, actions = simulate()
    swap = swap_cases(cases)
    aggregates = []
    for load in (36, 72):
        for split in ("all", "R295", "R310"):
            group = [r for r in cases if r["load"] == load and
                     (split == "all" or r["condition"].startswith(split))]
            agg = dict(load=load, split=split, cases=len(group), graphs=len({r["graph"] for r in group}),
                       eligible_graphs=len({r["graph"] for r in group if r["eligible"]}),
                       harmed=sum(r["harm"] > 0 for r in group),
                       paired_graphs=len({r["graph"] for r in group if r["paired"]}))
            for name in ("eligible", "paired", "near", "robust", "both", "pure_risk", "pure_alt",
                         "mirror_risk", "solves", "newton", "independent"):
                agg[name] = sum(int(r[name]) for r in group)
            aggregates.append(agg)
            print(agg, flush=True)
    evidence = dict(CASES=cases, CANDIDATES=actions, SUMMARY=aggregates)
    if swap:
        evidence["SWAPS"] = swap
    hashes = {k: table(k, records) for k, records in evidence.items()}
    seal = dict(lock=sha((OUTPUT/"frozen.json").read_bytes()), tables=hashes, swap_solves=len(swap),
                swap_newton=sum(r["iterations"] for r in swap), tangent_columns=2*len(cases),
                cases=len(cases), wall=perf_counter()-clock)
    (OUTPUT/"complete.json").write_bytes(encode(seal))
    print("PASS", sha(encode(seal)))


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert len(sys.argv) == 2 and sys.argv[1] in ("freeze", "run")
    freeze() if sys.argv[1] == "freeze" else run()
