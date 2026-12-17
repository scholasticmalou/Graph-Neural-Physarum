"""X21: matched one-step interventions on frozen X20 states. Run beside, not in, X20."""
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields, replace
from pathlib import Path
from time import perf_counter

from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, os.environ["GENFP_X20"])
from p2_x20_eval import OUT, FULL, contract, prev, read, sha, ops, torch, np, old, load, state
from p2_x20_model import control, save

SPEC = ROOT / "GENFP_MICRO_ACTION_WITNESS_2026-12-15.md"
CUTS = ROOT / "GENFP_MICRO_DIRECT_ADOPTION_2026-12-15_CUTS.csv"
DEST = ROOT / "replay"
RADIUS = (.875, .75, .625, .5, .375, .25, .125, .0625)
QUOTA = (-1., -.75, -.5, -.25, .25, .5, .75, 1.)
TAGS = [(tag, side, seed) for tag in prev.TAGS for side in
        (("event", "N") if tag == 300 else ("event",)) for seed in (0, 1)]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def pin(file, expected):
    check(sha(file) == expected, f"fingerprint changed: {file}")


def lock():
    check(__debug__, "checks must be enabled")
    pin(SPEC, "7f437811780252f2c02e150e7e9cc65674ae176455984d22f151524467cbf22c")
    pin(CUTS, "17f1dfca7de71c14286a146dad35dd0907f6c4d36d0d3126f9e1f54b1edc21f6")
    release = OUT / "complete.json"
    pin(release, "a3a19dd493684a1d92c250528340d424e6a95112ae2e619bb1d47148c30761ac")
    check(contract() == read(release)["lock"], "parent binding")
    return dict(source=sha(Path(__file__)), cuts=sha(CUTS), spec=sha(SPEC), parent=sha(release))


def select_rows(tag, side, seed):
    with CUTS.open(encoding="utf-8-sig", newline="") as fp:
        pool = [r for r in csv.DictReader(fp) if
                (r["batch"], r["side"], int(r["seed"])) == (str(tag), side, seed)]
    risk, stable = ([r for r in pool if r["group"] == k] for k in ("first", "stable"))
    def values(rows, key):
        return np.array([float(r[key]) for r in rows])
    gap = np.abs(np.arcsinh(values(risk, "before")[:, None] / .02) -
                 np.arcsinh(values(stable, "before") / .02))
    cost = gap + 1e-6 * np.abs(values(risk, "t")[:, None] - values(stable, "t"))
    i, j = linear_sum_assignment(cost)
    check(len(i) == len(risk) == len(set(j)), "incomplete matching")
    return [dict(r, pair=f"{tag}_{side}_{seed}_{a}", distance=gap[a, b])
            for a, b in zip(i, j) for r in (risk[a], stable[b])]


def identity(record, graph, occluded, is_first, stable):
    check((record["graph"], record["occluded"]) == (graph, occluded), "graph or event mismatch")
    check(is_first if record["group"] == "first" else stable, "wrong transition")


def at_volume(volume, plan):
    valid = (plan > 0) & (volume <= plan)
    return valid, volume / torch.where(valid, plan, torch.ones_like(plan))


def witness(worst, gain, original):
    return (worst >= 0) & (gain > 1e-8) & (gain >= .5 * max(original, 0.))


def tests():
    fake = dict(graph="g", occluded="3", group="first")
    for fn, args in [(pin, (CUTS, "0" * 64)), (identity, (fake, "g", "2", True, False)),
                     (identity, (fake, "g", "3", False, True))]:
        try:
            fn(*args)
        except ValueError:
            continue
        raise AssertionError("accepted invalid binding")
    assert not witness(min(.1, -.001), .2, .1)
    assert not witness(.2, 0., .0) and not witness(.2, .049, .1)
    assert witness(0., .05, .1)
    ok, rate = at_volume(torch.tensor([1., 1., 1.]), torch.tensor([0., .9, 2.]))
    assert ok.tolist() == [False, False, True] and rate[2] == .5
    s = torch.tensor([[.1, .9]], dtype=torch.float64)
    f = s.flip(1)
    x = (s + f) / 2
    y = old.settle(s, f, s * 0, s.new_tensor([.5]))
    assert ops.tv(x, y) < 1e-14 and ops.tv(s, y) > .39


def subset(g, indices):
    return replace(g, **{f.name: getattr(g, f.name)[indices] for f in fields(g)
                         if torch.is_tensor(getattr(g, f.name))})


def bind(tag, side, seed, records, model):
    key = f"direct{seed}_" + (side if tag == 300 else "small")
    job = OUT / (key + ".json")
    pin(job, read(OUT / "complete.json")["jobs"][key])
    spec = read(job)
    pin(job.with_suffix(".npz"), spec["hash"])
    check(spec["weight"] == state(model.state_dict()), "wrong seed")
    block = f"{tag}_{side}"
    field = spec["fields"][block]
    raw = FULL / f"{key}_{block}.npz"
    pin(raw, field["raw"])
    with ops.count() as setup:
        graphs, info = prev.get_graphs(tag)
    g, _, occ = graphs[side]
    check(info["keys"] == field["history"] and
          (side != "event" or info["events"] == field["events"]), "wrong graph order")
    steps = np.array([int(r["t"]) - 1 for r in records])
    indices = np.array([int(r["j"]) for r in records])
    with np.load(raw) as z:
        ok = z["ok"]
        exit_mask = ok[:-1] & ~ok[1:]
        first = exit_mask & (exit_mask.cumsum(0) == 1)
        assert first.sum() == len(records) // 2
        for t, j, rec in zip(steps, indices, records):
            ev = info["events"][j] if side == "event" else None
            graph = info["keys"][ev["graph_idx"] if ev else j]
            identity(rec, graph, str(ev["occluded_edge"]) if ev else "",
                     first[t, j], ok[t, j] and ok[t+1, j])
        names = "x P Q G power source full raw features error theta alpha proposal move pred preview"
        d = {k: torch.from_numpy(z[k][steps, indices]) for k in names.split()}
        for k in ("x", "Q", "P", "power", "G"):
            d["next_" + k] = torch.from_numpy(z[k][steps + 1, indices])
    j = torch.from_numpy(indices)
    return subset(g, j), None if occ is None else occ[j], d, dict(raw=field["raw"], setup=dict(setup))


def margins(flow, q):
    return ((q.abs() - flow.min + 1e-6) / flow.scale).masked_fill(~flow.cap, torch.inf)


def close(a, b, tol=2e-10):
    torch.testing.assert_close(a, b, atol=tol, rtol=tol)


def packet(records, d, g, flow):
    before = margins(flow, d["Q"]).amin(1)
    after = margins(flow, d["next_Q"])
    worst = after.argmin(1, keepdim=True)
    for k, z in (("before", before), ("after", after.amin(1)), ("move", d["move"]),
                 ("theta", d["theta"]), ("alpha", d["alpha"]),
                 ("change", d["next_power"] / d["power"] - 1)):
        close(z, z.new_tensor([float(r[k]) for r in records]))
    assert (before >= 0).all() and (d["move"] > 0).all()
    assert torch.equal(flow.cap, g.capillary_mask & g.edge_mask)
    d["dP"] = flow.drop(d["P"])
    close((d["Q"] * d["dP"]).sum(1) * ops.POWER, d["power"])
    return worst

@torch.no_grad()
def replay(task):
    torch.set_num_threads(1)
    tag, side, seed = task
    name = f"{tag}_{side}_{seed}"
    signature = lock()
    dest = DEST / (name + ".csv")
    receipt = dest.with_suffix(".json")
    if receipt.is_file():
        meta = read(receipt)
        check(meta["lock"] == signature, "stale run")
        pin(dest, meta["csv"])
        return meta
    start = perf_counter()
    records = select_rows(*task)
    model = load(seed)
    weight = state(model.state_dict())
    head = model.fixed["step"]
    g, occ, d, source = bind(*task, records, model)
    flow, co = ops.Flow(g), g.coordinates()
    worst = packet(records, d, g, flow)
    x, s, f, score = (d[k] for k in ("x", "source", "full", "raw"))
    theta, alpha, vol = d["theta"], d["alpha"], d["move"]
    margin = (d["Q"].abs() - flow.min + 1e-6) / flow.scale
    result = []
    n_preview = 0
    check_time = solve_time = 0.
    unavailable = dict(V=0, Vhalf=0)
    err = dict(power=0., mass=0., move=0., x=0., preview=0.)

    def preview(y):
        nonlocal n_preview, check_time
        tic = perf_counter()
        q = old.parent.realized_preview(flow, g, co, x, y, d)
        n_preview += len(records)
        check_time += perf_counter() - tic
        return q

    def propose(z):
        p = old.settle(s, f, score, z)
        co.require_feasible(p)
        err["mass"] = max(err["mass"], ops.check_mass(p, s, f, z)["err"].max().item())
        raw = preview(p)
        features, _, predicted = old.features(g, flow, d, x, p, raw, d, margin)
        a = head(control(features, "ratio10")).squeeze(-1).sigmoid()
        assert (a > 0).all() and (a <= 1).all()
        return p, a, predicted, raw

    def measure(arm, param, z, proposal, rate, raw_pred, valid=None, target=None):
        nonlocal solve_time
        if valid is None:
            valid = torch.ones_like(z, dtype=torch.bool)
        else:
            unavailable[arm] += int((~valid).sum())
        if not valid.any():
            return
        # Exclude unreachable directions before forming an execution or charging a solve.
        rate = rate.masked_fill(~valid, 0.)
        assert ((rate >= 0) & (rate <= 1)).all()
        y = x + rate[:, None] * (proposal - x)
        co.require_feasible(y)
        moved = ops.tv(y, x)
        close(moved, rate * ops.tv(proposal, x), 2e-12)
        if target is not None:
            delta = (moved[valid] - target[valid]).abs().max().item()
            err["move"] = max(err["move"], delta)
            assert delta < 2e-12
        estimated = preview(y)
        predicted = margins(flow, estimated)
        ids = torch.where(valid)[0]
        graph = subset(g, ids)
        mask = None if occ is None else occ[ids]
        tic = perf_counter()
        actual = ops.solved(graph, graph.coordinates(), mask, y[ids])
        solve_time += perf_counter() - tic
        fg = ops.Flow(graph)
        truth = margins(fg, actual["Q"])
        p = actual["dissipation"] * ops.POWER
        assert torch.equal(truth.amin(1) >= 0, actual["cap_feasible"])
        assert torch.isfinite(p).all() and (p > 0).all()
        close(actual["Q"], actual["G"] * fg.drop(actual["P"]))
        close((actual["Q"] * fg.drop(actual["P"])).sum(1) * ops.POWER, p)
        # Rebuild candidate conductance without using the re-solved pressure or flow.
        diam = co.to_native(y)[ids]
        if mask is not None:
            diam = torch.where(mask & graph.edge_mask, (.05 * diam).clamp_min(1.5), diam)
        conduct = ops.physics.conductance_nl_min_mmhg(
            diam, graph.lengths, graph.hematocrit, graph.edge_mask, in_vivo=graph.in_vivo)[0]
        close(actual["G"], conduct)
        pulse = (conduct - d["G"][ids]) * d["dP"][ids]
        alt = d["Q"][ids] + fg.response(d["G"][ids], pulse)
        if occ is None:
            close(estimated[ids], alt)
        cut = worst[ids]
        pick = lambda v: v.gather(1, cut).squeeze(1)
        gain = 1 - p / d["power"][ids]
        if arm == "original":
            assert valid.all()
            close(y, d["next_x"], 2e-12)
            close(p, d["next_power"])
            for k in ("P", "G", "Q"):
                close(actual[k], d["next_" + k])
            err["x"] = (y - d["next_x"]).abs().max().item()
            err["power"] = (p / d["next_power"] - 1).abs().max().item()
            for i, r in enumerate(records):
                assert (r["group"] == "first") == (truth[i].min().item() < 0)
                if r["forecast"]:
                    error = abs(predicted[i].min().item() - float(r["forecast"]))
                    err["preview"] = max(err["preview"], error)
                    assert error < 1e-8
                else:
                    assert int(r["t"]) == 15
        metrics = dict(quota=z[ids], rate=rate[ids], tv=moved[ids], raw_pred=raw_pred[ids],
                       estimated=predicted[ids].amin(1), adjusted=margins(fg, alt).amin(1),
                       margin=truth.amin(1), gain=gain, power=p, n_bad=(truth < 0).sum(1),
                       target=cut[:, 0], target_before=pick(margin[ids]),
                       target_pred=pick(predicted[ids]), target_true=pick(truth),
                       target_delta=pick(y[ids] - x[ids]),
                       turnover=ops.tv(y[ids], d["next_x"][ids]))
        assert all(torch.isfinite(v).all() for v in metrics.values())
        for k, i in enumerate(ids.tolist()):
            r = records[i]
            result.append(dict(**{key: r[key] for key in
                                ("pair", "group", "batch", "side", "seed", "graph", "j",
                                 "occluded", "t", "distance", "before")},
                               arm=arm, param=param, original_gain=-float(r["change"]),
                               original_move=float(vol[i]), **{key: v[k].item() for key, v in metrics.items()},
                               half=int(witness(float(metrics["margin"][k]), float(gain[k]), -float(r["change"])))))

    with ops.count() as count:
        p0, a0, pred0, raw0 = propose(theta)
        for k, y in (("proposal", p0), ("alpha", a0), ("pred", pred0), ("preview", raw0)):
            close(y, d[k])
        measure("original", 0, theta, p0, a0, pred0, target=vol)
        for fraction in RADIUS:
            measure("R", fraction, theta, p0, fraction * a0, pred0, target=fraction * vol)
        for u in QUOTA:
            z = theta + abs(u) * (float(u > 0) - theta)
            prop, rate, pred, _ = propose(z)
            if abs(u) == 1.:
                close(prop, s if u < 0 else f, 1e-12)
            measure("Q", u, z, prop, rate, pred)
            measure("Qfix", u, z, prop, alpha, pred)
            for arm, target in (("V", vol), ("Vhalf", .5 * vol)):
                valid, scale = at_volume(target, ops.tv(prop, x))
                measure(arm, u, z, prop, scale, pred, valid, target)
    assert len(result) == count["equilibria"] == count["all_systems"]
    assert len(result) + sum(unavailable.values()) == len(records) * 41
    assert count["adjoints"] == 0 and weight == state(model.state_dict())
    with dest.open("w", encoding="utf8", newline="") as fp:
        out = csv.DictWriter(fp, fieldnames=result[0].keys(), lineterminator="\n")
        out.writeheader()
        out.writerows(result)
    meta = dict(name=name, lock=signature, weight=weight, source=source, csv=sha(dest),
                states=len(records), cost=dict(count), skipped=unavailable, errors=err,
                seconds=perf_counter()-start, preview_s=check_time, solve_s=solve_time,
                preview_slots=n_preview, auxiliary_slots=len(result))
    save(receipt, meta)
    print(name, meta["states"], len(result), flush=True)
    return meta


def main():
    start = perf_counter()
    torch.set_num_threads(1)
    signature = lock()
    tests()
    DEST.mkdir(exist_ok=True)
    check(not (DEST / "complete.json").exists(), "sealed directory")
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = list(pool.map(replay, TAGS))
    assert len(jobs) == 12 and sum(j["states"] for j in jobs) == 360
    assert signature == lock()
    for j in jobs:
        pin(DEST / (j["name"] + ".csv"), j["csv"])
    save(DEST / "complete.json", dict(lock=signature, seconds=perf_counter()-start,
         python=sys.version, torch=str(torch.__version__), numpy=np.__version__,
         jobs={j["name"]: sha(DEST / (j["name"] + ".json")) for j in jobs}))
    print("sealed", sha(DEST / "complete.json"), sum(j["cost"]["equilibria"] for j in jobs))


if __name__ == "__main__":
    main()
