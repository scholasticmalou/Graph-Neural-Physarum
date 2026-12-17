"""X27 paired diagnostics: same x, history, proposals, weight, theta and scores, no rollout changes."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import fields, replace
from time import perf_counter

from p2_retreat import (ROOT, STEM, LABELS, get, core, torch, sha, save, read, close,
                        signature, intensity, placement, checked)
from p2_adapt_geometry import bind

ops, np = core.ops, core.np
OUT = ROOT/"cuts"
PROOF = "7bbe55634f7b5d22cc1adac3e4ccfda04919dc3ed7de6fcbce4ea10e05ed68ac"
REPLAYS = (*LABELS, "bare04", "bare20")


def subset(g, j):
    return replace(g, **{f.name: getattr(g, f.name)[j] for f in fields(g)
                         if torch.is_tensor(getattr(g, f.name))})


def replay(g, mask, d, net, origin, records):
    co = g.coordinates()
    flow = ops.Flow(g)
    x, s, f, u, c = (d[k] for k in ("x", "source", "full", "physical", "change"))
    th = d["theta"]
    book = Counter()
    result = []

    def low(q):
        return ((q.abs()-flow.min+1e-6)/flow.scale).masked_fill(~flow.cap, torch.inf)

    def measure(case, rate, p, preview, a, base):
        y = x+a[:, None]*(p-x)
        sol = ops.solved(g, co, mask, y)
        q1 = sol["Q"]
        power = sol["dissipation"]*ops.POWER
        ex = d["Q"]+a[:, None]*(preview-d["Q"])
        delta = power/d["power"]-1
        target = base["target"]
        def at(z):
            return z.gather(1, target[:, None]).squeeze(1)
        if case == origin and rate == "head":
            close(p, d["proposal"], 2e-12)
            close(a, d["alpha"], 1e-8)
            close(y, d["next_x"], 1e-9)
            close(power/d["next_power"], torch.ones_like(power), 1e-8)
            close(low(q1).amin(1), low(d["next_Q"]).amin(1), 1e-7)
            assert torch.equal(low(q1).amin(1) >= 0, low(d["next_Q"]).amin(1) >= 0)
        vals = dict(**base, alpha=a, move=ops.tv(y, x), power=delta,
                    allocation=ops.tv(p, s+th[:, None]*(f-s)), after=low(q1).amin(1),
                    preview=low(ex).amin(1), alarm=low(preview).amin(1),
                    target_preview=at(low(ex)), target_end=at(low(q1)), target_flow=at(ex),
                    target_truth=at(q1), target_shift=at(y-x))
        columns = {k:v.tolist() for k,v in vals.items()}
        result.extend(dict(**rec, trial=case, rate=rate, **{k:v[i] for k,v in columns.items()})
                      for i, rec in enumerate(records))

    # One start check, eight candidate checks and seven alpha-fixed checks per row.
    with checked() as precision, core.old.guard() as fixes, ops.count() as ledger:
        initial = ops.solved(g, co, mask, x)
        close(initial["Q"], d["Q"], 1e-7)
        close(initial["dissipation"]*ops.POWER/d["power"], torch.ones_like(th), 1e-8)
        resp = core.Response(g, mask, flow, co, x, initial, book)
        m = (d["Q"].abs()-flow.min+1.e-6)/flow.scale
        target = low(d["next_Q"]).argmin(1)
        def at(z):
            return z.gather(1, target[:, None]).squeeze(1)
        base = dict(target=target, before=low(d["Q"]).amin(1), low=d["low"], theta=th,
                    current=at(d["Q"]), source=at(d["q_s"]), full=at(d["q_f"]),
                    floor=at(flow.min), denom=at(flow.scale),
                    target_start=at(low(d["Q"])), natural=low(d["next_Q"]).amin(1))
        for trial in REPLAYS:
            label = trial if trial in LABELS else "B"+trial[-2:]
            w = intensity(label, d["low"])
            score = w[:, None]*u if label.startswith("B") else u
            if not trial.startswith("bare"):
                score = score+c
            p = placement(label, s, f, th, w, score)
            co.require_feasible(p)
            ops.check_mass(p, s, f, th)
            dq, = resp.forward(resp.pulse(p-x))
            preview = d["Q"]+dq
            features = core.old.features(g, flow, initial, x, p, preview, d, m)[0]
            alpha = net.fixed["step"](core.control(features, "ratio10")).squeeze(-1).sigmoid()
            measure(trial, "head", p, preview, alpha, base)
            if trial != origin:
                measure(trial, "fixed", p, preview, d["alpha"], base)
    ops.check_ledger(ledger, len(x))
    assert len(result) == len(x)*15 and book["forward"] == 8*len(x) and book["factor"] == len(x)
    return result, dict(count=len(x), calls=dict(ledger), column=dict(book), precision=precision, fixes=fixes)


def blocks(origin, tag, seed, side, graph, mask, meta, net):
    packet, file = bind(ROOT, origin, seed, tag, side)
    assert packet["history"] == meta["keys"]
    if side == "event":
        assert packet["events"] == meta["events"]
    with np.load(file) as a:
        ok, m = a["ok"], a["low"]
        exits = ok[:-1] & ~ok[1:]
        if origin == "original":
            select = exits | ((m > .02) & ok[:-1])
            select[0] = True
        else:
            select = exits
        ti, gi = np.nonzero(select)
        if not len(ti):
            return
        z = {name: a[name] for name in
             "x Q power source full physical change theta low alpha proposal features error q_s q_f".split()}
    for start in range(0, len(ti), 48):
        t, j = ti[start:start+48], gi[start:start+48]
        d = {k:torch.from_numpy(v[t, j]) for k,v in z.items()}
        for key in ("x", "Q", "power"):
            d["next_"+key] = torch.from_numpy(z[key][t+1, j])
        rows = []
        for step, i in zip(t, j, strict=True):
            idx = packet["events"][i]["graph_idx"] if side == "event" else i
            rows.append(dict(origin=origin, batch=tag, seed=seed, side=side, graph=meta["keys"][idx],
                             j=int(i), step=int(step+1)))
        keep = torch.from_numpy(j)
        yield replay(subset(graph, keep), None if mask is None else mask[keep], d, net, origin, rows)


@torch.no_grad()
def task(item):
    seed, tag, side = item
    name = f"{tag}_{seed}_{side}"
    seals = OUT/(name+".json")
    file = OUT/(name+".csv")
    if seals.exists():
        sig = read(seals)
        assert sig["model"] == sha(ROOT/"p2_retreat_cuts.py") and sig["hash"] == sha(file)
        return name, sha(seals)
    start = perf_counter()
    graphset, info = core.original.prev.get_graphs(tag)
    graph, _, mask = graphset[side]
    net = get("original", seed)[0]
    jobs = []
    writer = None
    with file.open("w", encoding="utf8", newline="") as f:
        for origin in LABELS:
            for sample, cost in blocks(origin, tag, seed, side, graph, mask, info, net):
                jobs.append(dict(arm=origin, **cost))
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=sample[0].keys(), lineterminator="\n")
                    writer.writeheader()
                writer.writerows(sample)
    assert jobs
    save(seals, dict(model=sha(ROOT/"p2_retreat_cuts.py"), parent=PROOF,
                     hash=sha(file), batches=jobs, duration=perf_counter()-start))
    print(name, sum(r["count"] for r in jobs), flush=True)
    return name, sha(seals)


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert sha(ROOT/"release/complete.json") == PROOF and read(ROOT/"release/complete.json")["lock"] == signature()
    OUT.mkdir(exist_ok=True)
    assert not (OUT/"complete.json").exists()
    seq = [(s, tag, side) for tag in reversed(core.original.prev.TAGS)
           for side in ("N", "D", "event") for s in (0, 1)]
    with ProcessPoolExecutor(8) as pool:
        jobs = dict(pool.map(task, seq))
    assert len(jobs) == 30
    save(OUT/"complete.json", dict(parent=PROOF, model=sha(ROOT/"p2_retreat_cuts.py"), jobs=jobs))
    print("PASS", sha(OUT/"complete.json"))
