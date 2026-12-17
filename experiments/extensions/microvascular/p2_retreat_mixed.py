"""X27 mixed-boundary read-only probe. Instrument the actual single execution RHS."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from time import perf_counter
from unittest.mock import patch

from p2_retreat import (X25, ROOT, LABELS, STEM, get, core, torch, close, state, sha, read,
                        save, checked, retreat, signature, verify, evaluation)
from p2_adapt_geometry import bind

ops, np = core.ops, core.np
M = ROOT/"mixed"
ARMS = tuple(label for label in LABELS if label != "uniform")
TAGS = ("id_24", "ood_42")


class Meter(core.Response):
    """Record a power slope before the actual following state exists."""
    def __init__(self, *args, log, **kwargs):
        super().__init__(*args, **kwargs)
        g = args[0]
        self.j = g.node_inflow.masked_fill(~self.flow.free, 0.)
        self.log = log
        self.last = None

    def solve(self, rhs, label):
        result = super().solve(rhs, label)
        if label == "forward" and len(rhs) == 1:
            assert self.last is None
            self.last = -result[0]
        return result

    def forward(self, *pulses):
        out = super().forward(*pulses)
        if len(pulses) == 1:
            b, = pulses
            t, = out
            p1 = (self.dp*(2*t-b)).sum(1)
            p2 = (self.dp*b).sum(1)+2*(self.j*self.last).sum(1)
            close(p1, p2, 1e-8)
            self.log.append(dict(dot=p1*ops.POWER, dot_j=p2*ops.POWER, pulse=b,
                                 t=t, wp=self.last))
        return out


def split(data, flow, g, sampled):
    # Post-mortem only: held injection, zero Dirichlet pressure. No candidate is fed to the policy.
    d = data
    p0, p1 = d["power"][:-1], d["power"][1:]
    j = g.node_inflow.masked_fill(~flow.free, 0.)
    f = []
    for conduct in d["G"]:
        lam = core.factor(flow, conduct)
        pf = torch.cholesky_solve(j[..., None], lam).squeeze(2)
        f.append(flow.drop(pf))
    f = torch.stack(f)
    dp = torch.stack([flow.drop(p) for p in d["P"]])
    h = dp-f
    scale = ops.POWER
    initial = (dp.square()*d["G"]).sum(2)*scale
    close(initial, d["power"], 1e-9)
    close(((h*f*d["G"]).sum(2)*scale)/d["power"], torch.zeros_like(d["power"]), 1e-9)
    dg = d["G"][1:] - d["G"][:-1]
    def total(x):
        return x.sum(2)*scale
    rise = total(d["G"][1:]*torch.diff(f, dim=0).square())
    fall = total(d["G"][1:]*torch.diff(h, dim=0).square())
    frozen = total(dg*(h[:-1].square()-f[:-1].square()))
    actual = p1-p0
    finite = total(dg*(h[:-1]*h[1:]-f[:-1]*f[1:]))
    close(finite/p0, actual/p0, 1e-9)
    close((frozen+rise-fall)/p0, actual/p0, 1e-9)
    w = ops.compress(sampled)
    a = d["alpha"]
    dot = a*w["dot"]
    close(dot/p0, a*w["dot_j"]/p0, 1e-9)
    close(d["preview"], d["Q"][:-1]+w["t"])
    close(d["executed_preview"], d["Q"][:-1]+a[..., None]*w["t"])
    close(total(w["pulse"]*(h[:-1]-f[:-1]))*a/p0, dot/p0, 1e-9)
    detail = dict(actual=actual/p0, slope=dot/p0, dP=dot, H=frozen/p0,
                  law=(frozen-dot)/p0, fixed_p=-fall/p0, fixed_q=rise/p0,
                  balance=(actual-frozen+fall-rise)/p0, cross=(finite-actual)/p0,
                  direct=(dot-a*w["dot_j"])/p0, mixed=frozen.sign())
    assert all(x.isfinite().all() for x in detail.values())
    return detail, dict(dot_m=dot, h_m=h, f_m=f, tangent=w["t"], pulse=w["pulse"], wp=w["wp"])


def to_sign(x):
    return int(x > 1.e-8)-int(x < -1.e-8)


def records(tag, label, seed, history, d, detail):
    rows, steps = [], []
    ok, power = d["ok"], d["power"]
    for i, graph in enumerate(history):
        k = dict(arm=label, tag=tag, seed=seed, i=i, graph=graph)
        s = "".join(str(int(v)) for v in ok[:, i])
        rows.append(dict(**k, states=s, T1=int(ok[1, i]), T15=int(ok[-1, i]),
                         win1=int(ok[1, i] and power[1, i] < power[0, i]*(1-1e-8)),
                         win15=int(ok[-1, i] and power[-1, i] < power[0, i]*(1-1e-8)),
                         held=int("1" in s and "10" not in s), p0=float(power[0, i]),
                         p15=float(power[-1, i]), change=float(power[-1, i]/power[0, i]-1),
                         m15=float(d["margin"][-1, i]), net=float((d["x"][-1, i]-d["x"][0, i]).abs().sum()*.5)))
        for t in range(15):
            values = {k: float(v[t, i]) for k, v in detail.items()}
            steps.append(dict(**k, step=t+1, served=int(ok[t, i]), after=int(ok[t+1, i]),
                              alpha=float(d["alpha"][t, i]), move=float(d["move"][t, i]),
                              beta=float(d["beta"][t, i]), low=float(d["low"][t, i]),
                              weight=float(d["w"][t, i]), truth=to_sign(values["actual"]),
                              sign=to_sign(values["slope"]), **values))
    return rows, steps


@torch.no_grad()
def job(item):
    label, seed, tag = item
    graph_set, info = core.original.prev.get_graphs(tag)
    gd = graph_set["D"][0]
    meta, raw = bind(X25, "global_heads", seed, tag, "D")
    assert meta["history"] == info["keys"]
    with np.load(raw) as d:
        initial = {k: torch.from_numpy(d[k][0]) for k in ("x", "P", "Q", "power")}
    g = ops.control(gd, initial, (0, 3))
    flow = ops.Flow(g)
    assert (g.fixed_mask.sum(1) == 2).all() and ((~g.fixed_mask & gd.fixed_mask).sum(1) > 0).all()
    trace, writes = [], []
    net, arm, _ = get(label, seed)
    key = state(net.state_dict())
    handle = net.fixed["base"].core.memory.register_forward_hook(lambda *args: writes.append(1))
    def response(*args):
        return Meter(*args, log=trace)
    start = perf_counter()
    try:
        with patch.object(core, "Response", response), checked() as corrections, retreat(label):
            result = core.rollout(net, g, None, arm, True)
    finally:
        handle.remove()
    elapsed = perf_counter()-start
    assert len(writes) == len(trace) == 15 and state(net.state_dict()) == key
    data, residual = core.original.prior.ref.validate(result, g, gd, None, "M")
    data.update(ops.compress(result["actions"]))
    data["margin"] = result["margin"]
    verify(data, flow, label)
    delta0 = {}
    for k, z in initial.items():
        close(z, data[k][0], 1e-8)
        delta0[k] = float((z-data[k][0]).abs().max())
    close(data["x"][1:], data["x"][:-1]+data["alpha"][..., None]*(data["proposal"]-data["x"][:-1]), 2e-12)
    close(data["alpha"], data["original_alpha"], 0.)
    close(ops.tv(data["source"], data["proposal"]), data["theta"]*data["B"], 3e-12)
    close(data["error"][1:], ((data["Q"][1:-1].abs()-data["executed_preview"][:-1].abs())
                            /flow.scale).masked_fill(~flow.cap, 0.))
    start = perf_counter()
    detail, fields = split(data, flow, g, trace)
    cost = perf_counter()-start
    core.validate_bill(Counter(result["info"]["response"]), arm, g.batch_size)
    rows, steps = records(tag, label, seed, info["keys"], data, detail)
    block = f"{label}{seed}_{tag}"
    data.update(fields)
    path = M/"fields"/(block+".npz")
    assert all(v.isfinite().all() for v in data.values())
    digest = evaluation.write(path, data)
    assert sha(path) == digest
    log = dict(source=meta["raw"], rows=g.batch_size, peak=residual, weight=key, deltas=delta0,
               raw=digest, ledger=result["info"], seconds=elapsed, decomposition=cost,
               extra_factors=16*g.batch_size, extra_rhs=16*g.batch_size, corrections=corrections)
    print("M", block, len(rows), flush=True)
    return block, log, rows, steps


def table(label, rows):
    path = M/(STEM+"_"+label+".csv")
    with path.open("x", newline="", encoding="utf8") as h:
        writer = csv.DictWriter(h, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return sha(path)


if __name__ == "__main__":
    torch.set_num_threads(1)
    origin = signature()
    assert not (M/"complete.json").exists()
    (M/"fields").mkdir(parents=True, exist_ok=True)
    groups = [(lab, seed, tag) for seed in (0, 1) for tag in TAGS for lab in ARMS]
    summary, paths, samples = {}, [], []
    with ProcessPoolExecutor(5) as pool:
        for block, log, rows, steps in pool.map(job, groups):
            summary[block] = log
            paths.extend(rows)
            samples.extend(steps)
    assert len(paths) == 80*len(ARMS) and len(samples) == 15*len(paths)
    assert origin == signature()
    mark = dict(parent=origin, code=sha(ROOT/'p2_retreat_mixed.py'), jobs=summary,
                paths=table("M_PATHS", paths), steps=table("M_STEPS", samples))
    save(M/"complete.json", mark)
    print("M PASS", len(paths), sha(M/"complete.json"))
