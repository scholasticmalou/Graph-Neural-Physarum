"""P2-X10. Substitute one frozen coordination readout; retain X9b rollout and state."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import os
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
X9 = Path(os.environ["GENFP_X9"])
sys.path.insert(0, str(X9))
from p2_coordination import (OUT, TOL, ops, state, rollout, save, sha, read, projections,
                             realized_preview)
from p2_coordination_eval import lock, panels, verified, write, RESULT, SMALL


SPEC = ROOT / "GENFP_MICRO_FIRST_SWAP_2026-12-15.md"
PARTS = ("id_24", "ood_42", "event_id_24", "event_ood_42")
KEYS = ("sq0", "sq1")


def receipt():
    assert sha(SPEC) == "3c802eb976991d8366ba67ec84531b3ca49f2b0fa3c76a9d5afe0342930d8f54"
    assert sha(OUT / "sealed.json") == "d6619b781d7fa0f17618bacec618c6f65ef31a777a3ac220cdf16d054d2db0b2"
    assert sha(SMALL / "finished.json") == "d7df132f0b404b69204c911fb63895e2d48afcec4ab6d692cf7e58447fa24a49"
    record = read(SMALL / "finished.json")
    assert lock() == record["lock"]
    return dict(spec=sha(SPEC), source=sha(SMALL / "finished.json"), runner=sha(Path(__file__)),
                torch=str(torch.__version__))


class FirstOnly:
    """The clock lives in the intervention, never in a policy input."""
    def __init__(self, old, err, swap):
        self.calls = 0
        self.old = old
        self.err = err
        self.swap = swap

    def readout(self, items, weight, gain, amount, error, hidden, mode):
        assert mode == "err"
        transfer = self.calls == 0 and self.swap
        self.calls += 1
        if transfer:
            # The two normalized differences can retain machine round-off.
            assert not error[:, 0].any() and error.abs().max() < 1.e-15
            return self.old.readout(items, weight, gain, amount, error, hidden, "old")
        return self.err.readout(items, weight, gain, amount, error, hidden, mode)


def check(r, net, g, base, occ, side, archived, other):
    d = ops.compress(r["frames"])
    d.update(ops.compress(r["actions"]))
    cap = g.edge_mask & g.capillary_mask
    x = d["x"]
    assert x.shape[:2] == (16, g.batch_size) and net.calls == 15
    inj = torch.stack([ops.injections(g, row) for row in r["frames"]])
    fixed = inj.masked_fill(~g.fixed_mask[None], 0.)
    beta = 2 * torch.minimum(fixed.relu().sum(2), (-fixed).relu().sum(2)) / inj.relu().sum(2) - 1
    obj = torch.stack([ops.metric(dict(f, dissipation=f["power"] / ops.POWER), g)[1]
                       for f in r["frames"]])
    d.update(beta=beta, obj=obj, tgt=cap, qmin=g.q_min_capillary, valid=g.edge_mask, ok=r["ok"])
    assert all(torch.isfinite(v).all() for v in d.values())
    residual = ops.validate({side + "_" + k: v.numpy() for k, v in d.items()},
                            base, occ, side, dict(calls={"systems": g.batch_size * 16}))
    actual = .5 * (x[1:] - d["source"]).abs().sum(-1)
    torch.testing.assert_close(actual, d["theta"] * d["B"], atol=3.e-12, rtol=0)
    torch.testing.assert_close(.5 * (x[1:] - d["full"]).abs().sum(-1),
                               (1 - d["theta"]) * d["B"], atol=3.e-12, rtol=0)
    flow = ops.Flow(g)
    co = g.coordinates()
    assert not d["error"][0].any() and not d["features"][0, :, :, 1].any()
    assert not d["weight"][:, ~cap].any()
    torch.testing.assert_close(d["features"][1:, :, :, 1], d["features"][:, :, :, 0].diff(dim=0))
    for t in range(15):
        if t:
            frame = r["frames"][t - 1]
            prior = realized_preview(flow, g, co, x[t - 1], x[t],
                                     dict(frame, dP=flow.drop(frame["P"])))
            expected = ((d["Q"][t].abs() - prior.abs()) / flow.scale).masked_fill(~cap, 0.)
            torch.testing.assert_close(expected, d["error"][t], rtol=0, atol=0)
        change = net.swap and t == 0
        head = net.old if change else net.err
        w = d["weight"][t]
        u, h = projections(d["features"][t], w, d["error"][t], d["hidden"][t])
        v, design = head.readout(d["features"][t], w, d["gain"][t], d["B"][t],
                                 u, h, "old" if change else "err")
        torch.testing.assert_close(v, d["theta"][t], rtol=0, atol=0)
        torch.testing.assert_close(design, d["design"][t], rtol=0, atol=0)
    # The two paths have the same initial proposals and pre-decision memory.
    for k in ("x", "P", "Q", "G", "hidden", "features", "source", "full", "weight"):
        np.testing.assert_array_equal(d[k][0].numpy(), other[k][0])
    equal = 0
    for k, v in d.items():
        ref = archived[k]
        if k not in ("qmin", "tgt", "valid") and net.swap:
            n = 2 if k in ("x", "P", "Q", "G", "obj", "power", "cap_deficit", "beta", "ok") else 1
            ref, v = ref[:n], v[:n]
        np.testing.assert_array_equal(ref, v.numpy())
        equal += 1
    assert d["mass_error"].max() < 3.e-12
    t0 = (d["Q"][0].abs() - d["qmin"] + TOL) / flow.scale
    r0 = t0.masked_fill(~cap, torch.inf).amin(1)
    d.update(margin=torch.cat((r0[None], r["m"])), loss=r["loss"])
    summary = {k:d[k] for k in ("x", "power", "ok", "margin", "theta", "loss", "mass_error",
                                 "cap_deficit", "Q", "qmin", "tgt", "B", "error", "weight")}
    return d, summary, residual, equal


@torch.no_grad()
def run(key):
    torch.set_num_threads(1)
    stamp = receipt()
    dest = ROOT / key
    dest.mkdir(exist_ok=True)
    finish = dest / "manifest.json"
    if finish.exists():
        assert read(finish)["stamp"] == stamp
        return key, sha(finish)
    sealed = read(OUT / "sealed.json")
    manifest = SMALL / ("eval_" + key + ".json")
    assert sha(manifest) == read(SMALL / "finished.json")["jobs"][key]
    prev = read(manifest)["items"]
    oldproof, _, old = verified(key, "old", sealed["lock"])
    proof, m, err = verified(key, "err", sealed["lock"])
    assert oldproof["backbone"] == proof["backbone"]
    assert all(sealed["experiments"][rec["mode"] + "_" + key] == rec for rec in (oldproof, proof))
    tiny = {}
    log = {}
    groups = panels()
    for part in PARTS:
        graphs, occ, keys = groups[part]
        for side in (("D",) if occ is not None else ("D", "N")):
            g = graphs[side]
            tags = [m_ + "_" + part + "_" + side for m_ in ("err", "old")]
            sources = [RESULT / key / (tag + ".npz") for tag in tags]
            for tag, path in zip(tags, sources):
                assert sha(path) == prev[tag]["digest"] and keys == prev[tag]["graphs"]
            for swap in (False, True):
                name = ("oe" if swap else "e") + "_" + part + "_" + side
                net = FirstOnly(old, err, swap)
                writes = []
                hook = m.core.memory.register_forward_hook(lambda *args: writes.append(1))
                start = perf_counter()
                try:
                    trace = rollout(m, net, "err", "sq", g, occ, True)
                finally:
                    hook.remove()
                elapsed = perf_counter() - start
                assert len(writes) == 15
                with np.load(sources[int(swap)]) as archive, np.load(sources[int(not swap)]) as other:
                    d, summary, residual, equal = check(trace, net, g, graphs["D"], occ, side, archive, other)
                sig = write(dest / (name + ".npz"), d)
                tiny.update({name + "/" + k:v for k, v in summary.items()})
                log[name] = dict(keys=keys, side=side, part=part, swap=swap, ref=tags[int(swap)],
                                 hash=sig, seconds=elapsed, writes=len(writes), residual=residual,
                                 start_slots=float(d["design"][0, :, 16:19].abs().max()),
                                 equal=equal, **trace["info"])
                print(key, name, "checked", equal, "fields", flush=True)
    assert state(m.state_dict()) == proof["backbone"]
    assert state(old.state_dict()) == oldproof["weight"] and state(err.state_dict()) == proof["weight"]
    assert stamp == receipt() and len(log) == 12
    assert sum(item["ledger"]["all_systems"] for item in log.values()) == 5088
    save(finish, dict(stamp=stamp, raw=log, compact=write(dest / "series.npz", tiny),
                      source=sha(manifest), weights=[oldproof["weight"], proof["weight"]]))
    return key, sha(finish)


if __name__ == "__main__":
    stage = receipt()
    assert not (ROOT / "sealed.json").exists()
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs = dict(pool.map(run, KEYS))
    for key, sig in jobs.items():
        path = ROOT / key
        assert sha(path / "manifest.json") == sig
        meta = read(path / "manifest.json")
        assert sha(path / "series.npz") == meta["compact"]
        assert all(sha(path / (k + ".npz")) == v["hash"] for k,v in meta["raw"].items())
    assert stage == receipt()
    save(ROOT / "sealed.json", dict(stamp=stage, jobs=jobs))
    print("SEALED", sha(ROOT / "sealed.json"), flush=True)
