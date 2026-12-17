"""P2-X3 training-only fidelity, no-solve and derivative tests."""
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import sys

import numpy as np
import torch
from p2_learn import (ROOT, ARMS, signature, policy, head, batch_source, Flow, base, old,
                      count, solved, propose, decision, rollout, check_ledger,
                      sha, read, save, state, tv)
from p2_x_core import reorder
from p2_x2 import allocate, local
from p2_x2_gate import structure, finite


def stamp():
    return dict(parent=signature(), tests=sha(Path(__file__)))


def alignment(device):
    net = head(0).to(device)
    assert state(net.state_dict()) == state(head(0).state_dict())
    def val(x):
        return torch.tensor(x, dtype=torch.double, device=device)
    w = val([[.85, .15, 0.]])
    item = val([[[.01, -.12, .05, -.02, -.07, -.03],
                 [.42, .12, .45, .52, .07, .10],
                 [0., 0., 0., 0., 0., 0.]]])
    e, b = val([.11]), val([.02])
    orig = net.encode(item, w, e, b)
    assert torch.equal(net(item, w, e, b), val([.5]))
    alt = item.clone()
    alt[0, 2, :] = 999.
    assert torch.equal(net.encode(alt, w, e, b), orig)
    torch.testing.assert_close(net.encode(item.flip(1), w.flip(1), e, b), orig)
    alt[0, :2, 1] = item[0, :2, 1].flip(0)
    # Same marginal statistics and current margins, but reversed object histories.
    offset = float((net.encode(alt, w, e, b) - orig).detach().norm())
    assert offset > .01
    for dim in range(6):
        alt = item.clone()
        alt[0, 0, dim] += .1
        assert not torch.equal(net.encode(alt, w, e, b), orig)
    assert not torch.equal(net.encode(item, w, -e, b), orig)
    assert not torch.equal(net.encode(item, w, e, b * .5), orig)
    return offset


def single(device, m, g, mask):
    co, x, flow = g.coordinates(), old.start(g), Flow(g)
    idx = torch.arange(x.shape[1] - 1, -1, -1, device=device)
    g2 = reorder(replace(g, edge_index=g.edge_index.flip(1)), idx)
    obs = solved(g, co, mask, x)
    rev = solved(g2, g2.coordinates(), mask[:, idx], x[:, idx])
    s, f, _ = propose(m, g, base.topology(g), co, x, obs, None)
    net = head(0).to(device)
    with patch.object(torch.linalg, "solve", side_effect=AssertionError("proposal solves")):
        _, ref = local(flow, g, co, x, obs, s, f, "soft")
        half = torch.full_like(ref["theta"], .5)
        planned = allocate(s, f, ref["credit"], half, True)
        out = {}
        diffs = {}
        for arm in ARMS:
            y, row = decision(net, arm, flow, g, co, x, obs, s, f, None)
            assert torch.equal(y, (s + f) / 2 if arm == "h" else planned)
            assert not row["features"][..., 1].any() and torch.equal(row["theta"], half)
            assert not row["weight"][~flow.cap].any()
            assert not y[~flow.edge].any()
            out[arm] = (y, row)
            with torch.no_grad():
                net.merge[-1].weight.copy_(torch.linspace(-.2, .2, 16, device=device))
            prev = row["features"][..., 0] - .01 * flow.cap
            z, d = decision(net, arm, flow, g, co, x, obs, s, f, prev)
            zz, dd = decision(net, arm, Flow(g2), g2, g2.coordinates(), x[:, idx], rev,
                              s[:, idx], f[:, idx], prev[:, idx])
            for a, b in ((z[:, idx], zz), (d["theta"], dd["theta"]),
                         (d["gain"], dd["gain"]), (d["features"][:, idx], dd["features"])):
                torch.testing.assert_close(a, b, atol=1.e-9, rtol=1.e-7)
            assert (d["theta"] - .5).abs().max() > 1.e-7
            zero, rec = decision(net, arm, flow, g, co, x, obs, s, s, prev)
            assert torch.equal(zero, s) and not rec["gain"].any()
            probe = torch.sin(idx.to(x))
            def chain(alpha, history):
                src = s + alpha[:, None] * (f - s)
                z, _ = decision(net, arm, flow, g, co, x, obs, src, f, history)
                return (probe * z).sum()
            u = torch.full_like(half, .07)
            diffs[arm] = finite(chain, [u, prev], [torch.ones_like(u), .01 * flow.cap], 2.e-6)
            diffs[arm+"_prev"] = finite(chain, [u, prev], [torch.zeros_like(u), flow.cap.to(x)], 1.e-6)
            with torch.no_grad():
                net.merge[-1].weight.zero_()
        for k in ("features", "weight", "gain", "theta", "qs", "qf"):
            assert torch.equal(out["h"][1][k], out["sq"][1][k])
        assert tv(out["h"][0], out["sq"][0]).max() > 1.e-6
    return diffs


def gate(device):
    lock = stamp()
    m = policy(0).to(device)
    initial = state(m.state_dict())
    info, g, occ = next(batch_source(0))
    g, occ = g.to(device), occ.to(device)
    diff = structure(device)
    mismatch = alignment(device)
    diff.update(single(device, m, g, occ))
    runs = []
    for arm in ARMS:
        net = head(0).to(device)
        calls = []
        hook = m.core.memory.register_forward_hook(lambda *a: calls.append(1))
        with count() as ledger:
            e, p, ok, rows, logs = rollout(m, net, arm, g, occ, True)
        hook.remove()
        check_ledger(ledger, g.batch_size)
        assert len(calls) == len(rows) == 15 and len(logs) == 16
        assert all(torch.equal(v["theta"], torch.full_like(v["theta"], .5)) for v in rows)
        for a, b in zip(rows, rows[1:]):
            torch.testing.assert_close(b["features"][..., 1],
                         b["features"][..., 0] - a["features"][..., 0], atol=0., rtol=0.)
        for t, row in enumerate(rows):
            if arm == "h":
                assert torch.equal(logs[t+1]["x"], (row["source"] + row["full"]) * .5)
            else:
                z = allocate(row["source"], row["full"], row["credit"],
                             torch.full_like(row["theta"], .5), True)
                assert torch.equal(logs[t+1]["x"], z)
        through = torch.autograd.grad(e[-1].sum(), rows[0]["theta"], retain_graph=True)[0]
        assert torch.isfinite(through).all() and through.norm() > 1.e-10
        loss = (e + base.SCALE * p).mean()
        loss.backward()
        assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in net.parameters())
        assert not any(v.grad is not None for v in m.parameters())
        assert not net.object[0].weight.grad.any() and net.merge[-1].weight.grad.norm() > 0
        assert state(m.state_dict()) == initial
        runs.append(dict(arm=arm, loss=loss.item(), through=through.tolist(), calls=len(calls),
                         theta0=rows[0]["theta"].tolist(), last=logs[-1]["power"].tolist(),
                         gradient=net.merge[-1].weight.grad.norm().item(), solves=dict(ledger)))
    save(ROOT/f"gate_{device}.json", dict(signature=lock, runs=runs, mismatch=mismatch,
         differences=diff, version=str(torch.__version__), device=device))
    print("PASS", device, max(r["abs"] for r in diff.values()), runs, flush=True)


def checked():
    a, b = [read(ROOT / f"gate_{d}.json") for d in ("cpu", "cuda")]
    assert a["signature"] == b["signature"] == stamp()
    for x, y in zip(a["runs"], b["runs"], strict=True):
        for key in ("last", "through", "loss", "gradient", "theta0"):
            np.testing.assert_allclose(x[key], y[key], atol=2.e-7, rtol=1.e-5)
    for key in a["differences"]:
        np.testing.assert_allclose(a["differences"][key]["grad"], b["differences"][key]["grad"],
                                   atol=1.e-7, rtol=1.e-6)
    return dict(check=a["signature"], devices=[sha(ROOT/f"gate_{d}.json") for d in ("cpu","cuda")])


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1] == "check":
        print("VERIFIED", checked())
    else:
        assert sys.argv[1] in ("cpu", "cuda")
        gate(sys.argv[1])
