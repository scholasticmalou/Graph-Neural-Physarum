"""U1. Keep the sealed X27 loop; factor once for reference field and response."""
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
import os
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(os.environ["GENFP_X27"])))
sys.path.insert(0, str(HERE.parents[1]))
from p2_retreat import (core, get, retreat, checked, sha, save, read, state, torch,
                        signature, X25, ROOT as X27)
from p2_x12_data import bundle, PH
try:
    from genfp_functional import DriveProposal, TransportPair, drive_features
except ImportError:
    from src.genfp_functional import DriveProposal, TransportPair, drive_features

ops = core.ops
SPEC = HERE/"GENFP_UNIFICATION_2026-12-16.md"
SEAL = "7bbe55634f7b5d22cc1adac3e4ccfda04919dc3ed7de6fcbce4ea10e05ed68ac"
TRAIN = HERE/"fit"
ARMS = ("total", "split")


def pin():
    assert __debug__ and sha(X27/"release/complete.json") == SEAL
    assert read(X27/"release/complete.json")["lock"] == signature()
    return dict(parent=SEAL, code={k:sha(HERE/k) for k in
                ("micro_drive.py", "drive_gate.py", "genfp_functional.py", "drive_fit.py", SPEC.name)})


def initialize(arm, seed, device="cpu"):
    assert arm in ARMS and seed in (0, 1)
    net = get("B04", seed)[0].to(device)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1612810+seed)
        adapt = DriveProposal(arm=="split").double().to(device)
    return net, adapt


def mixed(g, ids=(0,3)):
    x0 = core.backbone.start(g)
    with ops.count() as ledger:
        base = ops.solved(g, g.coordinates(), None, x0)
    return ops.control(g, base, ids), base, dict(ledger)


def train_data():
    graphs, meta = bundle("train")
    d = graphs["D"]
    assert len(set(meta["keys"])) == 64 and ops.sample_keys(d) == meta["keys"]
    gm, _, ledger = mixed(d)
    return d, gm, meta["keys"], ledger


def ref_pair(response, g, sol):
    flow = response.flow
    j = g.node_inflow.masked_fill(~flow.free, 0.)
    lo = g.bc_pressure.masked_fill(~g.fixed_mask, torch.inf).amin(1, True)
    hi = g.bc_pressure.masked_fill(~g.fixed_mask, -torch.inf).amax(1, True)
    load, voltage = (j != 0.).any(1,True), hi != lo
    active = (load & voltage).flatten()
    dp = sol["dP"]
    d0 = torch.where(voltage, dp, 0.)
    if active.any():
        pf = torch.cholesky_solve(j[active, :, None], response.L[active]).squeeze(2)
        forced = torch.zeros_like(j).index_copy(0, active.nonzero().flatten(), pf)
        d0 = d0-flow.drop(forced)
    q0 = torch.where(load, sol["G"]*d0, sol["Q"])
    return TransportPair(sol["Q"], dp, q0, d0), int(active.sum())


@contextmanager
def proposal(adapt, mask, log):
    pending = []
    cls = core.Response

    def propose(base, g, top, co, x, sol, h):
        assert not pending
        act, h = base.decide(g, top, co, x, sol, h)
        shared = (3*base.core.readout.base(h).squeeze(-1).tanh()).masked_fill(~g.edge_mask, 0.)
        r = cls(g, mask, ops.Flow(g), co, x, sol, Counter())
        pair, n = ref_pair(r, g, sol)
        inc = adapt(pair, x, g.edge_mask)
        log.append((n, inc.detach().abs().amax(1)))
        pending.append((r, x))
        return ops.project(x, shared+inc, co), ops.project(x, act+inc, co), h

    def response(g, oc, flow, co, x, sol, book, local=False):
        r, prev = pending.pop()
        assert prev is x and not local and r.G is sol["G"]
        book.update(r.book)
        r.book = book
        return r

    with patch.object(ops, "propose", propose), patch.object(core, "Response", response):
        yield
    assert not pending


def run(net, adapt, g, mask=None, record=False):
    log = []
    with retreat("B04"), checked() as guard, proposal(adapt, mask, log):
        r = core.rollout(net, g, mask, "both", record)
    assert len(log)==15
    r["info"].update(extra_rhs=sum(n for n,v in log), corrections=guard)
    r["peak_change"] = torch.stack([v for n,v in log])
    return r


def batch_plan(seed):
    import math
    # Reassemble consecutive pairs of four-graph minibatches from one X25 pass.
    hist = read(X25/f"fit/global_heads{seed}/history.json")
    assert len(hist)==192
    for epoch in range(24):
        ids = [i for r in hist[(epoch%12)*16:(epoch%12+1)*16] for i in r["ids"]]
        assert sorted(ids)==list(range(64))
        for t in range(8):
            j = epoch*8+t
            yield dict(epoch=epoch+1, step=j, ids=ids[8*t:8*t+8],
                       lr=.0005+.0045*(1+math.cos(math.pi*j/191))/2)
