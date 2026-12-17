"""U11. One constrained gradient policy for each public equilibrium adapter."""
from collections import Counter
import os
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
U10 = Path(os.environ["GENFP_U10"])
U2 = Path(os.environ["GENFP_U2"])
sys.path.insert(0, str(U10))
from fields_core import graph, make, U8, U3, digest, read, save, goal_eval
from common_domains import Electrical, Water, Thermal, thermal_inputs
from common_gate import core, ops, Objects, Field, Response
from execute_eval import source
from src.box_softmax import box_softmax

SPEC = "GENFP_U11_BUDGET_2026-12-16.md"
OUT = HERE / "raw"


class Micro:
    def __init__(self, g, mask, keys):
        self.g, self.mask, self.keys = g, mask, keys
        self.co = g.coordinates()
        self.x = core.backbone.start(g)
        self.n = g.node_mask.shape[1]
        self.top = ops.topology(g)
        self.count = Counter()
        self.service = Objects(True, g.edge_mask & g.capillary_mask, g.q_min_capillary,
                               g.q_min_capillary.clamp_min(.1), 1., 1.e-6)

    def physical(self, x):
        sol = ops.solved(self.g, self.co, self.mask, x)
        self.count["loaded"] += len(x)
        state = Field(sol["Q"], sol["P"])
        slopes = core.slope_pair(self.g, self.mask, self.co.to_native(x), sol["G"], x)
        r = Response(self.top, sol["G"], *slopes, sol["dP"])
        return state, self.service, r, sol["dissipation"] * ops.POWER

    def unit(self):
        # Original code, including the final, unused gradient. Record its actual visited designs.
        from unittest.mock import patch
        mod = ops.physics
        original = mod.score_microvascular
        rows = []

        def trace(x, *args, **kwargs):
            self.co.require_feasible(x)
            rows.append(x.detach().numpy().copy())
            return original(x, *args, **kwargs)

        with patch.object(mod, "score_microvascular", trace):
            res = mod.run_microvascular_mirror_descent(self.g, steps=15, lr=.25,
                                                       occluded_edge_mask=self.mask)
        out = res["history"]
        assert len(rows) == len(out) == 16
        np.testing.assert_array_equal(rows[-1], res["final_shares"].numpy())
        return dict(x=np.stack(rows), j=np.array([v["power_nw"] for v in out]),
                    ok=np.array([v["cap_feasible"] for v in out]),
                    deficit=np.array([v["max_cap_deficit"] for v in out]))


def probe(ds, x, grad):
    """j: native cost (or the dimensionless U8 score). phi is its descent potential."""
    ds.co.require_feasible(x)
    if isinstance(ds, Micro):
        field, obj, r, j = ds.physical(x)
    else:
        eq, j, *extra = ds.solve(x, False)
        field, obj, r = eq.state, eq.service, eq.response
    q = field.q
    gap = obj.margin(field, True)
    worst = gap.masked_fill(~obj.mask, torch.inf).amin(1).masked_fill(~obj.mask.any(1), 0.)
    debt = .5 * gap.clamp_max(0.).square().sum(1)
    if hasattr(ds, "w"):
        ds.count["loaded"] += len(x)
        j = ds.score(j, extra[0])
        phi, w, node = j, ds.w, ds.nodal * (1 - ds.w[:, None])
    elif isinstance(ds, Thermal):
        phi, w, node = j / 10, torch.zeros_like(j), eq.cost_weights
    else:
        phi, w, node = j.log(), torch.ones_like(j), torch.zeros_like(field.p)
    signals = dict(j=j, ok=worst >= 0, margin=worst, debt=debt, phi=phi)
    if not grad:
        return signals, None
    # dP = drop.dq + q.B dp. Combine both terms before ONE transpose solve.
    drop = r.drop(field.p)
    scale = w[:, None] / (q * drop).sum(1, True).clamp_min(1.e-20)
    edge, node = scale * drop, node + r.net(scale * q)
    injured = worst[:, None] < 0
    g = gap.clamp_max(0.) * obj.direction / obj.scale
    if obj.edge:
        edge = torch.where(injured, g * q.sign(), edge)
        node = node.masked_fill(injured, 0.)
    else:
        node = torch.where(injured, g, node)
        edge = edge.masked_fill(injured, 0.)
    dx = r.transpose(edge, node) * r.pulse(torch.ones_like(x))
    assert r.calls == dict(forward=0, transpose=len(x), reference=0)
    assert dx.isfinite().all() and all(a.isfinite().all() for a in signals.values())
    ds.count["grad"] += len(x)
    return signals, dx


def prefer(now, previous):
    return (now["debt"] < previous["debt"]) | (
        (now["debt"] == previous["debt"]) & (now["j"] < previous["j"]))


def run_md(ds, steps, backtrack):
    y = ds.x
    b = len(y)
    eta = y.new_full((b, 1), .25)
    visited = []
    ds.count.clear()
    for t in range(steps + 1):
        data, gradient = probe(ds, y, t < steps)
        take = prefer(data, accepted) if t and backtrack else torch.ones(b, dtype=torch.bool)
        visited.append(dict(x=y, **data, take=take, radius=eta[:, 0]))
        if t == steps:
            break
        if t:
            eta = torch.where(take[:, None], 2 * eta, eta / 2).clamp_max(.25)
            x = torch.where(take[:, None], y, x)
            accepted = {k:torch.where(take, v, accepted[k]) for k, v in data.items()}
            dx = torch.where(take[:, None], gradient, dx)
        else:
            x, accepted, dx = y, data, gradient
        scale = dx.abs().amax(1, True).clamp_min(1.e-12)
        logits = x.clamp_min(1.e-15).log() - eta * dx / scale
        y = box_softmax(logits.masked_fill(~ds.co.edge_mask, 0.), ds.co).detach()
    assert ds.count["loaded"] == b * (steps + 1) and ds.count["grad"] == b * steps
    assert not ds.count["ref_full"] and not ds.count["ref_col"]
    return {k:torch.stack([v[k] for v in visited]).numpy() for k in visited[0]}


def tv(d):
    return d.abs().sum(1) * .5


def equal(ds, shared, md):
    ds.count.clear()
    a, b = (torch.from_numpy(x) - ds.x for x in (shared, md))
    target = torch.minimum(tv(a), tv(b))
    records = dict(mass=target.numpy(), a_tv=tv(a).numpy(), b_tv=tv(b).numpy())
    for side, vector in zip(("a", "b"), (a, b)):
        y = ds.x + vector * (target / tv(vector).clamp_min(1.e-20))[:, None]
        torch.testing.assert_close(tv(y - ds.x), target, rtol=1.e-9, atol=1.e-11)
        data, _ = probe(ds, y, False)
        records.update({side+"_"+k:v.numpy() for k,v in data.items()})
    assert ds.count["loaded"] == 2 * len(ds.x)
    return records


def tasks():
    tags = [(300,k) for k in ("event","D","N")] + ["id_24","ood_42",42,150,64]
    tags += [(i,"small") for i in ("id_24","ood_42",42,150)]
    for tag in tags:
        name = "_".join(map(str,tag)) if isinstance(tag,tuple) else f"M_{tag}"
        yield "micro_"+name, "micro", tag
    for n in (24, 48):
        for guard in (0, 1):
            yield f"paired_{n}_{guard}", "paired", (n,guard)
    matrix = [("elec",(n,g,m)) for n in (24,64) for g in (.5,1.5) for m in ("D","N","M")]
    matrix += [("water",(n,h)) for n in (22,42) for h in (100,85)]
    matrix += [("heat",v) for v in thermal_inputs()]
    for i, (family, params) in enumerate(matrix):
        if family != "elec" or params[-1] == "M":
            yield f"{family}{i:03d}", family, params


def batches(job):
    name, kind, arg = job
    if kind == "micro":
        for block, g, mask, keys, _ in source(arg):
            yield block, Micro(g, mask, keys)
    elif kind == "paired":
        n, guard = arg
        for block in range(4):
            start = (817000 if n == 24 else 818000) + 8 * block
            keys = list(range(start, start+8))
            ds = make([graph(k, n) for k in keys], [guard]*8, goal_eval.WEIGHTS)
            ds.n, ds.keys, ds.count = n, keys * len(goal_eval.WEIGHTS), Counter()
            yield str(block), ds
    else:
        yield name, dict(elec=Electrical, water=Water, heat=Thermal)[kind](*arg)
