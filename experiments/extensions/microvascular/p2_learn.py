"""P2-X3: continuous acceptance on frozen shared/conditional proposals."""
from pathlib import Path
import sys

import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
X2 = ROOT.parent / "bioai_micro_x2_20261215_Tn21o0"
sys.path.insert(0, str(X2))
from p2_x2 import (base, old, load, sha, state, read, save, Flow, nominal, tv, allocate,
                   check_mass, targets, propose, solved, compress, count, sign_secant,
                   frozen, validate, SEEDS, SPLITS, GATE, PREV, POWER)
from p2_x2_gate import confirm

PLAN = ROOT / "GENFP_MICRO_LEARN_2026-12-15.md"
ARMS = ("h", "sq")
WEIGHTS = ("49b59852c52b4d72dd616261ee6624a235bba616c4ba848f38e34205e5c1b673",
           "a06f8bbe279848293c4837947aaa247c21155d46533474e9631fb005af04534f")


def signature():
    archive = X2 / "finished.json"
    assert sha(archive) == "54db40594bccff012dc0b4426cf52aec1da448ab8cc12530cf387ab46e8a4e2e"
    assert read(archive)["lock"]["signature"] == confirm()
    for seed, value in enumerate(WEIGHTS):
        assert sha(GATE / f"damage_gated{seed}" / "e24.pt") == value
    return dict(protocol=sha(PLAN), code=sha(Path(__file__)), x2=sha(archive), weights=list(WEIGHTS))


def policy(seed):
    assert seed in SEEDS
    m = load("damage_gated", seed)
    assert not m.training and not any(p.requires_grad for p in m.parameters())
    assert sum(p.numel() for p in m.parameters()) == 26707
    return m


class Acceptance(nn.Module):
    def __init__(self):
        super().__init__()
        self.object = nn.Sequential(nn.Linear(6, 16), nn.SiLU())
        self.merge = nn.Sequential(nn.Linear(18, 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.merge[-1].weight)
        nn.init.zeros_(self.merge[-1].bias)
        self.register_buffer("scales", torch.tensor([.20, .05, .20, .20, .05, .05],
                                                     dtype=torch.double))
        assert sum(p.numel() for p in self.parameters()) == 433

    def encode(self, items, weights, gain, mass):
        assert items.shape == (*weights.shape, 6) and gain.shape == mass.shape == weights.shape[:1]
        latent = self.object(items / torch.hypot(items, self.scales))
        pooled = (latent * weights[..., None]).sum(1)
        pair = torch.stack((gain, mass), 1)
        return torch.cat((pooled, pair / torch.hypot(pair, pair.new_tensor([.05, .01]))), 1)

    def forward(self, items, weights, gain, mass):
        return self.merge(self.encode(items, weights, gain, mass)).squeeze(1).sigmoid()


def head(seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(121500 + seed)
        return Acceptance().double()


def batch_source(seed):
    tr, cache = base.data(), base.events()
    prior = read(GATE / f"damage_gated{seed}" / "history.json")
    plan = base.batch_plan(seed, "damage_cond")
    assert len(prior) == len(plan) == 192
    for i, (ids, rate) in enumerate(plan):
        g, mask = base.material_batch(tr, cache, "damage_cond", i, ids)
        event = [] if mask is None else mask[:4].nonzero().tolist()
        assert (i, ids.tolist(), rate, event) == tuple(prior[i][k] for k in ("step", "ids", "lr", "event"))
        yield dict(step=i, ids=ids.tolist(), lr=5 * rate, event=event,
                   damaged=0 if mask is None else int(mask.sum())), g, mask


def objects(flow, current, qs, qf, previous):
    m, ms, mf = [((q.abs() - flow.min) / flow.scale).masked_fill(~flow.cap, 0.)
                 for q in (current, qs, qf)]
    trend = torch.zeros_like(m) if previous is None else m - previous
    return torch.stack((m, trend, ms, mf, mf - ms, mf - m), -1)


def forecast(flow, g, co, x, sol, s, f):
    G, q0 = sol["G"], sol["Q"]
    gx = nominal(g, co, x)
    safe = gx.masked_fill(~flow.edge, 1.)
    factor = G * sol["dP"] / safe

    def trial(z):
        gz = nominal(g, co, z)
        pulse = (gz - gx) * factor
        q = q0 + flow.response(G, pulse)
        conduct = (G * gz / safe).masked_fill(~flow.edge, 1.)
        assert (conduct > 0).all()
        power = (q.square() / conduct).masked_fill(~flow.edge, 0.).sum(1)
        return pulse, q, power

    us, qs, ps = trial(s)
    uf, qf, pf = trial(f)
    gain = 2 * (ps - pf) / torch.where(ps + pf > 0, ps + pf, 1.)
    return qs, qf, uf - us, gain


def decision(net, arm, flow, g, co, x, sol, s, f, previous):
    assert arm in ARMS
    q = sol["Q"]
    qs, qf, pulse, gain = forecast(flow, g, co, x, sol, s, f)
    _, w, info = targets(flow, q, qs, qf)
    info.pop("rho")  # The previous dose formula and its gate are not head inputs.
    items = objects(flow, q, qs, qf, previous)
    theta = net(items, w, gain, tv(s, f))
    assert torch.isfinite(theta).all() and ((theta >= 0) & (theta <= 1)).all()
    if arm == "sq":
        l = w * sign_secant(qf, qs) / flow.scale
        credit = pulse * flow.transpose(sol["G"], l, False)
        residual = (credit.sum(1) - (l * (qf - qs)).sum(1)).abs()
        assert residual.max() < 1.e-8
        y = allocate(s, f, credit, theta, soft=True)
        info.update(credit=credit, residual=residual)
    else:
        y = (1. - theta[:, None]) * s + theta[:, None] * f
        y = torch.where((tv(s, f) == 0)[:, None], s, y)
    info.update(check_mass(y, s, f, theta), weight=w, features=items, gain=gain,
                source=s, full=f, qs=qs, qf=qf)
    return y, info


def rollout(m, net, arm, g, mask, trace=False):
    flow, co, top = Flow(g), g.coordinates(), base.topology(g)
    x, h, previous = old.start(g), None, None
    records, controls, power, penalty, feasible = [], [], [], [], []
    for t in range(16):
        sol = solved(g, co, mask, x)
        p, obj = base.metric(sol, g)
        power.append(p)
        feasible.append(sol["cap_feasible"])
        if trace:
            records.append(dict(x=x, power=p, obj=obj, beta=base.boundary(g, sol),
                                **{k:sol[k] for k in ("Q", "P", "G", "cap_deficit")}))
        if t:
            penalty.append(base.pressure(g, sol))
        if t == 15:
            break
        s, f, h = propose(m, g, top, co, x, sol, h)
        x, row = decision(net, arm, flow, g, co, x, sol, s, f, previous)
        # Keep both the per-target trend and the full material/hidden-state graph live.
        previous = row["features"][..., 0]
        controls.append(row)
    p = torch.stack(power)
    e, gap, ok = (p[1:] / p[0]).log(), torch.stack(penalty), torch.stack(feasible)
    assert torch.equal(gap == 0., ok[1:]) and torch.isfinite(e).all() and torch.isfinite(gap).all()
    return e, gap, ok, controls, records


def check_ledger(ledger, n):
    assert ledger["all_systems"] == ledger["equilibria"] == 16 * n
    assert ledger["adjoints"] == 0 and ledger["peak_mass"] < 1.e-8
