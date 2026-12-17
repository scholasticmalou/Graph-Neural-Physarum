"""C3 closeout: archived policy replay, same-input rule, offline direction witnesses."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import time

import numpy as np
from scipy.optimize import linprog
import torch

from .action_space import BUDGET
from .audit_marginal import inputs, model
from .c3_opportunity import factors
from .constraint_requests import Opportunity
from .decision_audit import C, TARGET
from .delayed import relay
from .policy_c3 import mv
from .prepare_c3 import digest
from .refresh_policy import Refresh
from .report_c3 import save

OUT = Path("finish")
TOL = 1.e-8
STEPS = (1, 7, 15)


@torch.no_grad()
def rollout(h, x, count, net, variant, capture=False):
    """Frozen D3 at any pair count. Alternatives are evaluated, never fed back."""
    from .response_price import credit
    s = Refresh(h, count=count)
    route = Opportunity.from_actions(-s.k, torch.ones_like(x))
    hidden = None
    pending = x.new_zeros((len(x), count))
    power = [x]
    alternatives = {}
    for t in range(1, 16):
        obs = s.observe(x)
        cap, plan, z = factors(s, x, obs)
        m = obs[2]
        required = s.u*obs[0][:, :count]
        w = (-(m+z)/.01).softmax(1)
        a = credit(m, z, required)
        v = relay(m, z, required, pending)
        if variant=="off":
            v = v*0
        if variant=="shift":
            v = v.roll(1, 1)
        def feedback(price):
            return mv(s.k.transpose(1, 2), price)
        def neural(b):
            score, memory = net(s.inputs(x, obs, plan, b), hidden)
            return score.sigmoid(), memory
        b = feedback(w+a+v)
        _, own, ext = plan
        rule = ext/(own+ext)*(.5-.5*b/(b.abs()+1/count))
        if capture and t in STEPS:
            alternatives[t] = torch.stack([cap, torch.ones_like(x), neural(feedback(w+a))[0],
                                            rule, neural(feedback(w))[0]], 1).numpy()
        if variant=="rule":
            use = rule
        elif variant=="all":
            use = torch.ones_like(x)
        elif variant in ("on", "off", "shift"):
            use, hidden = neural(b)
        else:
            raise ValueError(variant)
        gross = cap*use
        factor = BUDGET/gross.sum(1, True).clamp_min(BUDGET)
        pending = route.send(factor*use*(-b).relu())
        x = x-factor*gross
        power.append(x)
    return torch.stack(power, 1).numpy(), alternatives


def rates(h, power):
    direct = np.diagonal(h, axis1=-2, axis2=-1)
    g = h.copy()
    index = np.arange(h.shape[-1])
    g[..., index, index] = 0
    return np.log2(1+direct[..., None, :]*power/(1+power @ g.swapaxes(-1,-2)))


def match(cap, use, total):
    if total<=0:
        return np.zeros_like(use)
    # Exact proportional fill with upper caps. Zero preferences share residual last.
    weights = np.maximum(use, 1.e-30)
    lo = np.zeros((len(weights), 1))
    hi = 1/weights.min(1, keepdims=True)
    for _ in range(110):
        mid = .5*(lo+hi)
        under = (cap*np.minimum(mid*weights, 1.)).sum(1, keepdims=True)<total
        lo, hi = np.where(under, mid, lo), np.where(under, hi, mid)
    return cap*np.minimum(hi*weights, 1.)


def lp_direction(h, y, low, high, target):
    diag = np.diag(h)
    g = h-np.diag(diag)
    it = 1+g@y
    grad = (h.T@(1/(it+diag*y))-g.T@(1/it))/(np.log(2)*len(y))
    c = len(target)
    a = np.expm1(np.log(2)*target)/diag[:c]
    A = a[:, None]*g[:c]-np.eye(c, len(y))
    rhs = np.maximum(0., y[:c]-a*it[:c])
    result = linprog(-grad, A_ub=A, b_ub=rhs, A_eq=np.ones((1,len(y))), b_eq=[0.],
                     bounds=np.stack([np.minimum(low-y, 0.), np.maximum(high-y, 0.)], 1),
                     method="highs-ds", options={"primal_feasibility_tolerance":1.e-10,
                                                "dual_feasibility_tolerance":1.e-10})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x, -result.fun


def check(h, x, y, cap, candidates, c):
    base = rates(h, y[None])[0]
    rr = rates(h, candidates)
    legal = ((candidates>=x-cap-1e-10)&(candidates<=x+1e-10)).all(1)
    err = abs(abs(candidates-x).sum(1)-abs(y-x).sum())
    ok = (rr[:, :c]>=np.minimum(TARGET, base[:c])-TOL).all(1)
    ok &= ((base[:c]<TARGET-TOL)|(rr[:, :c]>=TARGET-TOL)).all(1)
    return legal & ok & (err<=TOL), rr.mean(1)-base.mean(), err


def one(job):
    graph, seed, possible, h, p, alts = job
    items = []
    for t in STEPS:
        x, y = p[t-1:t+1]
        cap, *other = alts[t]
        target = np.minimum(rates(h, y[None])[0, :C], TARGET)
        delta, linear = lp_direction(h, y, x-cap, x, target)
        total = abs(y-x).sum()
        vectors = np.vstack([x-match(cap, other, total),
                             y+np.exp2(-np.arange(5))[:,None]*delta])
        ok, gain, err = check(h, x, y, cap, vectors, C)
        assert err[:4].max()<=TOL
        best = np.where(ok & (gain>TOL), gain, 0.)
        i, j = best[:4].argmax(), 4+best[4:].argmax()
        row = dict(draw=graph, seed=seed, possible=int(possible), step=t, volume=total,
                   linear=linear, available=best[i], witness=best[j], matched_error=err[j],
                   caller=int(i) if best[i] else -1, trial=int(j-4) if best[j] else -1,
                   maxloss=max(0., float(-gain[j])))
        for k, key in enumerate(("uniform", "off", "rule", "no_credit")):
            row[key] = best[k]
            row[key+"_safe"] = int(ok[k])
        items.append((row, vectors[i] if best[i] else y, vectors[j] if best[j] else y))
    return items


def main():
    torch.set_num_threads(1)
    start = time.perf_counter()
    lock = inputs()
    OUT.mkdir(exist_ok=True)
    path = Path("held/draws.npz")
    assert digest(path)==json.loads(Path("held/finished.json").read_text())["fresh"]
    with np.load(path) as data:
        ids, stage, possible = data["ids"], data["stage"], data["feasible"]
        h, x = data["h"][ids], data["p"]
    meta = {"panel":digest(path), "lock":digest(Path("held/lock.json")),
            "protocol":digest(Path("experiments/protocols/GENFP_C3_DIRECTION_GATE_2026-12-17.md")),
            "script":digest(Path(__file__))}
    rule, _ = rollout(torch.from_numpy(h), torch.from_numpy(x), C, None, "rule")
    r = rates(h, rule)
    good = r[..., :C]>=TARGET-TOL
    assert not (good[:, :-1]&~good[:, 1:]).any()
    assert abs(np.diff(rule,axis=1)).sum(2).max()<=BUDGET+TOL
    assert rule.min()>=-1e-12 and rule.max()<=1+1e-12
    labels = {}
    for k, sel in (("A", (stage==0)&possible[ids]), ("full", stage==0),
                   ("B", stage==1), ("C", stage==2)):
        rr = r[sel].mean(2)
        labels[k] = dict(n=int(sel.sum()), recovered=int(good[sel,-1].all(1).sum()),
                         kept=int(good[sel].all((1,2)).sum()), rate=rr[:,-1].mean(),
                         gap=np.maximum(TARGET-r[sel,-1,:C],0).mean(),
                         gain=100*(rr[:,-1]/rr[:,0]-1).mean())
    print(labels, flush=True)
    meta["rule"] = labels
    np.savez_compressed(OUT/"rule.npz", power=rule)
    a = stage==0
    initial_h = h[a]
    rows, candidates, witnesses = [], [], []
    with ProcessPoolExecutor(max_workers=6) as pool:
        for seed in (0, 1):
            p, alts = rollout(torch.from_numpy(initial_h), torch.from_numpy(x[a]), C,
                              model(seed,"cpu",lock), "on", True)
            with np.load(f"held/fresh/relay_{seed}.npz") as src:
                err = abs(p-src["power"][a]).max()
                assert err<1e-7
                meta[f"replay_{seed}"] = float(err)
            jobs = ((i,seed,possible[i],initial_h[i],p[i],{t:alts[t][i] for t in STEPS})
                    for i in range(len(p)))
            for results in pool.map(one, jobs, chunksize=8):
                for row, v, w in results:
                    rows.append(row)
                    candidates.append(v)
                    witnesses.append(w)
            print(seed,len(rows),flush=True)
    save(OUT/"direction.csv", rows)
    np.savez_compressed(OUT/"witnesses.npz", candidates=candidates, witnesses=witnesses)
    meta["seconds"] = time.perf_counter()-start
    meta["hashes"] = {k:digest(OUT/k) for k in ("direction.csv","witnesses.npz","rule.npz")}
    (OUT/"pin.json").write_text(json.dumps(meta,indent=2))


if __name__=="__main__":
    main()
