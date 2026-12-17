"""C3-M: prefix accounting, constrained oracle and offline readouts; no policy updates."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .decision_audit import C, TARGET
from .prepare_c3 import digest
from .report_c3 import save

NAMES = ("recovered", "gap", "utility")
VIEWS = "NRHI"
TOL = 1.e-8


def decompose(y):
    # y: (..., 8 interventions, metrics)
    a, b, c, d, e, f, g, h = np.moveaxis(y, -2, 0)
    action = ((b-a)+(d-c))/2
    memory = ((c-a)+(d-b))/2
    direction = ((f-e)+(h-g))/2
    return {"net": d-a, "direction": direction, "size": action-direction, "write": memory}


def rank_mass(positive, negative, score):
    """Comparable mass and correctly ranked mass; ties contribute half."""
    _, ids = np.unique(score, return_inverse=True)
    pos = np.bincount(ids, weights=positive.astype(float))
    neg = np.bincount(ids, weights=negative)
    return pos.sum()*neg.sum(), pos @ (np.cumsum(neg)-.5*neg)


def fit(x, positive, expense):
    mu = x.mean(0)
    std = x.std(0)
    std[std<1e-12] = 1.
    design = (x-mu)/std
    y = positive.astype(float)
    negative = expense*(1-y)
    assert y.sum()>0 and negative.sum()>0
    weight = .5*(y/y.sum()+negative/negative.sum())

    def objective(w):
        z = design @ w[:-1]+w[-1]
        loss = weight @ (np.logaddexp(0., z)-y*z) + .0005*(w[:-1] @ w[:-1])
        residual = weight*(expit(z)-y)
        return loss, np.r_[design.T @ residual + .001*w[:-1], residual.sum()]

    result = minimize(objective, np.zeros(design.shape[1]+1), jac=True, method="L-BFGS-B",
                      options={"maxiter": 1000, "ftol": 1e-13, "gtol": 1e-9})
    assert result.success, result.message
    w = result.x
    logit = design @ w[:-1]+w[-1]
    cutoff = np.quantile(logit[positive], .05, method="lower")
    return dict(mean=mu.tolist(), std=std.tolist(), coef=w.tolist(), cutoff=float(cutoff))


def readouts(dataset, root):
    weights, rows = {}, []
    for level in VIEWS:
        for label, data in dataset.items():
            x, fields, effect, possible = data
            active = x[..., fields.index("H_top")] > 0
            selected = [i for i, name in enumerate(fields) if VIEWS.index(name[0])<=VIEWS.index(level)]
            design = x[..., selected][active]
            target = effect[..., 0][active]>0
            expense = np.maximum(0., -effect[..., 2][active])
            if label=="train":
                weights[level] = dict(**fit(design, target, expense), fields=[fields[i] for i in selected])
            par = weights[level]
            assert [fields[i] for i in selected] == par["fields"]
            w = np.array(par["coef"])
            score = ((design-par["mean"])/par["std"]) @ w[:-1]+w[-1]
            chosen = score>=par["cutoff"]
            negative = expense*(~target)
            time = np.broadcast_to(np.arange(active.shape[-1]), active.shape)[active]
            feasible = np.broadcast_to(possible[None, :, None], active.shape)[active]
            for name, scope in (("all", np.ones_like(target)), ("feasible", feasible)):
                def masses(index):
                    return rank_mass(target[index], negative[index], score[index])
                denom, correct = masses(scope)
                same, good = np.sum([masses(scope & (time==t)) for t in np.unique(time)], axis=0)
                take = chosen & scope
                # Post-hoc audit: rejected rate expense can still buy real service.
                omitted = ~chosen & scope
                service_gain = effect[..., 1][active] < -TOL
                rows.append(dict(panel=label, level=level, group=name, n=int(scope.sum()),
                                 positives=int(target[scope].sum()), retained=int(target[take].sum()),
                                 recall=target[take].sum()/target[scope].sum(),
                                 cost_avoided=1-negative[take].sum()/negative[scope].sum(),
                                 all_positive_cost=expense[target & scope].sum(),
                                 gross_other_cost=negative[scope].sum(),
                                 omitted_cost=negative[omitted].sum(),
                                 buys_service=negative[omitted & service_gain].sum(),
                                 omitted_gap_delta=effect[..., 1][active][omitted].sum(),
                                 net=int(effect[..., 0][active][take].sum()),
                                 auc=correct/denom, same_auc=good/same))
    (root/"readouts.json").write_text(json.dumps(weights, indent=2))
    save(root/"readouts.csv", rows)


def rates_for_prefix(h, power):
    cross = h.copy()
    index = np.arange(h.shape[-1])
    cross[:, index, index] = 0
    noise = 1+np.einsum("bij,sbtj->sbti", cross, power, optimize=False)
    rates = np.log2(1+power*h.diagonal(axis1=1, axis2=2)[None, :, None]/noise)
    gap = np.maximum(TARGET-rates[..., :C], 0.)
    ok = (gap.max(-1)<=TOL).astype(float)
    return np.stack((ok, gap.mean(-1), rates.mean(-1)), -1), gap


def oracle(prefix, deficits):
    """The zero-based index 0 means one relay step (equivalent to D2)."""
    ok = prefix[..., 0] >= prefix[..., -1:, 0]
    avg = ok & (prefix[..., 1] <= prefix[..., -1:, 1]+TOL)
    safe = avg & (deficits <= deficits[..., -1:, :]+TOL).all(-1)
    utility = prefix[..., 2]
    out = {}
    for name, allowed in (("delivery", ok), ("mean_gap", avg), ("each", safe)):
        best = np.where(allowed, utility, -np.inf).argmax(-1)
        gain = np.take_along_axis(utility, best[..., None], -1)[..., 0] - utility[..., -1]
        assert (gain>=0.).all()
        out[name] = (best+1, gain)
    return out


def bootstrap(values):
    # One observation per draw, with seeds averaged before paired resampling.
    means = values.mean(0)
    rng = np.random.default_rng(1731010)
    return np.concatenate([means[rng.integers(len(means), size=(250, len(means)))].mean(1)
                           for _ in range(40)])


def summary(label, possible, deltas, prefix, best, data):
    all_rows, stats, ideal, stages = data
    effects = deltas["net"]
    for group, sel in (("full", np.ones_like(possible)), ("feasible", possible),
                       ("infeasible", ~possible)):
        for name, values in deltas.items():
            d = values[:, sel].sum(2)
            y = bootstrap(d)
            for k, metric in enumerate(NAMES):
                lo, hi = np.quantile(y[:, k], [.025, .975])
                stats.append(dict(panel=label, group=group, part=name, metric=metric, n=sel.sum(),
                                  total=d[..., k].sum(), mean=d[..., k].mean(), low=lo, high=hi,
                                  seed0=d[0,:,k].mean(), seed1=d[1,:,k].mean()))
        for name, (ks, gain) in best.items():
            values = gain[:, sel]
            lo, hi = np.quantile(bootstrap(values), [.025, .975])
            ideal.append(dict(panel=label, group=group, control=name,
                              mean=values.mean(), low=lo, high=hi, n=values.size,
                              count=int((values>TOL).sum()), seed0=values[0].mean(),
                              seed1=values[1].mean()))
        for t in range(effects.shape[2]):
            r = effects[:, sel, t]
            stages.append(dict(panel=label, group=group, t=t+1, plus=(r[..., 0]>0).sum(),
                               minus=(r[..., 0]<0).sum(), recovery=r[..., 0].sum(),
                               gap=r[..., 1].mean(), utility=r[..., 2].mean()))
    for seed, draw in np.ndindex(prefix.shape[:2]):
        first, last = prefix[seed, draw, [0, -1]]
        row = dict(panel=label, seed=seed, draw=draw, possible=int(possible[draw]),
                   off=first[0], on=last[0], off_rate=first[2], on_rate=last[2])
        for key, part in deltas.items():
            for k, metric in enumerate(NAMES):
                row[key+"_"+metric] = part[seed, draw, :, k].sum()
        for name, (ks, gain) in best.items():
            row[name+"_k"], row[name+"_gain"] = ks[seed,draw], gain[seed,draw]
        all_rows.append(row)


def analyze(root, label, panel, data):
    records = []
    for seed in (0, 1):
        path = root/f"{label}_{seed}.npz"
        assert digest(path)==json.loads(path.with_suffix(".json").read_text())["sha"]
        with np.load(path) as stored:
            records.append(dict(stored))
    with np.load(panel) as draws:
        h, flags = draws["h"], draws["feasible"]
    for record in records:
        np.testing.assert_array_equal(record["possible"], flags)
        np.testing.assert_array_equal(record["fields"], records[0]["fields"])
    p = np.stack([s["power"] for s in records])
    for rec in records:
        assert np.max(np.abs(rec["path"][:,1:]-rec["path"][:,:-1]).sum(-1)) <= 10+1.e-9
        np.testing.assert_allclose(rec["path"][:, -1], rec["power"][:, -1], atol=1.e-7, rtol=0)
        vol = rec["volume"]
        common = np.minimum(vol[..., 0], vol[..., 1])
        np.testing.assert_allclose(vol[..., 4:], np.repeat(common[..., None], 4, axis=-1),
                                   atol=1.e-11, rtol=0)
    assert p.min()>=-1.e-10 and p.max()<=1+1.e-10
    prefix, deficits = rates_for_prefix(h, p)
    y = np.stack([s["outcome"] for s in records])
    np.testing.assert_allclose(prefix[:, :, :-1], y[..., 0, :], atol=1e-8, rtol=0)
    np.testing.assert_allclose(prefix[:, :, 1:], y[..., 3, :], atol=1e-8, rtol=0)
    deltas = decompose(y)
    np.testing.assert_allclose(sum(deltas[k] for k in ("write", "size", "direction")),
                               deltas["net"], atol=1.e-12, rtol=0)
    np.testing.assert_allclose(prefix[:, :, -1]-prefix[:, :, 0], deltas["net"].sum(2),
                               atol=1e-7, rtol=0)
    best = oracle(prefix, deficits)
    summary(label, flags, deltas, prefix, best, data)
    return np.stack([s["evidence"] for s in records]), list(records[0]["fields"]), deltas["net"], flags


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("old", type=Path)
    args = cli.parse_args()
    root = args.root/"marginal"
    panels = dict(train=args.old/"data/train.npz", valid=args.old/"data/valid.npz",
                  replay=args.root/"held/draws.npz")
    data = ([], [], [], [])
    dataset = {label:analyze(root, label, path, data) for label, path in panels.items()}
    readouts(dataset, root)
    for name, rows in zip(("samples", "effects", "oracle", "times"), data):
        save(root/f"{name}.csv", rows)
    counts = {label:len(info[-1])*2 for label, info in dataset.items()}
    stamp = dict(seed_draws=counts, pairs=sum(counts.values())*14,
                 branch_endpoints=sum(counts.values())*14*8,
                 suffix_observations=sum(counts.values())*8*sum(range(1, 15)),
                 script=digest(Path(__file__)), gate=digest(root/"gate.json"),
                 reports={p.name:digest(p) for p in [*root.glob("*.csv"), root/"readouts.json"]})
    (root/"summary.json").write_text(json.dumps(stamp, indent=2))
    print("Verified prefix endpoints, decomposition and archived power; wrote", root)
