"""Frozen X23: separate incomplete propagation from finite-step redistribution."""
import csv
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, os.environ["GENFP_X21"])
import p2_x21_replay as prev
from p2_x21_replay import torch, np, old, ops, read, save, sha, pin, close, subset, margins

X22 = Path(os.environ["GENFP_X22"])
SPEC = ROOT/"GENFP_MICRO_REBALANCE_2026-12-16.md"
DEST = ROOT/"audit"


def lock():
    a, b = prev.DEST/"complete.json", X22/"release/complete.json"
    pin(a, "fa29987df0afdc3e6889f180e85d65f6078cb27e63b28fe6c7fa67a3cb8d8272")
    pin(b, "abd2ba6ff81f184a75bbc1d14f8285af8734bf9f2853e6a68fb8a8c65ffa1324")
    assert read(a)["lock"] == prev.lock() and __debug__
    return dict(code=sha(Path(__file__)), spec=sha(SPEC), x21=sha(a), x22=sha(b))


def bind_joint(task):
    tag, side, seed = task
    key = f"joint{seed}_" + (side if tag == 300 else "small")
    name = f"{tag}_{side}"
    job = X22/"release"/(key+".json")
    pin(job, read(X22/"release/complete.json")["jobs"][key])
    field = read(job)["fields"][name]
    raw = X22/"fields"/f"{key}_{name}.npz"
    pin(raw, field["raw"])
    with ops.count() as setup:
        graphs, info = prev.prev.get_graphs(tag)
    g, _, occ = graphs[side]
    assert info["keys"] == field["history"] and (not side == "event" or info["events"] == field["events"])
    with np.load(raw) as data:
        z = {k: data[k] for k in ("ok", "x", "P", "G", "Q", "power")}
    ok = z["ok"]
    drop = ok[:-1] & ~ok[1:]
    rt, rj = np.where(drop & (drop.cumsum(0) == 1))
    st, sj = np.where(ok[:-1] & ok[1:])
    src = dict(raw=field["raw"], setup=dict(setup))
    if not len(rt):
        return [], None, None, None, src
    assert len(st) >= len(rt)
    def before(t, j):
        flow = ops.Flow(subset(g, torch.from_numpy(j)))
        return margins(flow, torch.from_numpy(z["Q"][t,j])).amin(1).numpy()
    gap = abs(np.arcsinh(before(rt, rj)[:, None]/.02) - np.arcsinh(before(st, sj)[None]/.02))
    ii, jj = linear_sum_assignment(gap + 1e-6*abs(rt[:, None]-st[None]))
    steps = np.column_stack((rt[ii], st[jj])).ravel()
    ids = np.column_stack((rj[ii], sj[jj])).ravel()
    records = []
    for k, (t, j) in enumerate(zip(steps, ids)):
        ev = info["events"][j] if side == "event" else None
        graph = info["keys"][ev["graph_idx"] if ev else j]
        records.append(dict(pair=f"{name}_{seed}_{k//2}", group="stable" if k%2 else "first",
                            batch=tag, side=side, seed=seed, graph=graph, t=int(t+1), j=int(j),
                            occluded=ev["occluded_edge"] if ev else ""))
    d = {prefix+k: torch.from_numpy(z[k][steps+offset, ids]) for k in z if k != "ok"
         for prefix, offset in [("", 0), ("next_", 1)]}
    j = torch.from_numpy(ids)
    return records, subset(g, j), None if occ is None else occ[j], d, src


def actions(cohort, name, records, d):
    x = d["x"]
    if cohort == "joint":
        for fraction in (1., .5):
            yield ("original" if fraction == 1 else "R", fraction % 1, torch.arange(len(x)),
                   x + fraction*(d["next_x"]-x), None)
        return
    csv_path = prev.DEST/(name+".csv")
    receipt = csv_path.with_suffix(".json")
    pin(receipt, read(prev.DEST/"complete.json")["jobs"][name])
    pin(csv_path, read(receipt)["csv"])
    pos = {(r["pair"], r["group"]): i for i, r in enumerate(records)}
    groups = defaultdict(list)
    with csv_path.open(newline="") as fp:
        for row in csv.DictReader(fp):
            groups[row["arm"], float(row["param"])].append(row)
    # A whole volume-matched arm can be unreachable, e.g. N300 seed 0, V(-1).
    required = {("original", 0.)} | {("R", r) for r in prev.RADIUS}
    required |= {(a,q) for a in ("Q","Qfix") for q in prev.QUOTA}
    assert all(len(groups[k]) == len(records) for k in required)
    for a, skipped in read(receipt)["skipped"].items():
        assert sum(len(records)-len(groups.get((a,q), ())) for q in prev.QUOTA) == skipped
    assert sum(map(len,groups.values())) == read(receipt)["cost"]["equilibria"]
    for (arm, param), rows in groups.items():
        ids = torch.tensor([pos[r["pair"], r["group"]] for r in rows])
        assert len(ids.unique()) == len(rows)
        for i, row in zip(ids.tolist(), rows):
            assert all(records[i][k] == row[k] for k in ("graph","t","j","occluded"))
        theta, rate = [x.new_tensor([float(r[k]) for r in rows]) for k in ("quota", "rate")]
        p = old.settle(d["source"][ids], d["full"][ids], d["raw"][ids], theta)
        yield arm, param, ids, x[ids] + rate[:,None]*(p-x[ids]), rows


def conduct(g, occ, diam):
    if occ is not None:
        diam = torch.where(occ & g.edge_mask, (.05*diam).clamp_min(1.5), diam)
    return ops.physics.conductance_nl_min_mmhg(diam, g.lengths, g.hematocrit, g.edge_mask,
                                              in_vivo=g.in_vivo)[0]


def tangent(g, occ, x):
    # Entrywise dG/dx; evaluate both one-sided derivatives at all constitutive kinks.
    with torch.enable_grad():
        diam = g.coordinates().to_native(x)
        slopes = []
        for sign in [-1., 1.]:
            a = (diam*(1+sign*1e-12)).requires_grad_()
            der, = torch.autograd.grad(conduct(g, occ, a).sum(), a)
            slopes.append((der*diam/x.masked_fill(~g.edge_mask, 1.)/g.coordinates().exponent).detach())
    return slopes


def factor(flow, g0):
    b, n = flow.free.shape
    mat = g0.new_zeros(b, n, n)
    i = torch.arange(b)[:,None]
    for u, v in [(flow.u,flow.v), (flow.v,flow.u)]:
        mat.index_put_((i,u,v), -g0, accumulate=True)
    mat *= flow.free[:,None] & flow.free[:,:,None]
    mat.diagonal(dim1=1, dim2=2).copy_(flow.net(g0, degree=True).masked_fill(~flow.free, 1.))
    chol, code = torch.linalg.cholesky_ex(mat)
    assert not code.any()
    return chol


def check_examples():
    # A single anchored tree has no redistributive mode; parallel edges do.
    for B, g, d in [(np.array([[1.,-1.],[0.,1.]]), np.array([2.,3.]), np.array([1.,1.])),
                    (np.array([[1.,1.]]), np.array([2.,3.]), np.array([1.,1.]))]:
        def project(c, p):
            return p - c*(B.T @ np.linalg.solve((B*c) @ B.T, B @ p))
        b = d*np.array([1.,0.])
        h = project(g,b)
        truth = project(g+b,b)
        if len(B)==2:
            np.testing.assert_allclose([truth,h], 0., atol=1e-12)
        else:
            np.testing.assert_allclose([truth[0],h[0]], [.5,.6])
    prev.tests()


@torch.no_grad()
def run(task):
    torch.set_num_threads(1)
    cohort, tag, side, seed = task
    name = f"{tag}_{side}_{seed}"
    path = DEST/f"{cohort}_{name}.csv"
    receipt = path.with_suffix(".json")
    sig = lock()
    if receipt.exists():
        meta = read(receipt)
        assert meta["sig"] == sig
        pin(path, meta["csv"])
        return meta
    start = perf_counter()
    if cohort == "direct":
        records = prev.select_rows(tag, side, seed)
        g, occ, d, src = prev.bind(tag, side, seed, records, prev.load(seed))
        prev.packet(records, d, g, ops.Flow(g))
    else:
        records, g, occ, d, src = bind_joint((tag, side, seed))
    if not records:
        return dict(name=path.stem, states=0, rows=0, src=src, sig=sig)
    f0 = ops.Flow(g)
    targets = margins(f0, d["next_Q"]).argmin(1, keepdim=True)
    d["dP"] = f0.drop(d["P"])
    assert (margins(f0,d["Q"]).amin(1)>=0).all()
    close(d["Q"], d["G"]*d["dP"])
    close(d["G"], conduct(g,occ,g.coordinates().to_native(d["x"])))
    timings = defaultdict(float)
    checks = defaultdict(float)
    t0 = perf_counter()
    chol = factor(f0, d["G"])
    timings["factor"] = perf_counter()-t0
    slopes = tangent(g,occ,d["x"])
    assert all(torch.isfinite(z).all() for z in slopes)
    results = []
    def gate(key, a, b, tol=1e-8):
        err = ((a-b).abs()/(1+b.abs())).max().item()
        assert np.isfinite(err) and err < tol, (name, key, err)
        checks[key] = max(checks[key], err)
    with ops.count() as budget:
        for arm, param, ids, y, archived in actions(cohort,name,records,d):
            gg = subset(g,ids)
            mask = None if occ is None else occ[ids]
            flow, co = ops.Flow(gg), gg.coordinates()
            co.require_feasible(y)
            x, g0, q, dp = [d[k][ids] for k in ("x","G","Q","dP")]
            t0 = perf_counter()
            legacy = old.parent.realized_preview(flow, gg, co, x, y, dict(G=g0, dP=dp, Q=q))
            timings["old"] += perf_counter()-t0
            t0 = perf_counter()
            g1 = conduct(gg, mask, co.to_native(y))
            b = (g1-g0)*dp
            local = flow.response(g0,b)
            timings["local"] += perf_counter()-t0
            bt = (y-x)*torch.where(y<x,slopes[0][ids],slopes[1][ids])*dp
            t0 = perf_counter()
            rhs = torch.stack((flow.net(b),flow.net(bt)),dim=-1)
            ph, pt = torch.cholesky_solve(rhs, chol[ids]).unbind(-1)
            h, tangent_q = b-g0*flow.drop(ph), bt-g0*flow.drop(pt)
            timings["global_two_rhs"] += perf_counter()-t0
            candidates = dict(old=legacy, S=q+local, H=q+h, T=q+tangent_q)
            mm = {k: margins(flow,v) for k,v in candidates.items()}
            # Truth first enters below. Neither candidate selection nor preview sees the re-solved field.
            t0 = perf_counter()
            actual = ops.solved(gg, co, mask, y)
            timings["truth"] += perf_counter()-t0
            real_q = actual["Q"]
            close(actual["G"],g1)
            change = real_q-q
            gate("free_balance",flow.net(h),torch.zeros_like(ph))
            gate("truth_balance",flow.net(change),torch.zeros_like(ph))
            res = flow.net(local)
            inv = g0.masked_fill(~flow.edge,1.).reciprocal()
            energy = lambda z: (z.square()*inv).sum(1)
            prop, finite = energy(h-local), energy(change-h)
            gate("orthogonal",energy(change-local),prop+finite)
            gate("residual_energy",prop,(res*(ph-flow.approx(g0,rhs[:,:,0]))).sum(1))
            dp1 = flow.drop(actual["P"])
            gate("finite_identity",change-h,(g1-g0)*(dp1-dp)+g0*(dp1-dp+flow.drop(ph)))
            mm["truth"] = margins(flow,real_q)
            gain = 1 - actual["dissipation"]*ops.POWER/d["power"][ids]
            assert torch.equal(mm["truth"].amin(1)>=0,actual["cap_feasible"])
            if arm == "original":
                close(y,d["next_x"][ids],2e-12)
                close(real_q,d["next_Q"][ids])
                close(gain,1-d["next_power"][ids]/d["power"][ids])
            if archived:
                for k, column in zip(("old","S","truth","gain"),("estimated","adjusted","margin","gain")):
                    v = gain if k=="gain" else mm[k].amin(1)
                    gate("archive_"+k,v,x.new_tensor([float(r[column]) for r in archived]),2e-9)
            rows = dict(gain=gain, prop=prop, finite=finite, tv=ops.tv(x,y),
                        start=margins(flow,q).amin(1),target=targets[ids,0],
                        ratio=(g1/g0.masked_fill(~flow.edge,1.)-1).abs().masked_fill(~flow.edge,0).amax(1))
            for k, val in mm.items():
                rows[k] = val.amin(1)
                rows[k+"_i"] = val.gather(1,targets[ids])[:,0]
            assert all(torch.isfinite(z).all() for z in rows.values())
            for j,i in enumerate(ids.tolist()):
                rec = records[i]
                if arm=="original":
                    assert (rec["group"]=="first")==bool(rows["truth"][j]<0)
                results.append(dict(cohort=cohort, **{k:rec[k] for k in
                                    ("pair","group","batch","side","seed","graph","j","occluded","t")},
                                    arm=arm,param=param,**{k:v[j].item() for k,v in rows.items()}))
    assert budget["equilibria"] == budget["all_systems"] == len(results) and not budget["adjoints"]
    with path.open("w",encoding="utf8",newline="") as out:
        writer = csv.DictWriter(out,fieldnames=results[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    meta = dict(name=path.stem, states=len(records), rows=len(results), src=src, sig=sig,
                checks=dict(checks), budgets=dict(budget), factors=len(records), rhs=len(results)*2,
                seconds=perf_counter()-start,timing=dict(timings),csv=sha(path))
    save(receipt,meta)
    print(path.stem,len(records),len(results),flush=True)
    return meta


def main():
    start = perf_counter()
    torch.set_num_threads(1)
    sig = lock()
    check_examples()
    DEST.mkdir(exist_ok=True)
    assert not (DEST/"complete.json").exists()
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = list(pool.map(run, [(c,*t) for c in ("direct","joint") for t in prev.TAGS]))
    assert len(jobs)==24 and sig==lock()
    for j in jobs:
        assert j["sig"] == sig
        if j["rows"]:
            pin(DEST/(j["name"]+".csv"), j["csv"])
    assert sum(j["rows"] for j in jobs[:12])==14685
    save(DEST/"complete.json",dict(sig=sig, jobs=jobs, elapsed=perf_counter()-start,
                                  python=sys.version, torch=str(torch.__version__),numpy=np.__version__))
    print("PASS",sum(j["rows"] for j in jobs),sha(DEST/"complete.json"))


if __name__=="__main__":
    main()
