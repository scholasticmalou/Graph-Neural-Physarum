"""C1: independent synthetic audit of object feedback and wireless QoS feasibility."""

import csv
import hashlib
import json
import platform
from itertools import combinations
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import linprog
from scipy.special import softmax

SEED = 16192026
TARGET = 1.5
COUNT = 128
C = 50
GAMMA = 2**TARGET - 1
PROTOCOL = Path("experiments/protocols/GENFP_COORDINATION_C1_2026-12-16.md")


def matrices(eps):
    k = np.array([[.5, 0., .5], [.5, 1., 0.]])
    a = (1 - eps) * k + .45 * eps
    return a, a[:, [1, 0, 2]]


def feedback(k, x, d, temperature):
    w = softmax((.45 - k @ (x + d)) / temperature)
    return k.T @ w


def binding():
    x = np.array([.25, .25, .5])
    d = np.array([.1, .1, -.2])
    y = np.array([.8, .08, .12])
    out = []
    for eps in (0., .2, .9):
        a, b = matrices(eps)
        np.testing.assert_allclose(a @ x, b @ x)
        np.testing.assert_allclose(a @ d, b @ d)
        np.testing.assert_allclose(a.sum(0), b.sum(0))
        for sign, k in ((1, a), (-1, b)):
            before = feedback(k, x, d * 0, .1)
            after = feedback(k, x, d, .1)
            gap = after[0] - after[1]
            np.testing.assert_allclose(before[0], before[1], atol=1e-14)
            np.testing.assert_allclose(gap, sign * .5 * (1-eps) * np.tanh(1-eps))
            action = y if gap > 0 else y[[1, 0, 2]]
            assert (k @ action >= .45).all() and (k @ action[[1, 0, 2]] < .45).any()
            out.append(dict(epsilon=eps, case="A" if sign == 1 else "B",
                            before_gap=before[0]-before[1], after_gap=gap,
                            chosen_margin=(k @ action - .45).tolist()))
    return out


def paired_gains(rng):
    cells = np.indices((10, 10)).reshape(2, -1).T + .5
    layout = (rng.permutation(cells) + rng.uniform(-.05, .05, (100, 2))) / 10
    angle = rng.uniform(0., 2 * np.pi, 100)
    radii = np.sqrt(rng.uniform(20**2, 60**2, 100))
    offset = radii[:, None] * np.column_stack([np.cos(angle), np.sin(angle)])
    shadow = rng.normal(0., 7., (100, 100))
    noise = 20e6 * 10**((-174-30)/10)
    for side in (2000, 1500):
        tx = layout * side
        rx = tx + offset
        distance = np.linalg.norm(rx[:, None, :] - tx[None, :, :], axis=2)
        assert distance.min() >= 20 and rx.min() > 0 and rx.max() < side
        loss = 39 + 20 * np.log10(distance * np.maximum(1., distance/100)) + shadow
        yield side, 1e-3 * 10**(-loss/10) / noise


def interference(h):
    d = h.copy()
    np.fill_diagonal(d, 0.)
    return d


def rate_response(h, power):
    """Return exact rates and their resource-to-receiver Jacobian, in Rx-by-Tx order."""
    other = interference(h)
    base = 1 + other @ power
    signal = h.diagonal() * power
    rates = np.log1p(signal/base) / np.log(2.)
    jac = (h / (base + signal)[:, None] - other / base[:, None]) / np.log(2.)
    return rates, jac


def qos(h, count):
    """Minimum power on controlled links is u + f @ p_C + g @ p_U."""
    u = GAMMA / h.diagonal()[:count]
    cross = u[:, None] * interference(h)[:count]
    return u, cross[:, :count], cross[:, count:]


def eliminate(u, f, g):
    rho = float(np.abs(np.linalg.eigvals(f)).max())
    if rho >= 1:
        return rho, None, None
    result = np.linalg.solve(np.eye(len(u)) - f, np.column_stack((u, g)))
    assert result.min() >= -1e-10
    return rho, result[:, 0], result[:, 1:]


def direct_lp(h, count):
    # Assemble independently from SINR, without the partition or inverse.
    rows = GAMMA * h[:count].copy()
    np.fill_diagonal(rows, -h.diagonal()[:count])
    # Keep noise in the normalization, not the largest link in each row.
    result = linprog(np.ones(len(h)), A_ub=rows, b_ub=np.full(count, -GAMMA),
                     bounds=(0., 1.), method="highs",
                     options={"primal_feasibility_tolerance": 1e-8,
                              "dual_feasibility_tolerance": 1e-8})
    if result.status not in (0, 2):
        raise RuntimeError(result.message)
    return result.x if result.success else None


def pair_audit(z, triples):
    """Match free L1 power and total normalized load, not each receiver's load."""
    s = z.sum(0)
    j, k, l = np.argsort(s, kind="stable")[triples].T
    valid = s[j] < s[l]
    j, k, l = j[valid], k[valid], l[valid]
    weight = (s[l] - s[k]) / (s[l] - s[j])
    single = z[:, k].T
    blend = weight[:, None]*z[:, j].T + (1-weight[:, None])*z[:, l].T
    np.testing.assert_allclose(single.sum(1), blend.sum(1), rtol=1e-11, atol=1e-11)
    low, high = np.sort(np.column_stack([single.max(1), blend.max(1)]), axis=1).T
    # The low-risk and high-risk alternatives share one scale t <= 1.
    first = 1.05 / high
    last = np.minimum(1., .95 / low)
    idx = np.flatnonzero(first < last)
    stats = dict(triples=len(k), separated=int((high > np.maximum(1., low)).sum()),
                 robust=len(idx), correct=0)
    if not len(idx):
        return stats, None
    t = .5 * (first[idx] + last[idx])
    for load in (single[idx] * t[:, None], blend[idx] * t[:, None]):
        price = softmax(load/.01, axis=1)
        informed = np.sum(price * load, axis=1)
        peak = load.max(1)
        assert np.all(peak - informed <= .01 * np.log(len(z)) + 1e-12)
        stats["correct"] += int(((informed <= 1.) == (peak <= 1.)).sum())
    assert stats["correct"] == 2 * len(idx)
    r = idx[0]
    v = np.zeros((2, z.shape[1]))
    v[0, k[r]] = t[0]
    v[1, [j[r], l[r]]] = t[0] * np.array([weight[r], 1-weight[r]])
    return stats, v


def check_witness(h, a, matrix, v):
    """Test the minimal compensating powers before and after enforcing the box."""
    pc = a + v @ matrix.T
    loads = (pc - a) / (1-a)
    safe = pc.max(1) <= 1.
    assert safe.sum() == 1
    np.testing.assert_allclose(v.sum(1)[0], v.sum(1)[1])
    np.testing.assert_allclose(loads.sum(1)[0], loads.sum(1)[1], atol=1e-9)
    clipped = [rate_response(h, np.r_[p.clip(0, 1), free])[0][:len(a)].min()
               for p, free in zip(pc, v)]
    assert np.array_equal(np.asarray(clipped) >= TARGET - 1e-8, safe)
    return {"free_powers": v.tolist(), "normalized_peak": loads.max(1).tolist(),
            "normalized_total": loads.sum(1).tolist(), "required_max": pc.max(1).tolist(),
            "min_rate_after_clipping": clipped}


def audit(h, triples):
    r, _ = rate_response(h, np.ones(len(h)))
    u, f, g = qos(h, C)
    rho, a, matrix = eliminate(u, f, g)
    reference = direct_lp(h, C)
    possible = a is not None and a.max() <= 1+1e-10
    assert possible == (reference is not None)
    row = dict(sha256=hashlib.sha256(h.astype("<f8").tobytes()).hexdigest(),
               mean_rate=r.mean(), mean_deficit=np.maximum(TARGET-r[:C], 0).mean(),
               users=int((r[:C] >= TARGET-1e-8).sum()), rho=rho,
               min_peak=None if a is None else a.max(), feasible=int(possible),
               checked=0, triples=0, separated=0, robust=0, correct=0)
    if not possible:
        return row, None
    p = np.r_[a, np.zeros(len(h)-C)]
    np.testing.assert_allclose(reference, p, atol=1e-8, rtol=1e-8)
    np.testing.assert_allclose(rate_response(h, p)[0][:C], TARGET, atol=1e-8, rtol=0)
    if a.max() >= 1-1e-10:
        return row, None
    stats, v = pair_audit(matrix / (1-a[:, None]), triples)
    row.update(checked=1, **stats)
    return row, None if v is None else check_witness(h, a, matrix, v)


def summarize(rows):
    return dict(draws=len(rows), feasible=sum(r["feasible"] for r in rows),
                spectral_fail=sum(r["rho"] >= 1 for r in rows),
                full_power_pass=sum(r["users"] == C for r in rows),
                full_power_users=sum(r["users"] for r in rows),
                full_power_rate=np.mean([r["mean_rate"] for r in rows]),
                full_power_deficit=np.mean([r["mean_deficit"] for r in rows]),
                graphs_checked=sum(r["checked"] for r in rows),
                graphs_separated=sum(r["separated"] > 0 for r in rows),
                graphs_robust=sum(r["robust"] > 0 for r in rows),
                **{k: sum(r[k] for r in rows) for k in ("triples", "separated", "robust", "correct")})


def main():
    rng = np.random.default_rng(SEED)
    triples = np.array(list(combinations(range(50), 3)))
    report = dict(seed=SEED, python=platform.python_version(), numpy=np.__version__,
                  scipy=scipy.__version__, binding=binding(),
                  sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (Path(__file__), PROTOCOL)})
    records, witnesses = [], {}
    for i in range(COUNT):
        for side, h in paired_gains(rng):
            try:
                row, witness = audit(h, triples)
            except Exception as exc:
                raise RuntimeError(f"draw={i}, side={side}") from exc
            records.append(dict(draw=i, side=side, **row))
            if witness is not None:
                witnesses[f"{side}:{i}"] = witness
    for side in (2000, 1500):
        report[str(side)] = summarize([r for r in records if r["side"] == side])
    with open("cases.csv", "x", newline="", encoding="utf8") as dst:
        writer = csv.DictWriter(dst, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    for name, obj in (("witnesses", witnesses), ("summary", report)):
        with open(name + ".json", "x", encoding="utf8") as dst:
            json.dump(obj, dst, indent=2, allow_nan=False)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
