"""Verify T1-C directly from the archived edge list and split finite material errors."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
PARENT = ROOT/"archive/thermal_data_20261216/output"
RUN = ROOT/"archive/thermal_conflict_20261216"
OUT = RUN/"report"
STEM = "GENFP_THERMAL_CONFLICT_2026-12-16"
EPS = 1e-6


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def table(k):
    return OUT/(STEM+"_"+k+".csv")


def sources():
    end = json.loads((OUT/"complete.json").read_bytes())
    assert digest(OUT/"complete.json") == "73171b335b3967ae3981b4e31ce104da2b36c9719253468339f0fffc8a618022"
    assert end["lock"] == digest(OUT/"frozen.json")
    frozen = json.loads((OUT/"frozen.json").read_bytes())
    assert frozen["locations"] == digest(table("LOCATIONS"))
    assert frozen["source"]["code"] == digest(RUN/"conflict.py") == digest(Path(__file__).with_name("conflict.py"))
    assert frozen["source"]["protocol"] == digest(ROOT/f"experiments/protocols/{STEM}.md")
    for k, sig in end["tables"].items():
        assert digest(table(k)) == sig
    assert frozen["source"]["manifest"] == digest(PARENT/"input_manifest.csv")
    assert digest(PARENT/"inputs.jsonl.gz") == json.loads((PARENT/"complete.json").read_bytes())["outputs"]["inputs.jsonl.gz"]
    with gzip.open(PARENT/"inputs.jsonl.gz", "rt") as file:
        result = {}
        for _ in range(96):
            r = json.loads(next(file))
            assert r["meta"]["split"] == "dev"
            blob = json.dumps(r["inputs"], sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
            assert hashlib.sha256(blob).hexdigest() == r["meta"]["sha256"]
            result[r["meta"]["sha256"]] = r["inputs"]
    assert len(result) == end["cases"]//2
    return result


def close(x, y, tol=1e-8):
    np.testing.assert_allclose(x, y, rtol=0., atol=tol)


def check(c, net, df, packet, swap=False):
    t, y, flow, radiation = [np.atleast_2d(packet[k]) for k in ("temperature", "share", "flow", "radiation")]
    L, fixed, area, heat = map(np.asarray, [net[k] for k in ("lengths","fixed","area","heat")])
    free = fixed == 0
    heat = heat*(c.load/36)
    assert c.weak == np.flatnonzero(heat == c.load/6).item()
    assert free[c.node] and heat[c.node] == 0 and c.limit == net["ambient"] == 305.
    pairs = np.array(net["edges"])
    first, second = pairs.T
    direct = [(L[k], int(i+j-c.weak)) for k,(i,j) in enumerate(pairs)
              if c.weak in (i,j) and free[i+j-c.weak] and heat[i+j-c.weak] == 0]
    assert c.node == min(direct)[1]
    A = np.eye(len(heat))[first]-np.eye(len(heat))[second]
    Af = A[:, free]
    close(y.sum(1), 1., 1e-12)
    k = net["budget"]*y/L
    assert k.max() <= 3.+1e-11 and k.min() >= .2-1e-11
    close(t[:, ~free], np.broadcast_to(fixed[~free], t[:, ~free].shape), 1e-12)
    d = t[:, first]-t[:, second]
    G = k/L
    rad = area*5.670374419e-8
    close(G*d, flow, 1e-9)
    close(rad*(t**4-305.**4), radiation, 1e-10)
    residual = flow @ A + radiation - heat
    assert abs(residual[:, free]).max() < 1.01e-9
    cost = (t-305.)@(heat/heat.sum())
    upper = np.where(free, 315., np.inf)
    upper[c.node] = 305.
    margin = t-upper
    close(df.temp, t[:, c.node])
    assert np.array_equal(df.ok, (margin.max(1)<=EPS).astype(int))
    if swap:
        close(df.gain, c.initial_J-cost)
        return
    close(df.J, cost)
    close(y[0], L/L.sum(), 1e-12)
    move = abs(y-y[0]).sum(1)/2
    close(move, df.tv, 1e-12)
    close(move[2:], .05, 1e-12)
    close(df.gain, cost[0]-cost)
    assert np.array_equal(packet["direction"], df.direction)
    assert np.array_equal(packet["edges"], pairs)
    assert c.eligible == df.ok.iat[0]
    upper[c.node] = np.inf
    others = (t-upper).max(1)
    close(df.max_other, others)
    # A pair of extra audit columns per case, NOT part of the witness generator or a policy.
    rhs = np.column_stack((np.eye(c.n)[:, c.node], heat/heat.sum()))[free]
    jac = Af.T@(G[0,:,None]*Af) + np.diag(4*rad[free]*t[0,free]**3)
    potentials = np.linalg.solve(jac.T, rhs)
    assert potentials.min() >= -1e-10
    adj = Af@potentials
    grad = -net["budget"]*d[0,:,None]*adj/(L[:,None]**2)
    close(grad, packet["grad"][:, ::-1], 2e-7)
    dt, dg = t-t[0], G-G[0]
    linear = (y-y[0])@grad
    edge = -(dg*(d-d[0]))@adj
    remainder = rad*dt**2*(6*t[0]**2+4*t[0]*dt+dt**2)
    emission = -remainder[:,free]@potentials
    assert emission.max() < 1e-12
    true = np.column_stack((dt[:, c.node], cost-cost[0]))
    closure = true-linear-edge-emission
    assert abs(closure).max() < 1e-8
    close(t[0,c.node]+linear[:,0], df.predicted_temp)
    close(-linear[:,1], df.predicted_gain)
    return dict(current=t[0,c.node], edge=edge, emission=emission, true=true,
                max_error=abs(closure).max(), eligible=(others<=EPS)&(cost[0]-cost>=.01)&(move>=.05-1e-12))


def main():
    inputs = sources()
    cases, actions, swapped = [pd.read_csv(table(a)) for a in ("CASES", "CANDIDATES", "SWAPS")]
    byname = {c.name:c for c in cases.itertuples(index=False)}
    assert len(byname) == len(cases) == 192
    records = []
    for name, df in actions.groupby("name", sort=False):
        df = df.reset_index(drop=True)
        c = byname[name]
        path = RUN/f"fields/{name}.npz"
        assert digest(path) == c.raw
        with np.load(path) as packet:
            p = check(c, inputs[c.original], df, packet)
        use = p["eligible"] & (df.direction.to_numpy()>=0) & bool(c.eligible)
        harm = use & (df.gap.to_numpy()>EPS)
        safe = use & ~harm
        risk = df.predicted_temp.to_numpy() > c.limit+EPS
        assert (harm.sum(), safe.sum()) == (c.harm, c.safe)
        missed = harm & ~risk
        assert (p["edge"][missed, 0] > 0).all()
        gains = df.gain.to_numpy()
        v, w = np.nonzero(harm)[0], np.nonzero(safe)[0]
        pairs = [(i, j) for i in v for j in w if gains[j]>=.90*gains[i]]
        assert len(pairs) == c.pairs and bool(pairs) == bool(c.paired)
        info = dict(name=name, graph=c.graph, load=c.load, k=c.node, heat=c.weak, eligible=c.eligible,
                    usable=use.sum(), breaches=harm.sum(), paired=c.paired, warned=(risk & harm).sum(),
                    missed=missed.sum(), false=(risk & safe).sum(), peak_identity=p["max_error"],
                    near=sum(abs(gains[i]-gains[j])<=.10 for i,j in pairs),
                    both90=sum(gains[i]>=.9*gains[j] for i,j in pairs),
                    missed_edge_K=p["edge"][missed,0].sum(), missed_rad_K=p["emission"][missed,0].sum())
        if pairs:
            i, j = [np.flatnonzero(df.direction == d).item() for d in (c.harm_k,c.safe_k)]
            assert (i,j) in pairs
            assert bool(c.both) == (abs(gains[i]-gains[j])<=.1 and min(df.gap.iat[i], -df.gap.iat[j])>=.01)
            close(c.harm_gain, gains[i])
            close(c.safe_gain, gains[j])
            info.update(guard_start=c.initial_temp, harmed=c.harm_temp, avoided=c.safe_temp,
                        predicted_harm=c.harm_temp_hat, predicted_safe=c.safe_temp_hat,
                        warned_pair=int(risk[i]), false_pair=int(risk[j]),
                        ordered=int(c.harm_temp_hat>c.safe_temp_hat), retain=c.retain,
                        harmed_gain=gains[i], safe_gain=gains[j], pure_gain=c.pure_gain,
                        competitive=int(gains[i]>=.9*c.pure_gain), best_safe=gains[safe].max(),
                        best_harm=gains[harm].max(), harm_edge=p["edge"][i,0], harm_rad=p["emission"][i,0],
                        harm_J_edge=p["edge"][i,1], harm_J_rad=p["emission"][i,1],
                        safe_edge=p["edge"][j,0], safe_rad=p["emission"][j,0],
                        safe_J_edge=p["edge"][j,1], safe_J_rad=p["emission"][j,1])
        records.append(info)
    frame = pd.DataFrame(records)
    assert len(swapped) == 2*frame.paired.sum()
    for row in swapped.itertuples(index=False):
        c, alt = byname[row.name], byname[row.destination]
        assert c.graph == alt.graph and c.load == alt.load and c.node == alt.node and c.area != alt.area
        assert c.condition[:-1] == alt.condition[:-1]
        path = RUN/f"fields/swap_{row.name}_{row.side}.npz"
        assert digest(path) == row.raw
        with np.load(path) as f, np.load(RUN/f"fields/{row.name}.npz") as old:
            idx = np.flatnonzero(old["direction"]==getattr(c,row.side+"_k")).item()
            close(old["share"][idx], f["share"], 0.)
            check(alt, inputs[alt.original], pd.DataFrame([row._asdict()]), f, True)
    frame.to_csv(table("ATTRIBUTION"), index=False, lineterminator="\n")
    print("checked", len(actions)+len(swapped), "max error", frame.peak_identity.max())
    print(frame.groupby("load")[["eligible","usable","breaches","warned","missed","false","paired",
                                "ordered","warned_pair","false_pair"]].sum().to_string())


if __name__ == "__main__":
    main()
