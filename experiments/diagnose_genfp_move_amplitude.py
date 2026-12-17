"""Frozen paired rollouts with first step preserved and a single amplitude intervention."""

import argparse
import json
from pathlib import Path
import time

import torch

from diagnose_genfp_linear_switch import MATERIAL, SLOTS, check_score, fields, load_model, prefix, propose, switch_demands
from run_neural_physarum_v2 import _chart, _chunks
from src.datasets import generate_delaunay_dataset, recommended_fullcover_scenarios
from src.determinism import batch_fingerprint, enable_strict_determinism, sha256_file
from src.genfp_boundary_head import BoundaryMean
from src.hanoi_hydraulics import track_gga_calls
from src.neural_physarum_v2 import uniform_native_shares
from src.physical_observables import hydraulic_batch, observe, prepare_topology
from train_genfp_boundary_exposure import PANEL_HASH
from train_genfp_boundary_heads import WaterCase, load_panels


ARMS = ("full", "half", "reversal")
WATER_HASHES = ("4e05d515b5f47869629e2f6d98bab853657180a65b7f85b94d566fbb9db3d278",
                "570eaa8be39992c0b2eb6343249646e01f8e432116cc70ba5f74e1fd7ecd7331")


def tv(d):
    return d.abs().sum(-1, keepdim=True) * .5


def alpha(d, prev, mode):
    ones = torch.ones_like(d[..., :1])
    if prev is None or mode == "full":
        return ones
    if mode == "half":
        return .5 * ones
    if mode != "reversal":
        raise ValueError(mode)
    returning = torch.minimum(d.abs(), prev.abs()).masked_fill(d * prev >= 0., 0.)
    rho = returning.sum(-1, keepdim=True) / d.abs().sum(-1, keepdim=True).clamp_min(1e-30)
    return 1. - .5 * rho


def apply(x, y, prev, mode, available):
    d = y - x
    s = alpha(d, prev, mode)
    if available is not None:
        s = torch.minimum(s, available.clamp_min(0.) / tv(d).clamp_min(1e-30))
    return torch.where(s == 1., y, x + s * d), s


def validate():
    d = torch.tensor([[1., -1., 0., 0.]], dtype=torch.float64)
    lateral = torch.tensor([[0., 0., .2, -.2]], dtype=d.dtype)
    for prev, expected in ((-d, .5), (d, 1.), (lateral, 1.), (-.25*d, .875)):
        torch.testing.assert_close(alpha(d, prev, "reversal"), d.new_full((1, 1), expected), atol=0, rtol=0)
    x = torch.full_like(d, .25)
    y = x + .125 * d
    for mode in ARMS:
        torch.testing.assert_close(apply(x, y, None, mode, None)[0], y, atol=0, rtol=0)
        torch.testing.assert_close(apply(x, x, d, mode, None)[0], x, atol=0, rtol=0)
    candidate, s = apply(x, y, -d, "reversal", x.new_tensor([[.025]]))
    torch.testing.assert_close(candidate-x, s*(y-x), atol=1e-15, rtol=0)
    torch.testing.assert_close(tv(candidate-x), x.new_tensor([[.025]]), atol=1e-15, rtol=0)


def trace(get_candidate, chart, start, hidden, mode, steps, budget=None):
    x, prev, moved = start, None, torch.zeros_like(start[:, :1])
    states, actions, scales, trials = [x], [], [], []
    for _ in range(steps):
        y, hidden, action = get_candidate(x, hidden)
        available = None if budget is None else budget-moved
        nx, s = apply(x, y, prev, mode, available)
        chart.require_feasible(nx, atol=1e-12)
        d = nx - x
        torch.testing.assert_close(d, s*(y-x), atol=1e-12, rtol=1e-12)
        if mode == "full":
            trials.append({k: apply(x, y, prev, k, available)[0] for k in ARMS[1:]})
        moved += tv(d)
        x, prev = nx, d
        states.append(x)
        actions.append(action)
        scales.append(s)
    if budget is not None and (moved > budget + 1e-12).any():
        raise ValueError("Movement budget exceeded")
    return states, actions, scales, trials


def pack(scoring, t, ix):
    path, _, scale, alternative = t
    amount = [float(tv(y-x)[ix]) for x, y in zip(path[:-1], path[1:])]
    return {"path": [s[ix] for s in scoring], "material": sum(amount), "net": float(tv(path[-1]-path[0])[ix]),
            "scales": [float(s[ix]) for s in scale]}


def validate_first(traces):
    for mode in ARMS[1:]:
        for idx in (0, 1):
            torch.testing.assert_close(traces["full"][0][idx], traces[mode][0][idx], atol=0, rtol=0)
        torch.testing.assert_close(traces["full"][1][0], traces[mode][1][0], atol=0, rtol=0)


def linear(root):
    models = [load_model(root, s) for s in range(2)]
    rows = []
    for n, seed in ((20, 65120), (40, 65140)):
        dataset = generate_delaunay_dataset(8, n, n, regime="multicommodity_fullcover", seed=seed,
                                            num_scenarios=recommended_fullcover_scenarios(n), dtype=torch.float64)
        for k, a in enumerate(_chunks(dataset, 1)):
            b, _ = switch_demands(a)
            chart, topo = _chart(a), prepare_topology(a)
            for label, old, new in (("AB", a, b), ("BA", b, a)):
                score = lambda x: [{"cost": check_score(x, new, chart), "service": True}]
                for s, m in enumerate(models):
                    x0, x, h = prefix(m, chart, topo, old)

                    def step(z, hh):
                        return propose(m, chart, topo, z, x0, hh, fields(m, chart, topo, new, z))

                    tt = {key: trace(step, chart, x, h, key, SLOTS-1, MATERIAL) for key in ARMS}
                    validate_first(tt)
                    scores = {key: [score(z) for z in tt[key][0]] for key in ARMS}
                    audit = [{key: score(z)[0] for key, z in alt.items()} for alt in tt["full"][3]]
                    rows.append({"n": n, "idx": k, "direction": label, "seed": s, "graph": batch_fingerprint(a),
                                 "arms": {key: pack(scores[key], tt[key], 0) for key in ARMS}, "same_state": audit})
        print(f"Linear N{n}: {len(rows)} total pairs", flush=True)
    return rows


def water(root):
    panel_path = root / "panels.pt"
    if sha256_file(panel_path) != PANEL_HASH:
        raise ValueError("Unexpected boundary panel")
    data, _, _, _ = load_panels(panel_path, "cpu")
    models = [BoundaryMean(metadata=False).double().eval() for _ in WATER_HASHES]
    for seed, (m, digest) in enumerate(zip(models, WATER_HASHES, strict=True)):
        checkpoint = root / "results" / f"D_match{seed}" / "e24.pt"
        protocol = json.loads(checkpoint.with_name("run.json").read_text(encoding="utf-8"))
        if sha256_file(checkpoint) != digest or protocol["checkpoints"]["24"]["sha256"] != digest:
            raise ValueError("Frozen water weights changed")
        m.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"), strict=True)
        if torch.count_nonzero(m.head_projection.weight):
            raise ValueError("Raw head projection not frozen at zero")
    rows = []
    for split, n in (("id", 22), ("ood", 42)):
        for kind, batch in zip(("equal", "unequal"), data[split], strict=True):
            index = 0
            for g in _chunks(batch, 8):
                c = WaterCase(g)
                chart, topo = c.chart, c.topology
                runtime = hydraulic_batch(g, topo)
                x = uniform_native_shares(chart)

                def score(z):
                    f = c.score(z)
                    return [{"cost": float(f["nom_diss_kw"][i]),
                             "service": bool(f["nom_max_deficit"][i] <= 1e-4)}
                            for i in range(len(z))]

                for s, m in enumerate(models):
                    pol = m.bind_graph(g, topo)

                    def step(z, h):
                        obs = observe(z, chart, runtime, topo, perturb=pol.uses_perturbation,
                                      encoding=pol.observation_encoding, pressure=pol.pressure,
                                      emergency_offset=pol.emergency_offset)
                        return propose(pol, chart, topo, z, x, h, obs)

                    tt = {}
                    for key in ARMS:
                        with track_gga_calls() as calls:
                            tt[key] = trace(step, chart, x, None, key, 15)
                        if (calls.nominal_calls, calls.n1_calls, calls.other_calls) != (15, 0, 0):
                            raise ValueError("Amplitude intervention increased online solves")
                    validate_first(tt)
                    orig = c.trace(m)
                    for real, replay in zip(orig.shares, tt["full"][0], strict=True):
                        torch.testing.assert_close(real, replay, atol=0, rtol=0)
                    scores = {key: [score(z) for z in tt[key][0]] for key in ARMS}
                    aud = [{key: score(z) for key, z in alt.items()} for alt in tt["full"][3]]
                    for i in range(len(x)):
                        rows.append({"n": n, "idx": index+i, "head": kind, "seed": s,
                                     "graph": batch_fingerprint(g.slice(slice(i, i+1))),
                                     "arms": {key: pack(scores[key], tt[key], i) for key in ARMS},
                                     "same_state": [{key: v[i] for key, v in step_scores.items()} for step_scores in aud]})
                index += g.batch_size
        print(f"Water N{n}: {len(rows)} total pairs", flush=True)
    return rows


@torch.no_grad()
def run(args):
    torch.set_num_threads(1)
    enable_strict_determinism(11)
    validate()
    start = time.perf_counter()
    rows = (linear if args.domain == "linear" else water)(args.root)
    args.out.write_text(json.dumps({"domain": args.domain, "rows": rows, "seconds": time.perf_counter()-start},
                                   allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=("linear", "water"), required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
