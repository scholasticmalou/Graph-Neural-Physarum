"""Thermal T1: publish complete input manifests; only solve the dev partition."""
import csv
import gzip
import hashlib
import json
import platform
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import networkx as nx
import numpy as np
import scipy
from scipy.spatial import Delaunay
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.extensions.thermal.thermal_physics import ThermalNetwork, ThermalSystem, SERVICE_TOL
from experiments.extensions.thermal.verify_thermal import independent
from src.material_update import material_mirror_step

SPLITS = {"dev": (161000, [24, 48, 96]*8), "train": (162000, [24]*128),
          "valid": (163000, [24]*32), "id": (164000, [24]*32),
          "ood48": (165000, [48]*32), "ood96": (166000, [96]*32)}
SPEC = "GENFP_THERMAL_DATA_2026-12-16"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(d):
    return json.dumps(d, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def generate(seed, n):
    rng = np.random.Generator(np.random.PCG64(seed))
    p = rng.random((n, 2))
    edges = sorted({tuple(sorted((int(a), int(b)))) for tri in Delaunay(p).simplices
                    for a, b in zip(tri, np.roll(tri, 1))})
    g = nx.Graph(edges)
    assert len(g) == n and nx.is_connected(g) and len(edges) > n
    wl = nx.weisfeiler_lehman_graph_hash(g, iterations=5, digest_size=32)
    lens = np.linalg.norm(p[np.array(edges)[:, 0]] - p[np.array(edges)[:, 1]], axis=1)
    p /= lens.mean()
    lens /= lens.mean()
    a, b = p[:, 0].argmin(), p[:, 0].argmax()
    free = rng.permutation(np.setdiff1d(np.arange(n), [a, b]))
    source = np.zeros(n)
    source[free[:3]] = [18., 12., 6.]
    high, low = np.split(rng.permutation(free), 2)
    fixed = np.zeros(n)
    limit = np.full(n, 315.)
    limit[[a, b]] = np.inf
    for right in [295., 310.]:
        fixed[[a, b]] = 295., right
        for swap in (0, 1):
            area = np.zeros(n)
            area[high], area[low] = ((.04, .001) if not swap else (.001, .04))
            net = ThermalNetwork(tuple(edges), tuple(lens), tuple(source), tuple(fixed),
                                 tuple(area), 305., tuple(limit), float(lens.sum()), .2, 3.)
            inputs = asdict(net)
            inputs.update(limit=[v if np.isfinite(v) else None for v in limit], xy=p.tolist(),
                          native_initial=1., coefficient=1., exponent=1., disabled=[], designable="all")
            yield wl, f"R{int(right)}_swap{swap}", inputs, net


def bad_inputs():
    net = next(generate(160999, 24))[-1]
    for bad, match in [(replace(net, edges=((0, 0),)+net.edges[1:]), "endpoints"),
                       (replace(net, fixed=(0.,)*24, area=(0.,)*24), "unanchored")]:
        try:
            ThermalSystem(bad)
        except ValueError as err:
            assert match in str(err)
        else:
            raise AssertionError(match)


def dev_case(meta, net):
    assert meta["split"] == "dev"
    sysg = ThermalSystem(net)
    x = torch.tensor(net.lengths, dtype=torch.double) / net.budget
    t0 = time.perf_counter()
    r = sysg.solve(x.requires_grad_())
    grad, = torch.autograd.grad(r.mean_rise, x)
    x = x.detach()
    y = material_mirror_step(sysg.chart, x[None], -grad[None], eta=.02).shares[0]
    trial = sysg.solve(y)
    elapsed = time.perf_counter() - t0
    rev = ThermalSystem(replace(net, edges=tuple((v, u) for u, v in net.edges))).solve(x)
    torch.testing.assert_close(r.temperature, rev.temperature, atol=1e-10, rtol=0)
    torch.testing.assert_close(r.conduction, -rev.conduction, atol=1e-10, rtol=0)
    ref = independent(net, x.numpy())
    err = abs(ref - r.temperature.detach().numpy()).max()
    assert err <= 1e-7
    vec = (y-x) / torch.linalg.vector_norm(y-x)
    eps = 1e-6
    for u in (x+eps*vec, x-eps*vec):
        sysg.chart.require_feasible(u[None])
    fd = (independent(net, (x+eps*vec).numpy()) - independent(net, (x-eps*vec).numpy())) / (2*eps)
    exact = float(grad @ vec)
    diff = abs(fd @ np.array(net.heat)/sum(net.heat) - exact)/max(1., abs(exact))
    assert diff <= 2e-5, (meta, diff)
    def imbalance(state):
        # The power supplied by a thermostat is the net flux leaving it.
        free = sysg.free
        return abs(float(((sysg.A.T @ state.conduction)[~free].sum() +
                          sysg.heat.sum() - state.radiation[free].sum()).detach()))
    energy = max(map(imbalance, [r, trial]))
    assert energy < len(net.heat)*1e-9
    ok = r.margin >= -SERVICE_TOL
    gained = r.mean_rise.detach() - trial.mean_rise
    return dict(graph_id=meta["graph_id"], condition_id=meta["condition_id"], n=len(net.heat),
                edges=len(net.edges), ok=int(r.ok), ok_trial=int(trial.ok),
                peak_K=float(r.temperature.detach()[sysg.free].max()), rise_K=float(r.mean_rise.detach()),
                gain_K=float(gained), moved_tv=float((y-x).abs().sum()/2),
                hotter=int(((trial.temperature > r.temperature + SERVICE_TOL) & sysg.free).sum()),
                over=int((~ok).sum()), new=int((ok & (trial.margin < -SERVICE_TOL)).sum()),
                residual_W=max(float(s.residual.detach().abs().max()) for s in [r, trial]),
                energy_W=energy, fd_error=diff, ref_error_K=err,
                newton_initial=r.iterations, newton_trial=trial.iterations, wall_s=elapsed)


def main(dest):
    torch.set_num_threads(1)
    bad_inputs()
    dest.mkdir(exist_ok=False)
    graphs, hashes, dev = set(), set(), []
    writer = None
    with (dest/"input_manifest.csv").open("x", newline="") as out, gzip.open(dest/"inputs.jsonl.gz", "xb") as raw:
        for split, (first, sizes) in SPLITS.items():
            for j, n in enumerate(sizes):
                arrays = list(generate(first+j, n))
                wl = arrays[0][0]
                assert wl not in graphs, (split, j, wl)
                graphs.add(wl)
                gid = f"S{first+j}"
                assert np.isclose(np.ptp([sum(a[-1].area) for a in arrays]), 0.)
                for _, label, inputs, net in arrays:
                    key = sha(encode(inputs))
                    assert key not in hashes
                    hashes.add(key)
                    meta = dict(physical_domain="thermal", source="synthetic", source_version="T1",
                                license_status="generated", split=split, graph_id=gid, asset_id=gid,
                                parent_graph_id=gid, condition_id=label, seed=first+j, n=n, wl=wl, sha256=key)
                    if writer is None:
                        writer = csv.DictWriter(out, fieldnames=list(meta))
                        writer.writeheader()
                    writer.writerow(meta)
                    raw.write(encode({"meta": meta, "inputs": inputs})+b"\n")
                    if split == "dev":
                        dev.append((meta, net))
    assert (len(graphs), len(hashes), len(dev)) == (280, 1120, 96)
    rows = [dev_case(meta, net) for meta, net in dev]
    with (dest/"dev.csv").open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    files = [Path(__file__), Path(__file__).with_name("thermal_physics.py"),
             Path(__file__).with_name("verify_thermal.py"), ROOT/"src/material_coordinates.py",
             ROOT/"src/material_update.py", ROOT/f"docs/protocols/{SPEC}.md"]
    summary = dict(graphs=len(graphs), inputs=len(hashes), solved=len(rows), split="dev",
                   python=platform.python_version(), scipy=scipy.__version__, torch=str(torch.__version__),
                   numpy=np.__version__, networkx=nx.__version__,
                   source={str(p.relative_to(ROOT)): sha(p.read_bytes()) for p in files},
                   outputs={p.name: sha(p.read_bytes()) for p in dest.iterdir()})
    (dest/"complete.json").write_bytes(encode(summary))
    print(summary)


if __name__ == "__main__":
    main(ROOT/"output")
