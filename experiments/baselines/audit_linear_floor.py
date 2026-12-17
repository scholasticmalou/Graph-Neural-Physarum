"""Read archived Suite A designs; no policy inference, re-ranking or threshold adjustment."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

import networkx as nx
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
from eval_genfp_factorized_main import _groups
from src.determinism import batch_fingerprint
from src.material_coordinates import MaterialCoordinates

ARCHIVE = "9b0c2f92402de9978bf72a2a96ddf84fb25e9290297342f06c833d740607781c"
METHODS = ("pi", "np", "fsbox")
TOLS = (1e-10, 1e-9, 1e-8)


def load(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != ARCHIVE:
        raise ValueError("Expected the sealed 14 December external comparison")
    data = {}
    with tarfile.open(path, "r|gz") as archive:
        for f in archive:
            if f.name.startswith(("linear/np", "linear_free/pi", "linear_free/fsbox")):
                if f.name.endswith(("/frozen.json", "/designs.pt")):
                    data[f.name] = archive.extractfile(f).read()
    rows = {}
    for m in METHODS:
        for s in range(5):
            prefix = ("linear" if m == "np" else "linear_free") + f"/{m}{s}/"
            ys = torch.load(io.BytesIO(data[prefix + "designs.pt"]), weights_only=True, map_location="cpu")
            results = json.loads(data[prefix + "frozen.json"])["rows"]
            for r, x in zip(results, ys, strict=True):
                assert (r["method"], r["seed"]) == (m, s)
                rows[r["group"], r["key"], r["idx"], m, s] = (r, x)
    assert len(rows) == 1920
    return rows


def contracted_power(g, chart, x, eps):
    mask = chart.edge_mask[0]
    i, j = g.edge_index[0, :, mask].numpy()
    at_floor = (x[0, mask] - chart.lower[0, mask] <= eps).numpy()
    net = nx.Graph()
    net.add_nodes_from(np.flatnonzero(g.node_mask[0].numpy()))
    net.add_edges_from(zip(i[~at_floor], j[~at_floor]))
    groups = list(nx.connected_components(net))
    if len(groups) == 1:
        return float(at_floor.mean()), 1, 0, 0.
    # Contract all above-floor edges. Crossing conductances retain their actual values.
    labels = np.full(g.node_mask.size(1), -1)
    for k, nodes in enumerate(groups):
        labels[list(nodes)] = k
    cut = labels[i] != labels[j]
    assert at_floor[cut].all()
    w = (chart.to_native(x)[0, mask] / g.lengths[0, mask]).numpy()[cut]
    b = np.stack([g.demands[0, list(nodes)].sum(0).numpy() for nodes in groups])
    assert np.max(np.abs(b.sum(0))) < 1e-10
    eye = np.eye(len(groups))
    a = (eye[labels[i[cut]]] - eye[labels[j[cut]]])[:, :-1]
    h = np.linalg.solve((a.T * w) @ a, b[:-1])
    flow = w[:, None] * (a @ h)
    np.testing.assert_allclose(a.T @ flow, b[:-1], rtol=1e-7, atol=1e-9)
    power = float(np.mean(np.sum(flow**2 / w[:, None], axis=0)))
    return float(at_floor.mean()), len(groups), int((np.abs(b).max(1) > 1e-10).sum()), power


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("archive", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1)
    saved = load(args.archive)
    rows = []
    for group, key, pool in _groups():
        for idx in range(pool.batch_size):
            g = pool.slice(slice(idx, idx + 1))
            fingerprint = batch_fingerprint(g)
            chart = MaterialCoordinates(g.lengths, g.budget, g.edge_mask, .5, 1e-4)
            for method in METHODS:
                for seed in range(5):
                    r, x = saved.pop((group, key, idx, method, seed))
                    assert fingerprint == r["inputs"]
                    for eps in TOLS:
                        record = dict(group=group, key=key, idx=idx, method=method, seed=seed,
                                      inputs=fingerprint, eps=eps, valid=r["feasible"], nominal=r["nominal"],
                                      J=r["J"], ref=r["ref"])
                        if r["positive"]:
                            rate, n, active, lb = contracted_power(g, chart, x, eps)
                            record.update(floor_rate=rate, components=n, required=active, lower=lb)
                            if r["nominal"] is not None:
                                assert 0 <= lb <= r["nominal"] * (1+2e-7)
                                record["ratio"] = lb / r["nominal"]
                        rows.append(record)
    assert not saved and len(rows) == 5760
    with args.output.open("x", newline="") as out:
        table = csv.DictWriter(out, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        table.writeheader()
        table.writerows(rows)
    print(len(rows), hashlib.sha256(args.output.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
