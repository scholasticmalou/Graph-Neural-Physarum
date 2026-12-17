"""U15-C1R input-only conversion. Never feed labels or historical outputs to the policy."""
import argparse
import csv
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
import torch

from experiments.transfer.lock_transfer import LOCK, MODELS, ROOT, SPLIT, check_groups, digest, read
from experiments.unification.inventory_networks import raw
from src.ieee_grid import _parse_matlab_matrix
from src.sndlib import _NS, load_sndlib_network
from src.tokyo_rail_bench import load_tokyo_rail_network

PACKAGE = 'e1127474d7650fb0835eec5af6f6aa2fc449a502c4fe51021e96045a8c9bb0b8'


def admitted():
    freeze = read(LOCK)
    if freeze["evaluation_enabled"] or freeze["extensions_enabled"] or digest(SPLIT) != freeze["split_sha256"]:
        raise ValueError("Expected unchanged U14 registry")
    if freeze["model_package"] != PACKAGE or digest(MODELS.parent/"GenFP-shared-v1.zip") != PACKAGE:
        raise ValueError("Unexpected release")
    with SPLIT.open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    check_groups(rows)
    return [r for r in rows if (r["partition"], r["domain"], r["status"]) ==
            ("development", "linear", "historical_multiload")]


def grid(path):
    text = path.read_text(encoding="utf8")
    base = float(re.search(r"mpc\.baseMVA\s*=\s*([\d.]+);", text)[1])
    bus, gen, branch = [_parse_matlab_matrix(text, k) for k in ("bus", "gen", "branch")]
    br = branch[branch[:, 10] > 0]
    if np.any(br[:, 3] <= 0):
        return dict(excluded="nonpositive reactance", values=br[br[:, 3] <= 0, 3].tolist())
    slack, = np.flatnonzero(bus[:, 1] == 3)
    if np.any(br[:, 9] != 0) or np.any(br[:, 8] < 0) or np.any(bus[:, 1] == 4):
        raise ValueError("Unsupported branch or disconnected bus")
    ids = bus[:, 0].astype(int).tolist()
    assert len(set(ids)) == len(ids)
    ix = {k: i for i, k in enumerate(ids)}
    power = -bus[:, 2] - bus[:, 4]
    for row in gen[gen[:, 7] > 0]:
        power[ix[row[0]]] += row[1]
    adjust = -float(power.sum())
    power[slack] += adjust
    loads = power / base
    u, v = np.array([(ix[a], ix[b]) for a, b in br[:, :2]]).T
    tap = np.where(br[:, 8] == 0, 1., br[:, 8])
    coeff = br[:, 10] / br[:, 3] / tap
    # Independent, unmerged branch solution. Keep reference angle zero.
    inc = np.eye(len(bus))[u] - np.eye(len(bus))[v]
    free = np.arange(len(bus)) != slack
    matrix = inc.T @ (coeff[:, None] * inc)
    angles = np.zeros(len(bus))
    angles[free] = np.linalg.solve(matrix[np.ix_(free, free)], loads[free])
    flows = coeff * (inc @ angles)
    np.testing.assert_allclose(inc.T @ flows, loads, atol=1.e-10, rtol=0.)
    edges, idx = np.unique(np.sort(np.stack([u, v], 1), axis=1), axis=0, return_inverse=True)
    idx = idx.ravel()
    lengths = 1. / np.bincount(idx, weights=coeff)
    expected = np.bincount(idx, weights=flows * np.sign(v-u))
    return dict(nodes=ids, edges=edges.tolist(), lengths=(lengths/lengths.mean()).tolist(),
                loads=loads.tolist(), sink=int(slack), angles=angles.tolist(), raw_scale=float(lengths.mean()),
                flows=expected.tolist(), slack_adjust_mw=adjust, taps=int(sum(tap != 1)),
                branches=len(br), base_mva=base)


def peak_xml(path):
    demands = []
    for d in ET.parse(path).findall("demands/demand", _NS):
        value = float(d.findtext("demandValue", namespaces=_NS))
        a, b = [d.findtext(k, namespaces=_NS) for k in ("source", "target")]
        if value > 0 and np.isfinite(value) and a != b:
            demands.append((-value, a, b))
    return min(demands)


def geographic(path):
    if path is None:
        batch, meta = load_tokyo_rail_network(dtype=torch.float64)
        ids = meta["station_names"]
        col = batch.demands[0].amax(0).argmax()
        i, j = int(batch.demands[0, :, col].argmax()), int(batch.demands[0, :, col].argmin())
        peak = float(batch.demands[0, i, col])
    else:
        batch, meta = load_sndlib_network(path, candidate_mode="real_only", dtype=torch.float64)
        ids = meta["node_ids"]
        value, a, b = peak_xml(path)
        i, j, peak = ids.index(a), ids.index(b), -value
    loads = np.zeros(len(ids))
    loads[i], loads[j] = 1., -1.
    return dict(nodes=ids, edges=batch.edge_index[0].T.tolist(), lengths=batch.lengths[0].tolist(),
                coords=batch.coords[0].tolist(), peak=peak, source=i, sink=j, loads=loads.tolist(),
                length_floor=int((batch.lengths <= 1.e-4).sum()))


def export(out):
    records = {}
    for row in admitted():
        family, name = row["id"].split(":")
        if family == "MATPOWER":
            path = raw(f"ieee_matpower/{name}.m")
        elif family == "SNDlib":
            path = raw(f"sndlib_xml/sndlib-networks-xml/{name}.xml")
        elif family == "Tokyo" and name == "Kanto":
            path = ROOT/"outputs/phase3_tokyo_geographic/phase3b_tokyo_results.json"
        else:
            raise ValueError("Not a C1R source")
        if digest(path) != row["sha256"]:
            raise ValueError(f"Source changed: {path}")
        g = grid(path) if family == "MATPOWER" else geographic(None if family == "Tokyo" else path)
        records[row["id"]] = dict(cluster=row["cluster"], sha256=row["sha256"], **g)
    assert len(records) == 32 and [i for i, g in records.items() if "excluded" in g] == ["MATPOWER:case300"]
    assert len({g["cluster"] for g in records.values()}) == 31
    data = dict(registry=digest(SPLIT), package=PACKAGE, model_hashes={
        k: m["sha256"] for k, m in read(LOCK)["models"].items()}, records=records)
    with out.open("x", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=True, allow_nan=False, sort_keys=True)
    print(out, digest(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    export(parser.parse_args().out)
