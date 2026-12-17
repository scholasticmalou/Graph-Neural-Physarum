"""Rescore frozen synthetic water actions under two public failure weights."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
import math
from pathlib import Path
import time

import numpy as np
import torch

from benchmark_np_water_anchors import water_score
import run_genfp as datasets
from run_fsnet_water import restore_tangent
from run_neural_physarum_v2 import BATCH_SIZE, _chunks, _write_json
from src.determinism import batch_fingerprint, enable_strict_determinism, sha256_file, sha256_tensors
from src.hanoi_hydraulics import track_gga_calls
from src.neural_physarum_v2 import rollout
from src.transport_feedback import HydraulicTransportFeedback
from summarize_np_water_causal import read, read_arm
from train_np_water_anchors import SERVICE_TOL_M, selection_metrics


SEEDS = tuple(range(5))
STEPS = 15
FRACTION = 1 / 64
EPSILONS = (1e-6, 1e-3)
FIELDS = ("nom_obj", "mean_n1_obj", "total", "nom_max_deficit", "nom_diss_kw", "nom_head_pen",
          "mean_n1_diss_kw", "mean_n1_head_loss")
ADVERSE = "nominal_up_joint_down"
REVERSE = "nominal_down_joint_up"


def movement(a, b):
    return .5 * (b - a).abs().sum(dim=-1)


def paired_deltas(before, after):
    return [(after[key] - before[key]) / before[key] for key in ("nom_obj", "total")]


def classify(deltas, eps):
    def sign(x):
        return "up" if x > eps else "down" if x < -eps else "flat"
    return f"nominal_{sign(deltas[0])}_joint_{sign(deltas[1])}"


def service_category(before, after):
    return ("both" if after else "lost") if before else ("recovered" if after else "neither")


def summarize(rows, eps, scale, *, intervals=False):
    service = Counter()
    counts = Counter()
    clusters = {}
    adverse_deltas = []
    for row in rows:
        pair = row[scale]
        service[pair["service"]] += 1
        if pair["service"] != "both":
            continue
        label = classify(pair["relative_deltas"], eps)
        counts[label] += 1
        cluster = clusters.setdefault(row["inputs_sha256"], [0, 0, 0])
        cluster[0] += 1
        cluster[1] += int(label == ADVERSE)
        cluster[2] += int(label == REVERSE)
        if label == ADVERSE:
            adverse_deltas.append(pair["relative_deltas"])
    result = {"updates": len(rows), "service": dict(service), "signs": dict(counts),
              "graphs_with_common_service": len(clusters),
              "graphs_with_adverse_flip": sum(c[1] > 0 for c in clusters.values()),
              "median_relative_deltas_on_adverse": (np.median(adverse_deltas, axis=0).tolist()
                                                     if adverse_deltas else None)}
    if intervals and clusters:
        data = np.asarray(list(clusters.values()))
        indices = np.random.default_rng(2212).integers(len(data), size=(5000, len(data)))
        samples = data[indices].sum(axis=1)
        result["graph_bootstrap_95"] = {
            "adverse_rate": np.quantile(samples[:, 1] / samples[:, 0], [.025, .975]).tolist(),
            "adverse_minus_reverse_rate": np.quantile((samples[:, 1] - samples[:, 2]) / samples[:, 0],
                                                        [.025, .975]).tolist(),
        }
    return result


def summary(rows):
    report = {}
    for eps in EPSILONS:
        report[str(eps)] = {}
        for scale in ("small", "full"):
            report[str(eps)][scale] = {
                "overall": summarize(rows, eps, scale, intervals=True),
                "seed": {str(seed): summarize([r for r in rows if r["seed"] == seed], eps, scale)
                         for seed in SEEDS},
                "stage": {f"{start}-{start+4}": summarize(
                    [r for r in rows if start <= r["step"] < start+5], eps, scale) for start in (0, 5, 10)},
            }
    small = report[str(EPSILONS[0])]["small"]
    counts = small["overall"]["signs"]
    eligible = small["overall"]["service"].get("both", 0)
    consistency = sum(r["signs"].get(ADVERSE, 0) > r["signs"].get(REVERSE, 0)
                      for r in small["seed"].values())
    report["priority_gate"] = {"adverse_rate": counts.get(ADVERSE, 0) / eligible if eligible else None,
                               "seeds_adverse_exceeds_reverse": consistency,
                               "pass": eligible > 0 and counts.get(ADVERSE, 0) / eligible >= .15
                               and consistency >= 4}
    return report


def score(shares, chart, graph, adapter):
    chart.require_feasible(shares, atol=1e-12)
    metrics = water_score(shares, chart, graph, adapter)
    torch.testing.assert_close(metrics["total"], metrics["nom_obj"] + .5 * metrics["mean_n1_obj"],
                               rtol=1e-13, atol=1e-11)
    return metrics


def pack(metrics):
    values = torch.stack([metrics[name] for name in FIELDS], dim=1)
    if not values.isfinite().all() or not (values[:, [0, 2]] > 0).all():
        raise FloatingPointError("Expected positive finite nominal and joint scores")
    return [dict(zip(FIELDS, v, strict=True)) for v in values.tolist()]


def make_pair(before, after, moved):
    return {"scores": after, "movement": moved, "relative_deltas": paired_deltas(before, after),
            "service": service_category(before["nom_max_deficit"] <= SERVICE_TOL_M,
                                        after["nom_max_deficit"] <= SERVICE_TOL_M)}


@torch.no_grad()
def probe(model, batch, adapter, seed):
    rows, logs, terminal = [], [], []
    nominal = replace(adapter, lambda_fail=0.)
    for graph in _chunks(batch, BATCH_SIZE):
        chart = adapter.coordinates(graph)
        hashes = [batch_fingerprint(one) for one in _chunks(graph, 1)]
        with track_gga_calls() as adapt:
            trajectory = rollout(model, chart, graph, steps=STEPS)
        states = trajectory.shares
        smalls = [a + FRACTION * (b - a) for a, b in zip(states[:-1], states[1:], strict=True)]
        moved_full = [movement(a, b) for a, b in zip(states[:-1], states[1:], strict=True)]
        moved_small = [movement(a, b) for a, b in zip(states[:-1], smalls, strict=True)]
        torch.testing.assert_close(torch.stack(moved_small), FRACTION * torch.stack(moved_full), atol=1e-12, rtol=0.)
        with track_gga_calls() as scoring:
            exact_path = [score(x, chart, graph, adapter) for x in states]
            exact_small = [score(x, chart, graph, adapter) for x in smalls]
        with track_gga_calls() as audit:
            for t in (0, STEPS):
                direct = water_score(states[t], chart, graph, nominal)
                for ref, key in (("nom_obj", "total"), ("nom_diss_kw", "nom_diss_kw"),
                                 ("nom_max_deficit", "nom_max_deficit")):
                    torch.testing.assert_close(direct[key], exact_path[t][ref], rtol=1e-12, atol=1e-10)
        if ((adapt.nominal_calls, adapt.n1_calls, adapt.other_calls) != (STEPS, 0, 0)
                or (scoring.nominal_calls, scoring.n1_calls, scoring.other_calls) != (31, 31, 0)
                or (audit.nominal_calls, audit.n1_calls, audit.other_calls) != (2, 0, 0)
                or scoring.n1_batch_scenarios < graph.batch_size * 31):
            raise ValueError("Unexpected physical solve schedule in paired probe")
        logs.append({"graphs": graph.batch_size, "adapt": adapt.to_dict(), "scoring": scoring.to_dict(),
                     "nominal_audit": audit.to_dict()})
        path, small = [pack(m) for m in exact_path], [pack(m) for m in exact_small]
        for t in range(STEPS):
            full_tv, small_tv = moved_full[t].tolist(), moved_small[t].tolist()
            for i, digest in enumerate(hashes):
                before = path[t][i]
                rows.append({"seed": seed, "step": t, "inputs_sha256": digest, "source": before,
                             "full": make_pair(before, path[t+1][i], full_tv[i]),
                             "small": make_pair(before, small[t][i], small_tv[i])})
        terminal.extend({"inputs_sha256": h, "anchors": {"15": metrics}}
                        for h, metrics in zip(hashes, path[-1], strict=True))
    return rows, terminal, logs


def run(args):
    torch.set_num_threads(1)
    enable_strict_determinism(0)
    device = torch.device(args.device)
    adapter = HydraulicTransportFeedback()
    spec = datasets._split_specs("water", False)["validation"]
    batch = datasets.generate_synthetic_water_dataset(**spec, dtype=torch.float64).to(device)
    refs = args.references / "selection_refs.json"
    refs_hash = sha256_file(refs)
    selection = read(refs)
    digest = batch_fingerprint(batch)
    if digest != selection["selection_split_sha256"] or adapter.lambda_fail != .5 or batch.batch_size != 20:
        raise ValueError("Unexpected scoring weight or validation split")
    all_rows, telemetry = [], []
    for seed in SEEDS:
        start = time.perf_counter()
        record = read_arm(args.references, "tangent", seed, 35)
        weights = args.references / f"tangent{seed}/best_e35.pt"
        if (record["adapter"] != asdict(adapter) or record["selection_refs_sha256"] != refs_hash
                or record["selection_sha256"] != digest):
            raise ValueError("Checkpoint selection protocol mismatch")
        model = restore_tangent(weights, record, device)
        frozen = sha256_tensors(model.state_dict())
        rows, terminal, calls = probe(model, batch, adapter, seed)
        actual = selection_metrics(terminal, selection["unit_rows"])
        selected = record["run"][record["best_epoch"]]
        error = abs(actual[1] - selected["mean_log_ratio_t15"])
        if (sha256_tensors(model.state_dict()) != frozen or sha256_file(weights) != record["checkpoint_sha256"]
                or not math.isfinite(error) or error > 1e-7 or actual[0] != selected["service_t15"]):
            raise ValueError(f"Frozen selected epoch mismatch: seed={seed}, actual={actual}, error={error:g}")
        identities = {(r["inputs_sha256"], r["step"]) for r in rows}
        expected = {(r["inputs_sha256"], t) for r in selection["unit_rows"] for t in range(STEPS)}
        if identities != expected or len(rows) != batch.batch_size * STEPS:
            raise ValueError("Missing or duplicate graph-step pairs")
        elapsed = time.perf_counter() - start
        all_rows.extend(rows)
        telemetry.append({"seed": seed, "selected_epoch": record["best_epoch"], "archive_replay": actual,
                          "replay_log_ratio_error": error, "checkpoint_sha256": record["checkpoint_sha256"],
                          "seconds": elapsed, "calls": calls})
        print(f"seed={seed} pairs={len(rows)} T15 service={actual[0]}/20 log-ratio error={error:.3g} "
              f"elapsed={elapsed:.1f}s", flush=True)
    _write_json(args.out, {"validation_sha256": digest, "validation_spec": spec, "device": str(device),
                          "adapter": asdict(adapter), "steps": STEPS, "small_fraction": FRACTION,
                          "service_tolerance_m": SERVICE_TOL_M, "selection_refs_sha256": refs_hash,
                          "implementation_sha256": sha256_file(Path(__file__)), "runs": telemetry,
                          "summary": summary(all_rows), "rows": all_rows})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--references", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    run(p.parse_args())
