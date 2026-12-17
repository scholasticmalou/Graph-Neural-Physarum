"""Replay frozen hydraulic policies and measure same-state action effects."""

import argparse
from dataclasses import asdict
import hashlib
import io
import json
from pathlib import Path
import tarfile
import time

import torch

from benchmark_np_water_anchors import water_score
from run_genfp import _split_specs, generate_synthetic_water_dataset
from run_neural_physarum_v2 import _chunks, _write_json
from train_np_water_anchors import SERVICE_TOL_M
from src.determinism import batch_fingerprint, collect_provenance, enable_strict_determinism, sha256_file
from src.hanoi_hydraulics import track_gga_calls
from src.neural_physarum_v2 import NeuralPhysarumV2, rollout
from src.transport_feedback import HydraulicTransportFeedback


ARCHIVE_SHA256 = "8724dd24be535b5d3ffb4694e86a9fc36a73f34397f981a1713c8b411bd088bc"
SMALL_FRACTION = 0.25
SCORE_FIELDS = ("total", "nom_obj", "nom_diss_kw", "nom_max_deficit", "mean_n1_obj")


def load_policy(archive, seed, adapter, device):
    prefix = f"water/tangent{seed}/"
    with archive.extractfile(prefix + "protocol_e105.json") as file:
        protocol = json.load(file)
    with archive.extractfile(prefix + "best_e105.pt") as file:
        checkpoint = file.read()
    digest = hashlib.sha256(checkpoint).hexdigest()
    if digest != protocol["checkpoint_sha256"] or asdict(adapter) != protocol["adapter"]:
        raise ValueError("Archived checkpoint or hydraulic adapter differs from the frozen protocol")
    if protocol["service_tolerance_m"] != SERVICE_TOL_M or protocol["seed"] != seed:
        raise ValueError("Archived service tolerance or seed differs")
    saved = torch.load(io.BytesIO(checkpoint), weights_only=True, map_location="cpu")
    if (saved["seed"], saved["epoch"], saved["rung"], saved["pressure"]) != (
        seed, protocol["best_epoch"], 3, "tangent",
    ):
        raise ValueError("Checkpoint metadata differs from the frozen pressure arm")
    model = NeuralPhysarumV2(
        saved["rung"], width=saved["width"], observation_encoding=saved["observation_encoding"],
        pressure=saved["pressure"], emergency_offset=saved["emergency_offset"],
    ).to(device=device, dtype=torch.float64)
    model.load_state_dict(saved["state_dict"])
    return model.eval(), {
        "seed": seed, "best_epoch": saved["epoch"], "checkpoint_sha256": digest,
        "archive_validation_sha256": protocol["selection_sha256"],
    }


def score_rows(metrics):
    values = torch.stack([metrics[key] for key in SCORE_FIELDS], dim=-1)
    if not torch.isfinite(values).all():
        raise FloatingPointError("Water scoring requires finite metrics")
    return [dict(zip(SCORE_FIELDS, scores)) for scores in values.tolist()]


@torch.no_grad()
def trace_batch(model, adapter, batch):
    chart = adapter.coordinates(batch)
    with track_gga_calls() as rollout_calls:
        trajectory = rollout(model, chart, batch, steps=15)

    with track_gga_calls() as audit_calls:
        scores = [score_rows(water_score(x, chart, batch, adapter)) for x in trajectory.shares]
        steps = []
        for step, (before, after) in enumerate(zip(trajectory.shares, trajectory.shares[1:])):
            displacement = after - before
            reduced = before + SMALL_FRACTION * displacement
            chart.require_feasible(reduced)
            feedback = adapter.evaluate(before, batch)
            torch.testing.assert_close(
                feedback.objective, before.new_tensor([row["total"] for row in scores[step]]),
                rtol=1e-9, atol=1e-7,
            )
            gains = feedback.directional_gain(displacement).tolist()
            moved = (displacement.abs().sum(dim=-1) / 2).tolist()
            reduced_scores = score_rows(water_score(reduced, chart, batch, adapter))
            steps.append([
                {"moved": volume, "linear_gain": gain, "reduced_score": reduced_score}
                for volume, gain, reduced_score in zip(moved, gains, reduced_scores)
            ])
    rows = []
    for index, graph in enumerate(_chunks(batch, 1)):
        path = [step_scores[index] for step_scores in scores]
        feasible = [t for t, score in enumerate(path) if score["nom_max_deficit"] <= SERVICE_TOL_M]
        rows.append({
            "inputs_sha256": batch_fingerprint(graph), "path": path,
            "actions": [step_rows[index] for step_rows in steps],
            "first_service_step": feasible[0] if feasible else None,
            "best_service_step": min(feasible, key=lambda t: path[t]["total"]) if feasible else None,
        })
    return rows, rollout_calls.to_dict(), audit_calls.to_dict()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}")
    if sha256_file(args.archive) != ARCHIVE_SHA256:
        raise ValueError("Unexpected pressure stability artifact SHA-256")
    torch.set_num_threads(2)
    config = enable_strict_determinism()
    device = torch.device(args.device)
    adapter = HydraulicTransportFeedback()
    specs = _split_specs("water", False)["validation"]
    batch = generate_synthetic_water_dataset(**specs, dtype=torch.float64).to(device)
    fingerprint = batch_fingerprint(batch)
    if args.smoke:
        batch = batch.slice(slice(0, 1))
    sources = [Path(__file__), *sorted(Path("src").glob("*.py")), *[
        Path("experiments") / f"{name}.py" for name in (
            "benchmark_np_water_anchors", "run_genfp", "run_neural_physarum_v2", "train_np_water_anchors",
        )
    ]]
    output = {
        "adapter": asdict(adapter), "service_tolerance_m": SERVICE_TOL_M,
        "validation_spec": specs, "validation_sha256": fingerprint, "smoke": args.smoke,
        "small_fraction": SMALL_FRACTION, "provenance": collect_provenance(
            source_files=sources, checkpoint_files=[args.archive], det_cfg=config,
        ), "runs": [],
    }
    with tarfile.open(args.archive, "r:gz") as archive:
        for seed in range(1 if args.smoke else 5):
            start = time.perf_counter()
            model, metadata = load_policy(archive, seed, adapter, device)
            rows, rollout_counts, audit_counts = [], [], []
            for sub_batch in _chunks(batch, 4):
                batch_rows, policy_calls, score_calls = trace_batch(model, adapter, sub_batch)
                rows.extend(batch_rows)
                rollout_counts.append(policy_calls)
                audit_counts.append(score_calls)
            output["runs"].append({
                **metadata, "rows": rows, "archive_validation_match":
                fingerprint == metadata["archive_validation_sha256"], "rollout_gga": rollout_counts,
                "audit_gga": audit_counts, "seconds": time.perf_counter() - start,
            })
            print(
                f"seed={seed} graphs={len(rows)} archive_validation_match="
                f"{output['runs'][-1]['archive_validation_match']} seconds={time.perf_counter() - start:.1f}",
                flush=True,
            )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    _write_json(args.out, output)


if __name__ == "__main__":
    main()
