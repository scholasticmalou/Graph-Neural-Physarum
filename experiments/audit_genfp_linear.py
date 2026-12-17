"""Check the frozen linear graphs and quantify scoring precision differences."""

import argparse
import json
from pathlib import Path

import torch

import run_genfp as runner
from src.baselines import compute_objective
from src.determinism import batch_fingerprint, sha256_file
from src.transport_feedback import LinearTransportFeedback


SPLIT_NAMES = {"id": "ID_N20", "ood50": "OOD_N50", "ood100": "OOD_N100"}
ARCHIVES = {
    "synthetic": "phase2_3_unified/phase2_3_unified_results.json",
    "sndlib": "phase2_5_expansion/sndlib26_results.json",
    "ieee": "phase2_5_expansion/ieee_grid_results.json",
    "tokyo": "phase3_tokyo_geographic/phase3b_tokyo_results.json",
    "tokyo_external": "phase3_tokyo_geographic/tokyo_external_completion.json",
}


def read_archives(root):
    files = {key: root / file for key, file in ARCHIVES.items()}
    archives = {key: json.loads(path.read_text(encoding="utf-8")) for key, path in files.items()}
    return archives, {key: sha256_file(path) for key, path in files.items()}


@torch.no_grad()
def score_check(old, new, adapter):
    for name in ("edge_index", "node_mask", "edge_mask"):
        torch.testing.assert_close(getattr(old, name), getattr(new, name), rtol=0, atol=0)
    fields = {}
    for name in ("lengths", "coords", "demands", "budget"):
        a, b = getattr(old, name).double(), getattr(new, name)
        cap = b.abs().max().clamp_min(1e-12)
        diff = ((a - b).abs().max() / cap).item()
        if diff > 2e-6:
            raise ValueError(f"{name}: FP32 to FP64 input difference {diff:g} exceeds audit tolerance")
        fields[name] = diff

    def legacy(native, batch):
        return compute_objective(native, batch, gamma=adapter.gamma, lambda_fail=adapter.lambda_fail,
                                 d_fail_ratio=adapter.d_fail_ratio, eps_reg=adapter.eps_reg)

    chart = adapter.coordinates(new)
    x = runner._initial(adapter, new)
    # Both scorers see the same design before the historical FP32 cast.
    scale = 1 + 0.4 * torch.arange(x.shape[-1], dtype=x.dtype).sin()
    variants = {"uniform": x, "nonuniform": x * scale / (x * scale).sum(-1, keepdim=True)}
    scores = {}
    for name, shares in variants.items():
        feedback = adapter.evaluate_for_update(shares, new, material_atol=1e-10)
        expected = legacy(feedback.native_design, new)
        archived_path = legacy(feedback.native_design.float(), old)
        errors = {}
        for key in ("total", "diss", "n1"):
            torch.testing.assert_close(feedback.scores[key], expected[key], rtol=1e-9, atol=1e-11)
            error = ((archived_path[key].double() - expected[key]).abs()
                     / expected[key].abs().clamp_min(1e-12)).max().item()
            if error > 1e-5:
                raise ValueError(f"{name}/{key}: precision drift {error:g} exceeds 1e-5")
            errors[key] = error
        scores[name] = errors
    return {"legacy_input_sha256": batch_fingerprint(old), "input_sha256": batch_fingerprint(new),
            "input_max_relative": fields, "score_max_relative": scores}


def run(out, root):
    archive, hashes = read_archives(root)
    synthetic = {}
    for task, (_, gamma, weight) in runner.LINEAR_TASKS.items():
        adapter = LinearTransportFeedback(gamma=gamma, lambda_fail=weight)
        synthetic[task] = {}
        for key, spec in runner._split_specs("linear", False, task).items():
            if key not in SPLIT_NAMES:
                continue
            saved = archive["synthetic"]["synthetic"][task][SPLIT_NAMES[key]]
            if (gamma, weight, spec) != (saved["gamma"], saved["lambda_fail"], saved["spec"]):
                raise ValueError("Historical synthetic protocol mismatch")
            old, new = (runner.generate_delaunay_dataset(**spec, dtype=dt) for dt in (torch.float32, torch.float64))
            synthetic[task][key] = score_check(old, new, adapter)
            print(f"audited synthetic/{task}/{key}: {new.batch_size} graphs", flush=True)

    real = {"sndlib": {}, "ieee": {}, "tokyo": {}}
    groups = {"sndlib": archive["sndlib"]["networks"], "ieee": archive["ieee"]["cases"], "tokyo": {"tokyo": archive["tokyo"]["meta"]}}
    if any(set(group) != set(runner.CASES[k]) for k, group in groups.items()):
        raise ValueError("Historical real-network coverage mismatch")
    for suite, group in groups.items():
        for name, metadata in group.items():
            if suite == "sndlib":
                load = lambda dt: runner.load_sndlib_network(name, dtype=dt)[0]
            elif suite == "ieee":
                load = lambda dt: runner.load_ieee_grid(name, dtype=dt)[0]
            else:
                load = lambda dt: runner.load_tokyo_rail_network(dtype=dt)[0]
            old, new = (load(dtype) for dtype in (torch.float32, torch.float64))
            shape = (int(old.node_mask.sum()), int(old.edge_mask.sum()), old.demands.shape[-1])
            key = "num_scenarios" if suite == "ieee" else "num_demands"
            if shape != (metadata["num_nodes"], metadata["num_edges"], metadata[key]):
                raise ValueError(f"Historical real-network shape mismatch: {suite}/{name}")
            if suite == "tokyo" and batch_fingerprint(old) != archive["tokyo_external"]["input_sha256"]:
                raise ValueError("Tokyo archived fingerprint mismatch")
            real[suite][name] = score_check(old, new, LinearTransportFeedback())
            print(f"audited {suite}/{name}", flush=True)
    with out.open("x", encoding="utf-8") as handle:
        json.dump({"archive_sha256": hashes, "synthetic": synthetic, "real": real}, handle, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.output, args.archives)
