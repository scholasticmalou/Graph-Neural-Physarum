"""Check local vs pooled late actions on the same OOD water state and GRU memory."""

import argparse
from pathlib import Path
from statistics import fmean, median

import numpy as np
import torch

from benchmark_np_water_anchors import water_score
from diagnose_np_water_equal_tv import align, gather_score
from src.box_softmax import box_softmax
from src.determinism import batch_fingerprint, enable_strict_determinism, sha256_file
from summarize_np_water_causal import two_way_ci
from train_edge_fault_attention import EdgeEventReadout, check_run
from train_frozen_fault_readout import (
    BATCH_SIZE, EPOCHS, REF_ROOT, SEEDS, SERVICE_TOL_M, HydraulicTransportFeedback,
    _chunks, _write_json, datasets, read_arm, restore, rollout,
)


@torch.no_grad()
def run(root, output):
    torch.set_num_threads(1)
    device = torch.device("cpu")
    batch = datasets.generate_synthetic_water_dataset(**datasets._split_specs("water", False)["ood42"],
                                                      dtype=torch.float64)
    adapter = HydraulicTransportFeedback()
    ids = [batch_fingerprint(one) for one in _chunks(batch, 1)]
    rows, weights = [], {}
    for seed in SEEDS:
        enable_strict_determinism(seed)
        folder = root / f"edge{seed}"
        old = read_arm(REF_ROOT, "water", seed, EPOCHS)
        record = check_run(folder, "edge", seed, mode_names=("active", "muted", "pooled"), param_count=688)
        nominal = restore(REF_ROOT / f"water{seed}/best_e{EPOCHS}.pt", old, device)
        model = EdgeEventReadout(nominal, "edge").eval()
        model.load_export(torch.load(folder / "best.pt", weights_only=True, map_location=device))
        if old["checkpoint_sha256"] != record["base_checkpoint_sha256"] or model.base_sha != record["base_tensor_sha256"]:
            raise ValueError("Action probe uses an unmatched nominal checkpoint")
        weights[str(seed)] = record["weights_sha256"]
        reference = {r["inputs_sha256"]: r["path"] for r in record["evaluations"]["ood42"]["active"]}
        for graph in _chunks(batch, BATCH_SIZE):
            chart = adapter.coordinates(graph)
            captured = []
            model.counterfactual("active")
            hook = model.register_forward_pre_hook(lambda _, args: captured.append(args))
            try:
                trace = rollout(model, chart, graph)
            finally:
                hook.remove()
            model.counterfactual("pooled")
            local_ids = [batch_fingerprint(one) for one in _chunks(graph, 1)]
            elig_count = 0
            for t in range(10, 15):
                x, x_edge = trace.shares[t:t + 2]
                args = captured[t]
                if not torch.equal(args[-2], x):
                    raise ValueError("Mismatched action state")
                pooled_action, _ = model(*args)
                x_pooled = box_softmax(torch.where(chart.edge_mask, x, 1.).log() + pooled_action, chart)
                (eq_edge, eq_pooled), move_edge, move_pooled, common = align(x, x_edge, x_pooled)
                selected = torch.arange(graph.batch_size).repeat(3)
                combo = graph.slice(selected)
                combo_chart = adapter.coordinates(combo)
                candidates = torch.cat((x, eq_edge, eq_pooled))
                combo_chart.require_feasible(candidates, atol=1e-10)
                scores = water_score(candidates, combo_chart, combo, adapter)
                matched = [(y - x).abs().sum(-1) * .5 for y in (eq_edge, eq_pooled)]
                for actual in matched:
                    torch.testing.assert_close(actual, common[:, 0], rtol=0., atol=1e-12)
                difference = (.5 * (eq_edge - eq_pooled).abs().sum(-1) / common[:, 0].clamp_min(1e-30))
                for i, key in enumerate(local_ids):
                    before = gather_score(scores, i)
                    expected = reference[key][t]
                    if not all(np.isclose(v, expected[k], rtol=1e-9, atol=1e-9) for k, v in before.items()):
                        raise ValueError("Probe source did not reproduce the recorded active path")
                    if before["nom_max_deficit"] <= SERVICE_TOL_M:
                        elig_count += 1
                        rows.append({"seed": seed, "graph": key, "step": t + 1, "before": before,
                                     "equal_edge": gather_score(scores, graph.batch_size + i),
                                     "equal_pooled": gather_score(scores, 2 * graph.batch_size + i),
                                     "same_move_fraction": common[i, 0].item(),
                                     "original_moves": [move_edge[i, 0].item(), move_pooled[i, 0].item()],
                                     "difference_over_common_move": difference[i].item()})
            if elig_count != sum(reference[key][t]["nom_max_deficit"] <= SERVICE_TOL_M
                                 for key in local_ids for t in range(10, 15)):
                raise ValueError("Eligible states differ from the main evaluation")

    matched = [r for r in rows if r["same_move_fraction"] > 2e-12]
    both = [r for r in matched if max(r[a]["nom_max_deficit"] for a in ("equal_edge", "equal_pooled"))
            <= SERVICE_TOL_M]
    summary = {"eligible": len(rows), "nonzero_move": len(matched), "both_keep_service": len(both),
               "edge_keeps_service": sum(r["equal_edge"]["nom_max_deficit"] <= SERVICE_TOL_M for r in matched),
               "pooled_keeps_service": sum(r["equal_pooled"]["nom_max_deficit"] <= SERVICE_TOL_M for r in matched),
               "median_common_move_pct": 100 * median(r["same_move_fraction"] for r in both),
               "median_difference_over_common_pct": 100 * median(r["difference_over_common_move"] for r in both)}
    for key in ("total", "nom_diss_kw", "mean_n1_obj"):
        values = np.full((len(SEEDS), len(ids)), np.nan)
        for i, seed in enumerate(SEEDS):
            for j, graph in enumerate(ids):
                deltas = [100 * (r["equal_edge"][key] - r["equal_pooled"][key]) / r["before"][key]
                          for r in both if r["seed"] == seed and r["graph"] == graph]
                if deltas:
                    values[i, j] = fmean(deltas)
        summary[key] = {**two_way_ci(values), "per_seed_mean_pct": np.nanmean(values, axis=1).tolist(),
                        "edge_lower_count": sum(r["equal_edge"][key] < r["equal_pooled"][key] for r in both)}
    _write_json(output, {"summary": summary, "weights_sha256": weights, "rows": rows,
                         "implementation_sha256": sha256_file(Path(__file__))})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    run(args.root, args.out)
