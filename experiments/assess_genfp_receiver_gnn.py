"""Compare frozen receiver policies on both common histories and delivered designs."""

import argparse
from collections import Counter
import math
from pathlib import Path
from statistics import fmean

import torch

from diagnose_np_water_equal_tv import align
from run_neural_physarum_v2 import BATCH_SIZE, _chunks, _write_json
from src.determinism import batch_fingerprint, enable_strict_determinism, sha256_file
from src.genfp_receiver_gnn import ReceiverGNN
from src.hanoi_hydraulics import track_gga_calls
from src.transport_feedback import HydraulicTransportFeedback
from summarize_np_water_causal import read
from train_genfp_receiver_gnn import EPOCHS, FIELDS, SEEDS, STEPS, TASKS, TaskPair, make_data, score_rows
from train_np_water_anchors import SERVICE_TOL_M


PROBE_STEPS = (2, 5, 10, 14)
CASES = ("mean", "compare")
SPLITS = ("id", "ood42")


def load_pair(root, seed, digests, device):
    records = [read(root / f"{m}{seed}" / "run.json") for m in CASES]
    a, b = records
    for key in ("seed", "tasks", "initial_sha256", "parameter_count", "batch_order", "data_sha256", "source_sha256"):
        if a[key] != b[key]:
            raise ValueError(f"Unpaired training input: {key}")
    models = {}
    for mode, record in zip(CASES, records, strict=True):
        weight = root / f"{mode}{seed}" / "best.pt"
        replay_epoch = min(record["history"], key=lambda r: (-sum(r["service"]), fmean(r["mean_log_ratio"])))
        if (record["seed"] != seed or record["mode"] != mode or tuple(record["tasks"]) != TASKS
                or [r["epoch"] for r in record["history"]] != list(range(EPOCHS + 1))
                or len(record["batch_order"]) != EPOCHS or record["data_sha256"] != digests
                or replay_epoch["epoch"] != record["best_epoch"] or sha256_file(weight) != record["checkpoint_sha256"]):
            raise ValueError(f"Could not reproduce frozen selection: {mode}/{seed}")
        model = ReceiverGNN(mode).to(device=device, dtype=torch.float64)
        model.load_state_dict(torch.load(weight, weights_only=True, map_location=device), strict=True)
        models[mode] = model.eval()
    return records, models


def keys(row):
    return row["weight"], row["graph_sha256"]


def service(row):
    return row["nom_max_deficit"] <= SERVICE_TOL_M


def terminal_rows(records, graph, split, *, seed):
    a, b = (record["evaluations"][split]["rows"] for record in records)
    paired = [(x, y) for x, y in zip(a, b, strict=True)]
    expected = {(w, batch_fingerprint(g)) for g in _chunks(graph, 1) for w in TASKS}
    if {keys(x) for x, _ in paired} != expected or len(paired) != len(expected):
        raise ValueError("Incomplete or repeated terminal design")
    if any(keys(x) != keys(y) for x, y in paired):
        raise ValueError("Terminal design rows differ by graph or task")
    return [{"seed": seed, "weight": x["weight"], "graph_sha256": x["graph_sha256"],
             "mean": x, "compare": y} for x, y in paired]


@torch.no_grad()
def direction_rows(graph, models, adapter, *, seed):
    rows, telemetry = [], []
    for g in _chunks(graph, BATCH_SIZE):
        pair = TaskPair(g, adapter)
        with track_gga_calls() as calls:
            original = {name: pair.trajectory(model) for name, model in models.items()}
            cross = {name: pair.trajectory(models[other], callback=lambda t, _, path=original[name]: path.shares[t])
                     for name, other in (("mean", "compare"), ("compare", "mean"))}
        if (calls.nominal_calls, calls.n1_calls, calls.other_calls) != (4 * STEPS, 0, 0):
            raise ValueError("The common-state histories require ordinary tangent inference only")
        offline = Counter()
        for ref in CASES:
            for t in PROBE_STEPS:
                x = original[ref].shares[t]
                proposals = (original[ref].shares[t+1], cross[ref].shares[t+1])
                if ref == "compare":
                    proposals = tuple(reversed(proposals))
                (a, b), amount_a, amount_b, amount = align(x, *proposals)
                for p in (a, b):
                    pair.chart.require_feasible(p, atol=1e-12)
                    torch.testing.assert_close(.5 * (p-x).abs().sum(-1, keepdim=True), amount,
                                               atol=1e-12, rtol=0.)
                with track_gga_calls() as scored:
                    sx, sa, sb = [score_rows(pair.score(p, FIELDS), g) for p in (x, a, b)]
                offline.update(scored.to_dict())
                for i, (source, mean, candidate) in enumerate(zip(sx, sa, sb, strict=True)):
                    if keys(source) != keys(mean) or keys(source) != keys(candidate):
                        raise ValueError("Same-state score rows differ by graph or task")
                    rows.append({"seed": seed, "reference_history": ref, "step": t,
                                 "graph_sha256": source["graph_sha256"], "weight": source["weight"],
                                 "source": source, "mean": mean, "compare": candidate,
                                 "move": amount[i].item(), "raw_mean_move": amount_a[i].item(),
                                 "raw_compare_move": amount_b[i].item()})
        if len(rows) == 0 or offline["n1_calls"] != len(CASES) * len(PROBE_STEPS) * 3:
            raise ValueError("Missing exact fault audit for equal-movement directions")
        telemetry.append({"graphs": pair.n, "adapt": calls.to_dict(), "audit": dict(offline)})
    return rows, telemetry


def pct(log_values):
    return 100. * math.expm1(fmean(log_values)) if log_values else None


def summarize_terminal(rows):
    shared = [r for r in rows if service(r["mean"]) and service(r["compare"])]
    return {"n": len(rows), "mean_service": sum(service(r["mean"]) for r in rows),
            "compare_service": sum(service(r["compare"]) for r in rows), "shared_service": len(shared),
            "shared_compare_win": sum(r["compare"]["total"] < r["mean"]["total"] for r in shared),
            "geo_delta_pct": pct([math.log(r["compare"]["total"]/r["mean"]["total"]) for r in shared]),
            "mean_cost_shared": fmean([r["mean"]["total"] for r in shared]) if shared else None,
            "compare_cost_shared": fmean([r["compare"]["total"] for r in shared]) if shared else None}


def summarize_direction(rows):
    active = [r for r in rows if service(r["source"]) and r["move"] > 1e-12]
    shared = [r for r in active if service(r["mean"]) and service(r["compare"])]
    direction = [(r["compare"]["total"] - r["mean"]["total"]) / r["source"]["total"] for r in shared]
    return {"n": len(rows), "source_service_moving": len(active), "shared_service": len(shared),
            "mean_service": sum(service(r["mean"]) for r in active),
            "compare_service": sum(service(r["compare"]) for r in active),
            "compare_win": sum(v < -1e-6 for v in direction), "mean_win": sum(v > 1e-6 for v in direction),
            "mean_delta_pct_of_source": 100. * fmean(direction) if direction else None}


def summarize(rows, fn):
    return {split: {str(w): {"pooled": fn([r for r in rows[split] if r["weight"] == w]),
                               **{str(s): fn([r for r in rows[split] if r["seed"] == s and r["weight"] == w])
                                  for s in SEEDS}} for w in TASKS} for split in SPLITS}


def run(args):
    torch.set_num_threads(1)
    enable_strict_determinism(0)
    device = torch.device(args.device)
    data = make_data(device)
    digests = {k: batch_fingerprint(v) for k, v in data.items()}
    adapter = HydraulicTransportFeedback()
    terminals, directions = ({k: [] for k in SPLITS} for _ in range(2))
    runs = []
    for seed in SEEDS:
        records, models = load_pair(args.root, seed, digests, device)
        counters = {}
        for split in SPLITS:
            terminals[split].extend(terminal_rows(records, data[split], split, seed=seed))
            rows, counters[split] = direction_rows(data[split], models, adapter, seed=seed)
            if len(rows) != data[split].batch_size * len(TASKS) * len(CASES) * len(PROBE_STEPS):
                raise ValueError("Missing same-state action rows")
            directions[split].extend(rows)
        runs.append({"seed": seed, "train": [{k: r[k] for k in ("mode", "parameter_count", "best_epoch", "history",
                                                             "checkpoint_sha256", "initial_sha256", "seconds")}
                                             for r in records], "direction_gga": counters})
        print(f"Finished frozen paired direction audit for seed {seed}", flush=True)
    digest = sha256_file(Path(__file__))
    _write_json(args.out, {"terminal": summarize(terminals, summarize_terminal),
                          "directions": summarize(directions, summarize_direction),
                          "terminal_rows": terminals, "direction_rows": directions, "data_sha256": digests,
                          "source_sha256": digest, "runs": runs})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    run(parser.parse_args())
