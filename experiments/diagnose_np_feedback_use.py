"""Single-channel same-state audit of the already trained nominal feedback policy."""

import argparse
import math
from pathlib import Path
from statistics import median

import torch

from diagnose_balerma_action_scale import require_matching, score_many, tv
from diagnose_np_water_equal_tv import align
from run_fsnet_water import _batches, case_batch, restore_tangent
from run_neural_physarum_v2 import BATCH_SIZE, _chunks, _write_json
from src.box_softmax import box_softmax
from src.determinism import batch_fingerprint, enable_strict_determinism, sha256_file, sha256_tensors
from src.genfp_water_feedback import FeedbackMean, Progress
from src.hanoi_hydraulics import track_gga_calls
from src.neural_physarum_v2 import rollout
from src.physical_observables import prepare_topology
from src.transport_feedback import HydraulicTransportFeedback
from summarize_np_water_causal import read, read_arm
from train_genfp_receiver_gnn import STEPS, TaskPair, make_data
from train_genfp_water_three_factors import read_panels
from train_np_water_anchors import SERVICE_TOL_M


KEYS = ("total", "nom_diss_kw", "nom_max_deficit")
SEEDS = (0, 1)
MIN_REBOUND = .02


class Capture:
    def __init__(self, bound):
        self.bound = bound
        self.states = []

    def __getattr__(self, name):
        return getattr(self.bound, name)

    def __call__(self, *args):
        self.states.append(args)
        return self.bound(*args)


def rebounds(path):
    return [t for t in range(1, len(path)-1) if
            max(path[t-1]["nom_max_deficit"], path[t]["nom_max_deficit"]) <= SERVICE_TOL_M
            and path[t]["nom_diss_kw"] > (1. + MIN_REBOUND) * path[t-1]["nom_diss_kw"]]


def zero_last_change(bound, args):
    obs, topo, hidden, chart, x, initial = args
    gru, progress = hidden
    actual, now = Progress.read(obs.nominal_power, progress)
    zero = Progress(progress.anchor, now.previous_log)
    blinded, _ = Progress.read(obs.nominal_power, zero)
    torch.testing.assert_close(actual[..., 0], blinded[..., 0], rtol=0., atol=0.)
    torch.testing.assert_close(blinded[..., 1], torch.zeros_like(blinded[..., 1]), rtol=0., atol=0.)
    a, _ = bound(obs, topo, (gru, zero), chart, x, initial)
    return box_softmax(torch.where(topo.edge_mask, x, 1.).log() + a, chart), actual


def bounds_and_score(graph, adapter, prev, x, a, b, expected, feedback):
    (full, masked), raw_full, raw_masked, move = align(x, a, b)
    volume = move.item()
    torch.testing.assert_close(torch.stack((tv(full - x), tv(masked - x))), x.new_full((2,), volume),
                               rtol=0., atol=1e-12)
    before, after, counter = score_many(torch.cat((x, full, masked)), graph, adapter)
    anchor_error = require_matching(before, {k: expected[k] for k in KEYS})
    correction, previous = full - masked, x - prev
    norms = (correction.norm() * previous.norm()).item()
    return {"current": before, "observed": after, "masked": counter, "readout": feedback.tolist(),
            "equal_move": volume, "unmatched_moves": [raw_full.item(), raw_masked.item()],
            "equal_direction_gap": (tv(correction).item() / volume if volume > 1e-12 else None),
            "feedback_effect_l1_share": tv(correction).item(),
            "correction_vs_last_move_cosine": ((correction * previous).sum().item() / norms
                                               if norms > 1e-20 else None),
            "source_replay_error": anchor_error}


def summarize(rows):
    movable = [r for r in rows if r["equal_move"] > 1e-12]
    joint = [r for r in movable if max(r["observed"]["nom_max_deficit"], r["masked"]["nom_max_deficit"])
             <= SERVICE_TOL_M]
    rel = [(r["observed"]["total"] - r["masked"]["total"]) / r["current"]["total"] for r in joint]
    moves = [r["equal_direction_gap"] for r in movable]
    return {"pairs": len(rows), "movable": len(movable), "both_service": len(joint),
            "observed_service": sum(r["observed"]["nom_max_deficit"] <= SERVICE_TOL_M for r in movable),
            "masked_service": sum(r["masked"]["nom_max_deficit"] <= SERVICE_TOL_M for r in movable),
            "observed_wins": sum(v < -1e-6 for v in rel), "masked_wins": sum(v > 1e-6 for v in rel),
            "observed_improves_on_staying": sum(r["observed"]["nom_max_deficit"] <= SERVICE_TOL_M and
                                                 r["observed"]["total"] < r["current"]["total"]*(1.-1e-6)
                                                 for r in movable),
            "masked_improves_on_staying": sum(r["masked"]["nom_max_deficit"] <= SERVICE_TOL_M and
                                               r["masked"]["total"] < r["current"]["total"]*(1.-1e-6)
                                               for r in movable),
            "median_equal_direction_gap": median(moves) if moves else None,
            "median_score_change_pct": 100*median(rel) if rel else None}


def synthetic(model, saved, data, adapter, seed):
    rows = []
    for name, full in data.items():
        catalog = {r["graph_sha256"]: r["path"] for r in saved["evaluations"][name]["rows"] if r["weight"] == 0.}
        digest_set = {batch_fingerprint(one) for one in _chunks(full, 1)}
        if set(catalog) != digest_set or len(catalog) != full.batch_size:
            raise ValueError(f"Archived synthetic graph IDs do not match for {name}")
        for graph in _chunks(full, BATCH_SIZE):
            paths = [catalog[batch_fingerprint(one)] for one in _chunks(graph, 1)]
            todo = [(i, t) for i, path in enumerate(paths) for t in rebounds(path)]
            if not todo:
                continue
            pair = TaskPair(graph, adapter)
            capture = Capture(model.bind(pair.top, pair.weights))
            trace = rollout(capture, pair.chart, pair.combo, topology=pair.top, steps=STEPS)
            for i, t in todo:
                counter, signal = zero_last_change(capture.bound, capture.states[t])
                one = slice(i, i+1)
                expected = paths[i][t]
                if signal[i, 1] <= math.log1p(MIN_REBOUND):
                    raise ValueError("Frozen sensor did not reproduce the logged rebound")
                row = bounds_and_score(graph.slice(one), pair.adapters[0], trace.shares[t-1][one],
                                       trace.shares[t][one], trace.shares[t+1][one], counter[one], expected, signal[i])
                rows.append({**row, "group": name, "step": t, "model_seed": seed,
                             "inputs_sha256": batch_fingerprint(graph.slice(one))})
        print(f"synthetic model={seed} {name} count={sum(r['group']==name for r in rows)}", flush=True)
    return rows


def balerma(models, archived, references):
    graph, adapter, inp = case_batch("balerma", "cpu", HydraulicTransportFeedback(), _batches("cpu"))
    if (adapter.lambda_fail != 0. or batch_fingerprint(graph) != archived["graph_sha256"]
            or inp != archived["inp_sha256"]):
        raise ValueError("Balerma input fingerprint changed")
    chart, topo = adapter.coordinates(graph), prepare_topology(graph)
    rows = []
    for ref_seed in SEEDS:
        saved = archived["runs"][str(ref_seed)]
        checkpoint = references / f"tangent{ref_seed}/best_e35.pt"
        record = read_arm(references, "tangent", ref_seed, 35)
        if saved["checkpoint_sha256"] != record["checkpoint_sha256"]:
            raise ValueError("Unexpected Balerma trajectory checkpoint")
        old = restore_tangent(checkpoint, record, "cpu")
        old.tracks_nominal_power = True
        traced = Capture(old)
        trace = rollout(traced, chart, graph, topology=topo, steps=STEPS)
        path = saved["original_path"]
        for t, (obs, *_) in enumerate(traced.states):
            torch.testing.assert_close(obs.nominal_power[0], obs.nominal_power.new_tensor(path[t]["nom_diss_kw"]),
                                       rtol=1e-9, atol=1e-9)
        eligible = set(rebounds(path))
        for seed, model in models.items():
            bound = model.bind(topo, 0.)
            hidden = None
            for t, (obs, _, _, _, x, initial) in enumerate(traced.states):
                args = (obs, topo, hidden, chart, x, initial)
                action, hidden = bound(*args)
                if t not in eligible:
                    continue
                a = box_softmax(torch.where(topo.edge_mask, x, 1.).log() + action, chart)
                b, signal = zero_last_change(bound, args)
                row = bounds_and_score(graph, adapter, trace.shares[t-1], x, a, b, path[t], signal[0])
                rows.append({**row, "group": "balerma", "reference_seed": ref_seed, "model_seed": seed,
                             "step": t, "inputs_sha256": archived["graph_sha256"]})
        print(f"Balerma reference={ref_seed} t={sorted(eligible)}", flush=True)
    return rows


@torch.no_grad()
def run(args):
    torch.set_num_threads(1)
    enable_strict_determinism(0)
    data = make_data(torch.device("cpu"))
    panel, _ = read_panels(args.cold / "panels.pt", "cpu")
    selected = {**{k: data[k] for k in ("id", "ood42")}, "stress": panel["stress"]}
    models, synthetic_rows, runs = {}, [], []
    for seed in SEEDS:
        root = args.cold / f"results/F{seed}"
        record, ckpt = read(root / "run.json"), root / "best.pt"
        if (record["arm"] != "F" or not record["cold"] or record["best_epoch"] == 0 or record["seed"] != seed
                or sha256_file(ckpt) != record["checkpoint_sha256"]
                or record["panel_sha256"] != sha256_file(args.cold / "panels.pt")):
            raise ValueError("Unexpected saved cold feedback model")
        model = FeedbackMean(progress=True).double().eval()
        model.load_state_dict(torch.load(ckpt, weights_only=True, map_location="cpu"), strict=True)
        weight_hash = sha256_tensors(model.state_dict())
        norms = model.progress_context.weight.norm(dim=0).tolist()
        if not all(n > 0 for n in norms) or abs(model.progress_context.weight.norm().item() - record["feedback_norm"]) > 1e-12:
            raise ValueError("Frozen feedback projection differs from training archive")
        with track_gga_calls() as calls:
            synthetic_rows.extend(synthetic(model, record, selected, HydraulicTransportFeedback(), seed))
        if calls.n1_calls or sha256_tensors(model.state_dict()) != weight_hash:
            raise ValueError("Nominal feedback audit modified state or solved fault objectives")
        runs.append({"seed": seed, "column_norms": norms, "checkpoint_sha256": sha256_file(ckpt),
                     "synthetic_calls": calls.to_dict(), "weights_sha256": weight_hash})
        models[seed] = model
    with track_gga_calls() as calls:
        real = balerma(models, read(args.balerma), args.tangent)
    if calls.n1_calls or any(sha256_tensors(models[r["seed"]].state_dict()) != r["weights_sha256"] for r in runs):
        raise ValueError("Balerma audit did not preserve frozen nominal feedback")
    _write_json(args.out, {"min_rebound": MIN_REBOUND, "runs": runs, "balerma_calls": calls.to_dict(),
                          "source_sha256": sha256_file(Path(__file__)), "balerma_input_sha256": sha256_file(args.balerma),
                          "summary": {"synthetic": summarize(synthetic_rows), "balerma": summarize(real)},
                          "synthetic": synthetic_rows, "balerma": real})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cold", "balerma", "tangent", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    run(p.parse_args())
