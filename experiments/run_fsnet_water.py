"""Train FSNet's graph adapter and score common synthetic and real water tasks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import multiprocessing as mp
from pathlib import Path
from statistics import fmean
import time

import numpy as np
import torch

import run_genfp as datasets
from benchmark_np_water_anchors import water_score
from src.determinism import batch_fingerprint, enable_strict_determinism, sha256_file, sha256_tensors
from src.genfp_factorized import ConstantGlobalScalePolicy, bind_response
from src.genfp_rollout import run_genfp
from src.hanoi_hydraulics import EPANET_MULTI_WDN_SPECS, HydraulicConvergenceError, track_gga_calls
from src.neural_physarum_v2 import NeuralPhysarumV2, rollout, uniform_native_shares
from src.transport_feedback import HydraulicTransportFeedback
from experiments.baselines.fsnet_water import (
    AUTHOR_COMMIT, AUTHOR_SOLVER_SHA256, DIFF_ITERS, DISTANCE_WEIGHT, SOLVER,
    GraphWarmStart, load_author_solver, predictor_and_repair, water_shares,
)
from summarize_fault_readout_comparison import read
from summarize_np_water_causal import paired, read_arm
from train_np_water_anchors import BATCH_SIZE, SCORE_KEYS, SERVICE_TOL_M, _chunks, _write_json, selection_metrics


EPOCHS = 35
SEEDS = (0, 1)
LR = .0005
FIXED = .75
_WORKER_AUTHOR = None


def _batches(device):
    specs = datasets._split_specs("water", False)
    return lambda name: datasets.generate_synthetic_water_dataset(**specs[name], dtype=torch.float64).to(device)


def _record(metrics, index=0):
    out = {key: metrics[key][index].item() for key in SCORE_KEYS}
    if not all(np.isfinite(x) for x in out.values()) or out["total"] <= 0:
        raise FloatingPointError("Nonfinite or nonpositive exact water score")
    return out


def _row(graph, scores, shares=None, **all_fields):
    return {"inputs_sha256": batch_fingerprint(graph), "status": "scored", "anchors": {"15": scores},
            **({"material": shares[0].tolist()} if shares is not None else {}), **all_fields}


def _failure(graph, exc):
    return {"inputs_sha256": batch_fingerprint(graph), "status": "hydraulic_failure",
            "error": str(exc), "anchors": {"15": None}}


def score_fsnet(model, graph, adapter, author, *, full, fail_closed):
    rows = []
    model.eval()
    for one in _chunks(graph, 1):
        try:
            with track_gga_calls() as calls:
                y0, y1, chart, _ = predictor_and_repair(model, one, adapter, author, train=False)
            with torch.no_grad():
                shares = water_shares(y1, chart)
                chart.require_feasible(shares, atol=1e-12)
                score = _record(water_score(shares, chart, one, adapter))
                raw = _record(water_score(water_shares(y0, chart), chart, one, adapter)) if full else None
                extras = {"prediction_score": raw, "calls": calls.to_dict()} if full else {}
                rows.append(_row(one, score, shares if full else None, **extras))
        except HydraulicConvergenceError as exc:
            if fail_closed:
                raise
            rows.append(_failure(one, exc))
    return rows


def fsnet_loss(model, graph, adapter, author, refs):
    y0, y1, chart, problem = predictor_and_repair(model, graph, adapter, author, train=True)
    terminal = water_score(water_shares(y1, chart), chart, graph, adapter)["total"]
    objective = (terminal / refs).log().mean()
    distance = (y1 - y0).square().sum(-1).mean()
    pre = problem.ineq_resid(None, y0).square().sum(-1).mean()
    return objective + DISTANCE_WEIGHT * distance + (10. * pre if pre.detach() >= 1e3 else 0.)


def _check_fold(args, adapter, make_batch):
    fit, val = [make_batch(k) for k in ("train", "validation")]
    train_path, val_path = args.references / "train_refs.json", args.references / "selection_refs.json"
    training, selection = read(train_path), read(val_path)
    protocol = {"train_sha256": batch_fingerprint(fit), "selection_sha256": batch_fingerprint(val),
                "refs_sha256": sha256_file(train_path), "selection_refs_sha256": sha256_file(val_path)}
    values = fit.lengths.new_tensor([r["value"] for r in training["rows"]])
    if (training["adapter"] != asdict(adapter) or selection["selection_split_sha256"] != protocol["selection_sha256"]
            or [r["inputs_sha256"] for r in training["rows"]] != [batch_fingerprint(g) for g in _chunks(fit, 1)]
            or not bool((torch.isfinite(values) & (values > 0)).all())):
        raise ValueError("The synthetic split/reference protocol differs from the frozen NP protocol")
    return fit, val, values, selection["unit_rows"], protocol


def _update(model, optimizer, graph, adapter, author, refs):
    optimizer.zero_grad(set_to_none=True)
    loss = fsnet_loss(model, graph, adapter, author, refs)
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite FSNet objective")
    loss.backward()
    grads = [p.grad for p in model.parameters()]
    if any(g is None or not torch.isfinite(g).all() for g in grads):
        raise FloatingPointError("Disconnected or nonfinite FSNet parameter gradient")
    norm = torch.linalg.vector_norm(torch.cat([g.flatten() for g in grads])).item()
    optimizer.step()
    return loss.item(), norm


def _init_validation_worker(source):
    global _WORKER_AUTHOR
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _WORKER_AUTHOR = load_author_solver(source)


def _validate_chunk(job):
    weights, sub, adapter = job
    model = GraphWarmStart().to(sub.lengths)
    model.load_state_dict(weights, strict=True)
    return score_fsnet(model, sub, adapter, _WORKER_AUTHOR, full=False, fail_closed=True)


def _validation_rows(model, validation, adapter, author, executor, workers):
    if executor is None:
        return score_fsnet(model, validation, adapter, author, full=False, fail_closed=True)
    # Each worker still calls the stock solver on exactly one graph at a time.
    weights = {key: value.detach().clone() for key, value in model.state_dict().items()}
    chunk_size = (validation.batch_size + workers - 1) // workers
    jobs = [(weights, sub, adapter) for sub in _chunks(validation, chunk_size)]
    return [row for sub in executor.map(_validate_chunk, jobs) for row in sub]


def train(args, author):
    device = torch.device(args.device)
    det = enable_strict_determinism(args.seed)
    adapter, make_batch = HydraulicTransportFeedback(), _batches(device)
    fit, validation, refs, unit_rows, protocol = _check_fold(args, adapter, make_batch)
    model = GraphWarmStart().to(device=device, dtype=torch.float64)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    rng = np.random.default_rng(args.seed)
    if args.preflight:
        start = time.perf_counter()
        loss, grad = _update(model, opt, fit.slice(slice(0, BATCH_SIZE)), adapter, author, refs[:BATCH_SIZE])
        scores = score_fsnet(model, fit.slice(slice(0, BATCH_SIZE)), adapter, author, full=True, fail_closed=True)
        before = [r["prediction_score"]["nom_max_deficit"] for r in scores]
        after = [r["anchors"]["15"]["nom_max_deficit"] for r in scores]
        if grad == 0 or not any(a < b - 1e-7 for b, a in zip(before, after, strict=True)):
            raise ValueError("Preflight did not exercise nonlinear FSNet repair and task gradient")
        _write_json(args.out, {"training_loss": loss, "gradient_norm": grad, "seconds": time.perf_counter() - start,
                               "before_deficits_m": before, "after_deficits_m": after, "determinism": det})
        print(f"FSNet preflight {args.device}: gradient {grad:.5g}, deficits {before} -> {after}", flush=True)
        return

    args.out.mkdir(parents=True, exist_ok=False)
    if args.validation_workers < 1 or (args.validation_workers > 1 and device.type != "cpu"):
        raise ValueError("Parallel independent validation requires CPU and a positive worker count")
    executor = (ProcessPoolExecutor(max_workers=args.validation_workers, mp_context=mp.get_context("spawn"),
                                   initializer=_init_validation_worker, initargs=(args.author,))
                if args.validation_workers > 1 else None)
    try:
        fit_model(args, author, device, det, adapter, fit, validation, refs, unit_rows, protocol, model, opt, rng, executor)
    finally:
        if executor is not None:
            executor.shutdown()


def fit_model(args, author, device, det, adapter, fit, validation, refs, unit_rows, protocol, model, opt, rng, executor):
    best_path, history, best = args.out / "best.pt", [], None
    updates = 0
    for epoch in range(EPOCHS + 1):
        losses, grad_norms = [], []
        tick = time.perf_counter()
        if epoch:
            model.train()
            for index in np.split(rng.permutation(fit.batch_size), fit.batch_size // BATCH_SIZE):
                index = torch.as_tensor(index, device=device)
                loss, grad = _update(model, opt, fit.slice(index), adapter, author, refs[index])
                losses.append(loss)
                grad_norms.append(grad)
                updates += 1
        vals = _validation_rows(model, validation, adapter, author, executor, args.validation_workers)
        service, log_ratio = selection_metrics(vals, unit_rows)
        rank = (-service, log_ratio)
        if best is None or rank < best:
            best = rank
            torch.save({"seed": args.seed, "epoch": epoch, "state_dict": model.state_dict(),
                        "author_sha256": AUTHOR_SOLVER_SHA256, "protocol": protocol}, best_path)
        history.append({"epoch": epoch, "service": service, "log_ratio": log_ratio,
                        "train_loss": fmean(losses) if losses else None,
                        "max_gradient": max(grad_norms) if grad_norms else None,
                        "seconds": time.perf_counter() - tick})
        _write_json(args.out / "history.json", history)
        print(f"seed={args.seed} epoch={epoch} service={service} log_ratio={log_ratio:.7g}", flush=True)
    saved = torch.load(best_path, weights_only=True, map_location=device)
    model.load_state_dict(saved["state_dict"], strict=True)
    _write_json(args.out / "train.json", {"seed": args.seed, "best_epoch": saved["epoch"],
                "updates": updates, "device": args.device, "determinism": det, "history": history,
                "validation_workers": args.validation_workers,
                "parameter_count": sum(p.numel() for p in model.parameters()),
                "weights_sha256": sha256_file(best_path), "weight_tensor_sha256": sha256_tensors(model.state_dict()),
                "author_commit": AUTHOR_COMMIT, "author_sha256": AUTHOR_SOLVER_SHA256,
                "solver": SOLVER, "differentiable_iterations": DIFF_ITERS, **protocol})


def _load_model(root, s, device):
    folder = root / f"seed{s}"
    meta = read(folder / "train.json")
    path = folder / "best.pt"
    if (meta["weights_sha256"] != sha256_file(path) or meta["updates"] != EPOCHS * 8
            or meta["author_sha256"] != AUTHOR_SOLVER_SHA256 or meta["solver"] != SOLVER
            or meta["differentiable_iterations"] != DIFF_ITERS or meta["seed"] != s):
        raise ValueError("Incomplete or mismatched FSNet run")
    ckpt = torch.load(path, weights_only=True, map_location=device)
    best = min(meta["history"], key=lambda r: (-r["service"], r["log_ratio"]))["epoch"]
    if not (ckpt["seed"] == s and ckpt["epoch"] == best == meta["best_epoch"]
            and sha256_tensors(ckpt["state_dict"]) == meta["weight_tensor_sha256"]):
        raise ValueError("FSNet selected checkpoint does not match the validation winner")
    model = GraphWarmStart().to(device=device, dtype=torch.float64)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    return model.eval(), ckpt["protocol"], meta


@torch.no_grad()
def score_np(model, graph, adapter):
    chart = adapter.coordinates(graph)
    try:
        trace = rollout(model, chart, graph)
        x = trace.shares[-1]
        chart.require_feasible(x, atol=1e-12)
        return _row(graph, _record(water_score(x, chart, graph, adapter)), x)
    except HydraulicConvergenceError as exc:
        return _failure(graph, exc)


@torch.no_grad()
def control_rows(graph, adapter, scale):
    result = []
    for one in _chunks(graph, 1):
        chart = adapter.coordinates(one)
        start = uniform_native_shares(chart)
        policy = None if scale == 1. else bind_response(ConstantGlobalScalePolicy(scale).to(one.lengths), one)
        try:
            output = run_genfp(adapter, one, start, steps=15, response_policy=policy, service_tol_m=SERVICE_TOL_M)
            x = output.last.shares
            chart.require_feasible(x, atol=1e-10)
            result.append(_row(one, _record(water_score(x, chart, one, adapter)), x))
        except HydraulicConvergenceError as exc:
            result.append(_failure(one, exc))
    return result


def case_batch(name, device, adapter, make_batch):
    if name not in datasets.WDNS:
        return make_batch(name), adapter, None
    graph, configured = datasets._real_case("water-real", name, adapter, device)
    return graph, configured, sha256_file(Path(EPANET_MULTI_WDN_SPECS[name]["rel_path"]))


def restore_tangent(path, record, device):
    if sha256_file(path) != record["checkpoint_sha256"]:
        raise ValueError("Input NP checkpoint fingerprint changed")
    ckpt = torch.load(path, weights_only=True, map_location="cpu")
    if (ckpt["seed"], ckpt["epoch"], ckpt["rung"], ckpt["observation_encoding"],
            ckpt["pressure"], ckpt["hydraulic_fault_ratio"]) != (
            record["seed"], record["best_epoch"], 3, "bounded", "tangent", None):
        raise ValueError("Expected the archived tangent GNN-GRU policy")
    model = NeuralPhysarumV2(3, width=ckpt["width"], observation_encoding="bounded", pressure="tangent",
                            emergency_offset=ckpt["emergency_offset"]).to(device=device, dtype=torch.float64)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    return model.eval()


def reference_outputs(name, graph, adapter, root, device, np_runs):
    out = {}
    for seed in SEEDS:
        if name in datasets.WDNS:
            path = root / f"tangent{seed}/best_e{EPOCHS}.pt"
            incumbent = restore_tangent(path, np_runs[seed], device)
            out.setdefault("np", []).append([score_np(incumbent, one, adapter) for one in _chunks(graph, 1)])
        else:
            out.setdefault("np", []).append([{**r, "status": "scored"}
                                             for r in np_runs[seed]["evaluations"][name]])
    for tag, scale in (("unit", 1.), ("fixed", FIXED)):
        out[tag] = control_rows(graph, adapter, scale)
        paired(out[tag], out["np"][0])
    return out


def score_controls(args):
    if args.case == "all":
        raise ValueError("Control caching takes a single case")
    device = torch.device(args.device)
    enable_strict_determinism(0)
    graph, adapter, inp = case_batch(args.case, device, HydraulicTransportFeedback(), _batches(device))
    np_runs = {s: read_arm(args.references, "tangent", s, EPOCHS) for s in SEEDS}
    rows = reference_outputs(args.case, graph, adapter, args.references, device, np_runs)
    _write_json(args.out, {"case": args.case, "graph_sha256": batch_fingerprint(graph),
                          "adapter": asdict(adapter), "source_inp_sha256": inp, "fixed_scale": FIXED,
                          "np_checkpoint_hashes": [np_runs[s]["checkpoint_sha256"] for s in SEEDS], "rows": rows})


def score(args, author):
    device = torch.device(args.device)
    enable_strict_determinism(0)
    default_adapter, make_batch = HydraulicTransportFeedback(), _batches(device)
    runs, models, np_runs = {}, {}, {}
    for seed in SEEDS:
        model, fit_protocol, meta = _load_model(args.fit_root, seed, device)
        incumbent = read_arm(args.references, "tangent", seed, EPOCHS)
        if any(meta[k] != v or incumbent[k] != v for k, v in fit_protocol.items()):
            raise ValueError("Comparison uses different training/selection splits or references")
        models[seed] = model
        runs[str(seed)] = meta
        np_runs[seed] = incumbent
    outputs = {}
    names = ("id", "ood42", *datasets.WDNS) if args.case == "all" else (args.case,)
    np_hashes = [np_runs[s]["checkpoint_sha256"] for s in SEEDS]
    for name in names:
        graph, adapter, inp = case_batch(name, device, default_adapter, make_batch)
        digest = batch_fingerprint(graph)
        if args.control_dir is not None:
            cache = read(args.control_dir / f"{name}.json")
            if (cache["case"] != name or cache["graph_sha256"] != digest or cache["adapter"] != asdict(adapter)
                    or cache["np_checkpoint_hashes"] != np_hashes or cache["fixed_scale"] != FIXED
                    or cache["source_inp_sha256"] != inp):
                raise ValueError(f"Control cache differs from the frozen task: {name}")
            rows = cache["rows"]
        else:
            rows = reference_outputs(name, graph, adapter, args.references, device, np_runs)
        rows["fsnet"] = []
        for seed, model in models.items():
            rows["fsnet"].append(score_fsnet(model, graph, adapter, author, full=True, fail_closed=False))
            paired(rows["fsnet"][-1], rows["np"][seed])
            print(f"Scored FSNet {name} seed={seed}", flush=True)
        outputs[name] = {"adapter": asdict(adapter), "graph_sha256": digest, "rows": rows, "source_inp_sha256": inp}
        _write_json(args.out, {"service_tolerance_m": SERVICE_TOL_M, "fsnet_runs": runs,
                    "np_checkpoint_hashes": np_hashes, "cases": outputs})
        print(f"Completed exact common scoring for {name}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--author", type=Path, required=True)
    p.add_argument("--references", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--seed", type=int, choices=SEEDS, default=0)
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--fit-root", type=Path)
    p.add_argument("--controls-only", action="store_true")
    p.add_argument("--control-dir", type=Path)
    p.add_argument("--validation-workers", type=int, default=1)
    p.add_argument("--case", choices=("all", "id", "ood42", *datasets.WDNS), default="all")
    args = p.parse_args()
    torch.set_num_threads(1)
    author = load_author_solver(args.author)
    if args.controls_only:
        score_controls(args)
    elif args.fit_root is not None:
        score(args, author)
    else:
        train(args, author)


if __name__ == "__main__":
    main()
