"""Measure the same FP64 GenFP training rollout on CPU and CUDA."""

import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict, replace
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch
from torch.profiler import ProfilerActivity, profile

import run_genfp as runner
from src import genfp_rollout as rollout


def bench(device, batch, weights, reps, *, hybrid=False, fused=False, prepared=False, trace=False):
    cpu_batch = batch
    batch = batch.to(device)
    adapter = runner.LinearTransportFeedback()
    if prepared:
        from src.transport_cuda import PreparedCudaLinearFeedback
        adapter = PreparedCudaLinearFeedback(**asdict(adapter), batch=batch)
    cpu_chart = adapter.coordinates(cpu_batch) if hybrid else None
    x = runner._initial(adapter, batch)
    model = runner.MarginalHistoryResponse().to(device=device, dtype=runner.DTYPE)
    model.load_state_dict(weights)
    mirror = rollout.material_mirror_step
    is_cuda = device.type == "cuda"

    def sync():
        if is_cuda:
            torch.cuda.synchronize(device)

    def work():
        model.zero_grad(set_to_none=True)
        result = rollout.run_genfp(adapter, batch, x, response_policy=model.bind_rollout(), steps=15)
        runner.terminal_objective(result.last).sum().backward()
        return result

    def mirror_on_cpu(chart, shares, benefit, **kwargs):
        kwargs = {key: val.cpu() if torch.is_tensor(val) else val for key, val in kwargs.items()}
        out = mirror(cpu_chart, shares.cpu(), benefit.cpu(), **kwargs)
        return replace(
            out, shares=out.shares.to(device), budget_residual=out.budget_residual.to(device),
            box_violation=out.box_violation.to(device),
        )

    if fused:
        from src.material_cuda import cuda_material_mirror_step
        mirror_impl = cuda_material_mirror_step
    else:
        mirror_impl = mirror_on_cpu if hybrid else mirror
    with patch.object(rollout, "material_mirror_step", mirror_impl):
        work()
        work()
        times = []
        for _ in range(reps):
            sync()
            start = perf_counter()
            result = work()
            sync()
            times.append(1000 * (perf_counter() - start))
    times_by_stage = {label: [] for label in ("material_ms", "physics_ms")}
    counts = Counter()

    def measured(label, op):
        def inner(*args, **kwargs):
            sync()
            start = perf_counter()
            out = op(*args, **kwargs)
            sync()
            times_by_stage[label].append(1000 * (perf_counter() - start))
            counts[label] += 1
            return out
        return inner

    if not hybrid:
        with ExitStack() as ctx:
            ctx.enter_context(patch.object(rollout, "material_mirror_step", measured("material_ms", mirror_impl)))
            ctx.enter_context(patch.object(
                runner.LinearTransportFeedback, "evaluate_for_update",
                measured("physics_ms", runner.LinearTransportFeedback.evaluate_for_update),
            ))
            sync()
            start = perf_counter()
            work()
            sync()
            stage_wall_ms = 1000 * (perf_counter() - start)
    else:
        stage_wall_ms = None

    events = None
    if trace:
        with patch.object(rollout, "material_mirror_step", mirror_impl):
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                work()
                sync()
        keys = ("aten::_local_scalar_dense", "aten::item", "aten::nonzero", "aten::linalg_solve",
                "cudaLaunchKernel", "cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaMemcpyAsync")
        events = {
            row.key: {"count": row.count, "host_self_ms": row.self_cpu_time_total / 1000}
            for row in prof.key_averages() if row.key in keys
        }
    summary = {
        "median_train_core_ms": median(times), "train_core_ms": times, "instrumented_wall_ms": stage_wall_ms,
        "stage_ms": {name: sum(v) for name, v in times_by_stage.items()} if not hybrid else None,
        "stage_calls": dict(counts), "profiler_events": events,
        "objective": result.last.feedback.objective.item(), "trials": [row.trials for row in result.trace],
        "statuses": [row.status for row in result.trace],
    }
    return summary, result.last.shares.detach().cpu()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--fused-material", action="store_true", help="Also measure the opt-in fused material root")
    parser.add_argument("--prepared-linear", action="store_true", help="Also batch chart checks and reuse geometry")
    parser.add_argument("--skip-hybrid", action="store_true", help="Do not rerun the prior hybrid diagnostic")
    parser.add_argument("--graph-index", type=int, default=0)
    args = parser.parse_args()
    settings = runner.enable_strict_determinism(0)
    data = runner.generate_delaunay_dataset(
        **runner._split_specs("linear", False)["train"], dtype=runner.DTYPE,
    )
    if not 0 <= args.graph_index < data.batch_size:
        parser.error("Training graph index out of range")
    graph = data.slice(slice(args.graph_index, args.graph_index + 1))
    weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    cpu, cpu_x = bench(torch.device("cpu"), graph, weights, args.repeats)
    gpu, gpu_x = bench(torch.device("cuda"), graph, weights, args.repeats, trace=args.profile)
    compared = [(gpu, gpu_x)]
    if not args.skip_hybrid:
        hybrid, hybrid_x = bench(torch.device("cuda"), graph, weights, args.repeats, hybrid=True)
        compared.append((hybrid, hybrid_x))
    if args.fused_material:
        fast, fast_x = bench(torch.device("cuda"), graph, weights, args.repeats, fused=True, trace=args.profile)
        compared.append((fast, fast_x))
    if args.prepared_linear:
        prepared, prepared_x = bench(
            torch.device("cuda"), graph, weights, args.repeats, fused=True, prepared=True, trace=args.profile,
        )
        compared.append((prepared, prepared_x))
    for summary, shares in compared:
        if cpu["trials"] != summary["trials"] or cpu["statuses"] != summary["statuses"]:
            raise ValueError("Execution traces diverged: timings would have different work")
        torch.testing.assert_close(cpu_x, shares, atol=1e-10, rtol=1e-9)
    report = {
        "determinism": settings, "train_graph_index": args.graph_index, "nodes": int(graph.node_mask.sum()),
        "edges": int(graph.edge_mask.sum()), "scenarios": graph.demands.shape[-1], "steps": 15,
        "checkpoint_sha256": runner.sha256_file(args.checkpoint),
        "cpu": cpu, "cuda": gpu,
    }
    if not args.skip_hybrid:
        report["cuda_with_cpu_material_diagnostic"] = hybrid
    if args.fused_material:
        report["cuda_fused_material"] = fast
    if args.prepared_linear:
        report["cuda_fused_prepared_linear"] = prepared
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
