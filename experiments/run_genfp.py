"""Train or evaluate the unified GenFP edge policy on a frozen domain protocol."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from src.datasets import generate_delaunay_dataset, recommended_fullcover_scenarios
from src.determinism import batch_fingerprint, enable_strict_determinism, model_weights_sha256, sha256_file
from src.genfp_history import MarginalHistoryResponse
from src.genfp_policy import EdgeResponse, terminal_objective
from src.genfp_rollout import Backtracking, run_genfp
from src.hanoi_hydraulics import generate_synthetic_water_dataset, load_epanet_wdn, load_hanoi_network
from src.hanoi_models import run_uniform_water
from src.ieee_grid import IEEE_BENCHMARK_CASES, load_ieee_grid
from src.physics import uniform_conductance
from src.sndlib import load_sndlib_network
from src.tokyo_rail_bench import load_tokyo_rail_network
from src.transport_feedback import HydraulicTransportFeedback, LinearTransportFeedback


SCHEMA = "genfp_edge_response_v1"
DTYPE = torch.float64
WDNS = {
    "hanoi": (0.5, 0.3048, 1.0160), "pescara": (0.5, 0.1, 0.5), "zhijiang": (0.5, 0.15, 1.016),
    "modena": (0.0, 0.1, 0.5), "balerma": (0.0, 0.1, 0.65),
}
HANOI = {
    "base": ("base", "inp_initial", 1.0, 0.5),
    "multi-stress": ("multi_stress", "inp_initial", 1.05, 0.5),
    "tight": ("base", "literature_6056", 6_081_087.0 / 6_056_370.682034463, 0.0),
    "plus10": ("base", "inp_initial", 1.10, 0.5),
}
LINEAR_TASKS = {
    "suite_a_fullcover": ("multicommodity_fullcover", 0.5, 0.5),
    "suite_b_fullcover": ("multicommodity_fullcover", 0.75, 0.5),
    "suite_gamma1_5": ("multicommodity_fullcover", 1.5, 0.5),
    "suite_h1": ("steady_single_source", 0.5, 0.0),
}
LINEAR_TRANSFER_TASK = "suite_a_fullcover"
EDGE_HISTORY = "accepted_benefit_delta_v1"
FAST_CUDA_LINEAR = "fused_material_prepared_linear_v1"
SNDLIB_MAIN_CASES = (
    "abilene", "atlanta", "brain", "cost266", "dfn-bwin", "dfn-gwin", "di-yuan",
    "france", "geant", "germany50", "giul39", "india35", "janos-us", "janos-us-ca",
    "newyork", "nobel-eu", "nobel-germany", "nobel-us", "norway", "pdh", "pioro40",
    "polska", "sun", "ta1", "ta2", "zib54",
)
CASES = {"sndlib": SNDLIB_MAIN_CASES, "ieee": IEEE_BENCHMARK_CASES, "tokyo": ("tokyo",), "water-real": tuple(WDNS)}


def _source_hashes(protocol=None):
    files = ("material_coordinates", "transport_feedback", "material_update", "genfp_rollout", "genfp_policy",
             "physics", "generalized_physarum", "hanoi_hydraulics", "hanoi_models", "datasets")
    if protocol is not None and "edge_history" in protocol:
        files += ("genfp_history",)
    if protocol is not None and "cuda_backend" in protocol:
        files += ("material_cuda", "_material_cuda_kernel", "transport_cuda")
    return {name: sha256_file(ROOT / "src" / f"{name}.py") for name in files}


def _split_specs(domain, smoke, linear_task=LINEAR_TRANSFER_TASK):
    if domain == "linear":
        regime, _, weight = LINEAR_TASKS[linear_task]
        sizes = {"train": (192, 18, 24, 1001), "validation": (32, 18, 24, 2002), "id": (48, 18, 24, 3003),
                 "ood50": (24, 50, 50, 4050)}
        if weight > 0:
            sizes["ood100"] = (24, 100, 100, 4100)
        return {
            key: dict(num_graphs=(2 if key == "train" else 1) if smoke else n, n_min=lo, n_max=hi, seed=seed,
                      regime=regime, num_scenarios=1 if weight == 0 else (
                          16 if hi == 24 else recommended_fullcover_scenarios(hi)
                      ))
            for key, (n, lo, hi, seed) in sizes.items()
        }
    sizes = {"train": (64, 16, 26, 1101, 2), "validation": (20, 16, 26, 2202, 2),
             "id": (24, 18, 26, 3303, 3), "ood42": (16, 38, 46, 4404, 3)}
    return {
        key: dict(num_graphs=(2 if key == "train" else 1) if smoke else n, n_min=lo, n_max=hi, seed=seed, num_scenarios=k)
        for key, (n, lo, hi, seed, k) in sizes.items()
    }


def _protocol(args, adapter):
    protocol = {
        "domain": args.domain, "smoke": args.smoke, "dtype": "float64", "steps": args.steps,
        "adapter": asdict(adapter), "line_search": asdict(Backtracking()),
        "water_service_tolerance_m": 1e-4 if args.domain == "water" else 0.0,
        "synthetic_splits": _split_specs(args.domain, args.smoke, getattr(args, "linear_task", None) or LINEAR_TRANSFER_TASK),
    }
    if getattr(args, "edge_history", False):
        protocol["edge_history"] = EDGE_HISTORY
    if getattr(args, "fast_cuda", False):
        protocol["cuda_backend"] = FAST_CUDA_LINEAR
    return protocol


def _policy(protocol, device):
    cls = MarginalHistoryResponse if protocol.get("edge_history") == EDGE_HISTORY else EdgeResponse
    return cls().to(device=device, dtype=DTYPE)


def _initial(adapter, batch):
    if isinstance(adapter, HydraulicTransportFeedback):
        native = run_uniform_water(batch, d_min=adapter.native_min, d_max=adapter.native_max)
    else:
        native = uniform_conductance(batch.lengths, batch.budget, adapter.gamma, edge_mask=batch.edge_mask)
    return adapter.coordinates(batch).to_shares(native)


def _graphs(batch):
    for i in range(batch.batch_size):
        yield batch.slice(slice(i, i + 1))


def _rollout(adapter, graph, protocol, *, policy=None):
    candidate_solver = None
    if protocol.get("cuda_backend") == FAST_CUDA_LINEAR:
        from src.material_cuda import cuda_material_mirror_step
        from src.transport_cuda import PreparedCudaLinearFeedback
        adapter = PreparedCudaLinearFeedback(**asdict(adapter), batch=graph)
        candidate_solver = cuda_material_mirror_step
    if isinstance(policy, MarginalHistoryResponse):
        policy = policy.bind_rollout()
    return run_genfp(
        adapter, graph, _initial(adapter, graph), steps=protocol["steps"], response_policy=policy,
        service_tol_m=protocol["water_service_tolerance_m"], candidate_solver=candidate_solver,
    )


def _state_row(state, adapter, graph, protocol):
    if state is None:
        return None
    score = {
        key: (float(value.item()) if value.numel() == 1 else value.tolist())
        for key, value in state.feedback.scores.items() if value.is_floating_point()
    }
    if "nom_min_pressure" in score:
        tol = protocol["water_service_tolerance_m"]
        feasible = score["nom_max_deficit"] <= tol if tol else bool(state.feedback.service_feasible.item())
    else:
        feasible = bool(state.feedback.service_feasible.item())
    x = adapter.coordinates(graph).to_shares(state.feedback.native_design)
    return {"scores": score, "service_feasible": feasible, "material_residual": abs(x.sum().item() - 1.0),
            "native_design": state.feedback.native_design[graph.edge_mask].tolist()}


@torch.no_grad()
def _evaluate(adapter, batch, protocol, model):
    output = {"unit": [], "neural": []}
    for graph in _graphs(batch):
        for key, policy in (("unit", None), ("neural", model)):
            rollout = _rollout(adapter, graph, protocol, policy=policy)
            output[key].append({
                "last": _state_row(rollout.last, adapter, graph, protocol),
                "best_service": _state_row(rollout.best_service, adapter, graph, protocol),
                "trace": [asdict(row) for row in rollout.trace],
            })
    return output


@torch.no_grad()
def _validation(adapter, batch, protocol, model):
    return statistics.mean(_rollout(adapter, g, protocol, policy=model).last.feedback.objective.item() for g in _graphs(batch))


def _checkpoint_model(path, protocol, source, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(saved, dict) or saved.get("schema") != SCHEMA or saved.get("protocol") != protocol:
        raise ValueError("Checkpoint domain, rollout, or data protocol does not match this evaluation")
    if saved.get("source_sha256") != source:
        raise ValueError("Checkpoint implementation fingerprint does not match")
    model = _policy(protocol, device)
    model.load_state_dict(saved["state_dict"], strict=True)
    if not all(torch.isfinite(p).all() for p in model.parameters()) or model_weights_sha256(model) != saved["weight_sha256"]:
        raise ValueError("Checkpoint has nonfinite or mismatched weights")
    return model.eval(), saved


def _train(args, adapter, protocol, source, device, training, validation):
    model = _policy(protocol, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    data = list(_graphs(training))
    with torch.no_grad():
        denominators = [max(1e-12, abs(_rollout(adapter, g, protocol).last.feedback.objective.item())) for g in data]
    best = _validation(adapter, validation, protocol, model)
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    history = [{"epoch": 0, "validation_objective": best, "optimizer_steps": 0}]
    for epoch in range(1, args.epochs + 1):
        count, train_scores = 0, []
        for i in torch.randperm(len(data), device="cpu").tolist():
            optimizer.zero_grad(set_to_none=True)
            result = _rollout(adapter, data[i], protocol, policy=model)
            loss = (terminal_objective(result.last) / denominators[i]).mean()
            train_scores.append(loss.item())
            if not loss.requires_grad:
                continue
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite terminal training objective")
            loss.backward()
            if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):
                raise ValueError("Nonfinite GenFP gradient")
            optimizer.step()
            count += 1
        val = _validation(adapter, validation, protocol, model)
        history.append({"epoch": epoch, "validation_objective": val, "optimizer_steps": count,
                        "mean_train_ratio": statistics.mean(train_scores)})
        if val < best:
            best, best_state = val, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"epoch={epoch} validation={val:.9g} optimizer_steps={count}", flush=True)
    if not any(row["optimizer_steps"] for row in history):
        raise RuntimeError("No training graph produced an accepted differentiable update")
    model.load_state_dict(best_state)
    info = {
        "schema": SCHEMA, "protocol": protocol, "source_sha256": source, "weight_sha256": model_weights_sha256(model),
        "state_dict": best_state, "seed": args.seed, "lr": args.lr, "history": history,
        "split_sha256": {"train": batch_fingerprint(training), "validation": batch_fingerprint(validation)},
    }
    return info


def _real_case(suite, name, adapter, device):
    if suite == "water-real":
        graph, _ = load_epanet_wdn(name, dtype=DTYPE)
        lam, lower, upper = WDNS[name]
        adapter = replace(adapter, lambda_fail=lam, native_min=lower, native_max=upper)
    elif suite == "hanoi-regimes":
        demand, ref, scale, lam = HANOI[name]
        graph, _ = load_hanoi_network(demand_mode=demand, budget_reference=ref, budget_scale=scale, dtype=DTYPE)
        adapter = replace(adapter, lambda_fail=lam)
    elif suite == "tokyo":
        graph, _ = load_tokyo_rail_network(dtype=DTYPE)
    elif suite == "ieee":
        graph, _ = load_ieee_grid(name, dtype=DTYPE)
    else:
        graph, _ = load_sndlib_network(name, dtype=DTYPE)
    return graph.to(device), adapter


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--domain", required=True, choices=("linear", "water"))
    parser.add_argument("--suite", required=True, choices=("synthetic", *CASES))
    parser.add_argument("--with-hanoi", action="store_true")
    parser.add_argument("--linear-task", choices=LINEAR_TASKS, help="Synthetic linear task; real transfer uses suite_a_fullcover")
    parser.add_argument("--edge-history", action="store_true", help="Enable the accepted-step marginal-benefit change observation")
    parser.add_argument("--fast-cuda", action="store_true", help="Use the fused candidate and prepared linear CUDA feedback")
    parser.add_argument("--case", action="append", help="Choose named real cases; repeat to select several")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda", "auto"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--smoke", action="store_true", help="Use disjoint tiny synthetic sample counts, keeping protocol identity separate")
    args = parser.parse_args(argv)
    if args.epochs is None:
        args.epochs = 2 if args.smoke else 35
    if args.steps < 1 or args.epochs < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Expected positive steps, epochs, and finite learning rate")
    if args.suite != "synthetic" and (args.domain != ("water" if args.suite == "water-real" else "linear") or args.checkpoint is None):
        parser.error("Real transfer requires a frozen checkpoint from the matching domain")
    if args.with_hanoi and (args.suite, args.domain) != ("synthetic", "water"):
        parser.error("Hanoi regimes go with the synthetic water experiment")
    if args.linear_task is not None and (args.suite, args.domain) != ("synthetic", "linear"):
        parser.error("--linear-task only selects synthetic linear training or evaluation")
    allowed = tuple(HANOI) if args.with_hanoi else CASES.get(args.suite, ())
    names = allowed if args.case is None else tuple(args.case)
    if len(set(names)) != len(names) or not all(name in allowed for name in names):
        parser.error(f"Invalid or repeated case; expected a subset of {allowed}")

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if args.fast_cuda and (args.domain != "linear" or device.type != "cuda"):
        parser.error("--fast-cuda requires the linear domain and a CUDA device")
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    det = enable_strict_determinism(args.seed)
    linear_task = args.linear_task or LINEAR_TRANSFER_TASK
    _, gamma, lambda_fail = LINEAR_TASKS[linear_task]
    adapter = (
        LinearTransportFeedback(gamma=gamma, lambda_fail=lambda_fail)
        if args.domain == "linear" else HydraulicTransportFeedback()
    )
    protocol = _protocol(args, adapter)
    source = _source_hashes(protocol)
    if args.checkpoint is not None:
        model, saved = _checkpoint_model(args.checkpoint, protocol, source, device)
    args.out_dir.mkdir(parents=True, exist_ok=False)
    if args.checkpoint is None:
        generator = generate_delaunay_dataset if args.domain == "linear" else generate_synthetic_water_dataset
        specs = protocol["synthetic_splits"]
        training, val = (generator(**specs[key], dtype=DTYPE).to(device) for key in ("train", "validation"))
        saved = _train(args, adapter, protocol, source, device, training, val)
        args.checkpoint = args.out_dir / "edge_policy.pt"
        torch.save(saved, args.checkpoint)
        model, _ = _checkpoint_model(args.checkpoint, protocol, source, device)

    report = {
        "schema": SCHEMA, "suite": args.suite, "protocol": protocol, "source_sha256": source,
        "linear_task": linear_task if args.domain == "linear" else None,
        "runner_sha256": sha256_file(__file__), "determinism": det, "checkpoint_sha256": sha256_file(args.checkpoint),
        "weight_sha256": saved["weight_sha256"], "checkpoint_seed": saved["seed"],
        "train_split_sha256": saved["split_sha256"], "training": saved["history"], "evaluation": {},
    }

    def score(key, graph, case_adapter):
        report["evaluation"][key] = {
            "input_sha256": batch_fingerprint(graph), "adapter": asdict(case_adapter),
            "methods": _evaluate(case_adapter, graph, protocol, model),
        }
        print(f"evaluated {key}: {graph.batch_size} graph(s)", flush=True)

    if args.suite == "synthetic":
        generator = generate_delaunay_dataset if args.domain == "linear" else generate_synthetic_water_dataset
        for key, spec in protocol["synthetic_splits"].items():
            if key not in ("train", "validation"):
                score(key, generator(**spec, dtype=DTYPE).to(device), adapter)
    for name in names:
        graph, active_adapter = _real_case("hanoi-regimes" if args.with_hanoi else args.suite, name, adapter, device)
        score(name, graph, active_adapter)
    (args.out_dir / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
