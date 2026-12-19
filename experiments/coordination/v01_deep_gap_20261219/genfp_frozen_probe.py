#!/usr/bin/env python3
"""Read-only native V0.1 baseline replay and frozen-cut counterfactual probe.

Requires the complete original repository, PyTorch and existing CPU FP64 V0.1
checkpoints. No train function, optimizer, model export or real-data loader is
called. The only data input accepted is a SHA-locked public/tasks.pt explicitly
declared synthetic development. Counterfactual results never enter the baseline
trajectory. This script does NOT claim a new closed-loop recovery improvement.

Usage: python genfp_frozen_probe.py --manifest manifest.json --out records.json
       python genfp_frozen_probe.py --example-manifest
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from genfp_deep_gap_diagnostic import (COMMIT, SCHEMA, movement, native_use,
    shrink_native, direction_endpoint, prespecified_directions, match_directions)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def example_manifest():
    return {"schema": "genfp.deep-gap.manifest.v1", "commit": COMMIT,
        "split": "synthetic_development", "repo": "/absolute/Graph-Neural-Physarum",
        "data": {"path": "/absolute/archive/authorized/public/tasks.pt",
                 "sha256": "REPLACE_WITH_EXISTING_PUBLIC_TASKS_SHA256",
                 "origin": "public_synthetic_development"},
        "candidate_manifest": {"path": "/absolute/archive/genfp_unified_20261218/candidate.json",
                               "sha256": "REPLACE_WITH_FROZEN_CANDIDATE_JSON_SHA256"},
        "weights": [{"seed": i,
                     "path": f"/absolute/archive/genfp_unified_20261218/qualified/micro_{i}.pt",
                     "sha256": "COPY_FROM_FROZEN_CANDIDATE_NOT_A_NEW_MODEL"} for i in (0, 1)],
        "cut_steps": [0, 3, 7, 14], "group_size": 3, "random_seed": 20261219,
        "max_linear_score_mismatch": .05,
        "expected_event_count": 223,
        "expected_recovered": {"0": 187, "1": 182},
        "deep_cohort_note": "Keep both normalized and native-relative gaps; bind published 84 to archived event IDs before claiming reproduction."}


def verified_file(item):
    p = Path(item["path"]).expanduser().resolve(strict=True)
    expected = item["sha256"]
    if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise ValueError(f"A real pre-existing SHA256 is required for {p.name}")
    if digest(p) != expected:
        raise ValueError(f"Frozen file hash mismatch: {p.name}")
    return p


def preflight(manifest):
    if manifest.get("schema") != "genfp.deep-gap.manifest.v1" or manifest.get("commit") != COMMIT:
        raise ValueError("Manifest must pin the requested V0.1 commit")
    if manifest.get("split") != "synthetic_development":
        raise ValueError("Only synthetic_development is allowed; no confirmation/real holdout loader exists")
    item = manifest["data"]
    if item.get("origin") != "public_synthetic_development":
        raise ValueError("Dataset provenance must explicitly identify the public synthetic panel")
    # Check the path class BEFORE hashing/opening any dataset bytes.
    data = Path(item["path"]).expanduser().resolve(strict=True)
    lower = str(data).lower()
    if data.name != "tasks.pt" or data.parent.name != "public":
        raise ValueError("Only the existing public/tasks.pt development panel is accepted")
    if any(token in lower for token in ("holdout", "withheld", "sealed_real", "fadu", "kl936", "kl_936")):
        raise ValueError("A protected confirmation dataset path is forbidden")
    data = verified_file(item)
    repo = Path(manifest["repo"]).expanduser().resolve(strict=True)
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()
    if git("rev-parse", "HEAD") != COMMIT:
        raise ValueError("Use a detached checkout of exactly c88151c; no current-main substitution")
    # Checks all tracked source, including indirect solvers. No source edits are
    # needed for hooks: dataclass callbacks are replaced in diagnostic memory.
    if git("diff", "--name-only", COMMIT, "--", "src", "experiments"):
        raise ValueError("The checked-out source contains changes relative to V0.1")
    if git("ls-files", "--others", "--exclude-standard", "--", "src", "experiments"):
        raise ValueError("Untracked source may shadow frozen imports")
    candidate_path = verified_file(manifest["candidate_manifest"])
    candidate = json.loads(candidate_path.read_text())
    weights = {}
    for item in manifest["weights"]:
        seed = int(item["seed"])
        if seed not in (0, 1) or seed in weights:
            raise ValueError("Exactly the existing two microvascular seeds are required")
        path = verified_file(item)
        if item["sha256"] != candidate["weights"][f"micro_{seed}"]["sha256"]:
            raise ValueError("Weight is not the frozen V0.1 microvascular candidate")
        weights[seed] = path
    if set(weights) != {0, 1}:
        raise ValueError("Both frozen seed checkpoints are required")
    steps = manifest.get("cut_steps", [0, 3, 7, 14])
    if not steps or any(type(t) is not int or t < 0 or t > 14 for t in steps) or len(set(steps)) != len(steps):
        raise ValueError("Preregister unique cut steps in 0..14")
    mismatch = manifest.get("max_linear_score_mismatch", .05)
    if not isinstance(mismatch, (int, float)) or not np.isfinite(mismatch) or mismatch < 0.:
        raise ValueError("Preregister a nonnegative normalized current-score mismatch tolerance")
    if "deep_event_ids" in manifest:
        names = manifest["deep_event_ids"]
        if (not isinstance(names, list) or any(not isinstance(k, str) for k in names) or
                len(set(names)) != len(names) or len(names) != manifest.get("expected_deep_event_count", 84)):
            raise ValueError("Published deep-event IDs must be unique and match the preregistered count")
    elif "expected_deep_event_count" in manifest:
        raise ValueError("A published deep count needs its archived event-ID list, not an inferred threshold")
    return repo, data, weights, candidate_path


def model_digest(net):
    h = hashlib.sha256()
    for name, tensor in sorted(net.state_dict().items()):
        a = tensor.detach().cpu().contiguous().numpy()
        h.update(name.encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def graph_ids(ds):
    ids = []
    for i, valid in enumerate(ds.top.edge_mask):
        h = hashlib.sha256()
        for a in (ds.top.edge_index[i, :, valid].detach().cpu().numpy(),
                  ds.chart.lengths[i, valid].detach().cpu().numpy()):
            h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
        ids.append(h.hexdigest())
    return ids


def readings(obs, task, initial):
    eq = obs.equilibrium
    obj = eq.service
    cost, scored, success = task.score(obs, initial)
    raw = obj.margin(eq.state)
    gap = (-raw).clamp_min(0.).masked_fill(~obj.mask, 0.).amax(1)
    actual = eq.state.q.abs() if obj.edge else eq.state.p
    physical = (obj.direction*(obj.limit-actual)).clamp_min(0.).masked_fill(~obj.mask, 0.)
    native_gap = physical.amax(1)
    relative = (physical/obj.limit.abs().clamp_min(1e-30)).masked_fill(~obj.mask, 0.).amax(1)
    return {"cost": cost, "feasible": scored >= 0., "success": success,
            "gap_normalized": gap, "gap_native": native_gap, "gap_relative_native": relative}


def numpy(x):
    return x.detach().cpu().numpy()


def one_step_candidates(ds, x, y, b, manifest, ids, step):
    """Return material endpoints before physical queries, using a fixed rule."""
    batch, edges = x.shape
    family_names = {"support": ["support_joint", "support_top1", "support_topk", "support_randomk"],
                    "topology": ["adjacent_pair", "matched_null_pair", "pair_best_single"],
                    "amplitude": ["amplitude_half", "amplitude_full", "amplitude_double"]}
    tables = {family: {name: x.clone() for name in names} for family, names in family_names.items()}
    infos = {family: [{} for _ in range(batch)] for family in tables}
    for i in range(batch):
        valid = numpy(ds.top.edge_mask[i])
        xx, yy, bb = numpy(x[i])[valid], numpy(y[i])[valid], numpy(b[i])[valid]
        lo, hi = numpy(ds.chart.lower[i])[valid], numpy(ds.chart.upper[i])[valid]
        ee = numpy(ds.top.edge_index[i]).T[valid]
        cap = movement(xx, yy)
        random_seed = int(manifest.get("random_seed", 20261219)) ^ int(ids[i][:8], 16) ^ step
        directions, meta = prespecified_directions(xx, yy, bb, ee, seed=random_seed,
                                                   group_size=int(manifest.get("group_size", 3)))
        for family in ("support", "topology"):
            names = family_names[family]
            if not all(name in directions for name in names) or cap <= 1e-12:
                infos[family][i] = {**meta, "identifiable": False, "reason": "missing_group_or_zero_movement"}
                continue
            if family == "topology" and abs(meta["linear_score_mismatch"]) > manifest.get("max_linear_score_mismatch", .05):
                infos[family][i] = {**meta, "identifiable": False, "reason": "no_null_with_preregistered_linear_score_match"}
                continue
            target, common = match_directions(xx, {name: directions[name] for name in names}, cap, lo, hi)
            for name, endpoint in target.items():
                tables[family][name][i, ds.top.edge_mask[i]] = x.new_tensor(endpoint)
            infos[family][i] = {**meta, "identifiable": common > 1e-12, "common_movement": common}
        for name, factor in [("amplitude_half", .5), ("amplitude_full", 1.), ("amplitude_double", 2.)]:
            endpoint, moved = direction_endpoint(xx, yy-xx, factor*cap, lo, hi)
            tables["amplitude"][name][i, ds.top.edge_mask[i]] = x.new_tensor(endpoint)
            infos["amplitude"][i][name] = {"requested_factor": factor,
                "achieved_factor": moved/cap if cap > 1e-12 else 0.,
                "certified_requested_amount": abs(moved-factor*cap) <= 2e-9}
        infos["amplitude"][i]["identifiable"] = cap > 1e-12
    return tables, infos


def roundtrip_torch(ds, x, endpoint, torch, box_softmax):
    use = torch.zeros_like(x)
    for i, valid in enumerate(ds.top.edge_mask):
        u = native_use(numpy(x[i, valid]), numpy(endpoint[i, valid]),
                       numpy(ds.chart.lower[i, valid]), numpy(ds.chart.upper[i, valid]))
        use[i, valid] = x.new_tensor(u)
    z = box_softmax(x.masked_fill(~ds.top.edge_mask, 1.).log()-8.*use, ds.chart)
    torch.testing.assert_close(z, endpoint, atol=2e-10, rtol=0.)
    ds.chart.require_feasible(z)
    return z


def run(manifest, repo, data_path, weight_paths, candidate_path, linear_audit=False, manifest_path=None):
    # Import only after all access/provenance gates have passed.
    sys.path.insert(0, str(repo))
    import torch
    from src.genfp.aligned import AlignedPolicy
    from src.genfp.coordination import State
    from src.genfp.resource_frames import transport
    from src.box_softmax import box_softmax
    from experiments.unification.replay_release import case

    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    frozen_paths = [data_path, candidate_path, *weight_paths.values()]
    if manifest_path is not None:
        frozen_paths.append(manifest_path)
    frozen_files = {str(p): digest(p) for p in frozen_paths}
    tracked = subprocess.check_output(["git", "-C", str(repo), "ls-files", "src", "experiments"], text=True).splitlines()
    frozen_sources = {name: digest(repo/name) for name in tracked if name.endswith(".py")}
    script_paths = [Path(__file__).resolve(), Path(__file__).resolve().with_name("genfp_deep_gap_diagnostic.py")]
    script_hashes = {str(p): digest(p) for p in script_paths}
    jobs = torch.load(data_path, map_location="cpu", weights_only=True)
    models, initial_hashes = {}, {}
    for seed, path in weight_paths.items():
        payload = torch.load(path, map_location="cpu", weights_only=True)
        state = payload["weights"] if "weights" in payload else payload
        net = AlignedPolicy().double()
        net.load_state_dict(state, strict=True)
        net.eval().requires_grad_(False)
        if sum(p.numel() for p in net.parameters()) != 5115 or any(p.requires_grad for p in net.parameters()):
            raise ValueError("Unexpected candidate or non-frozen parameters")
        models[seed], initial_hashes[seed] = net, model_digest(net)
    ledger = {"baseline_equilibrium_states": 0, "baseline_forward_columns": 0,
              "baseline_transpose_columns": 0, "offline_equilibrium_states": 0,
              "offline_proposal_forward_columns": 0, "offline_proposal_transpose_columns": 0,
              "offline_actual_direction_forward_columns": 0,
              "reference_solves": 0, "training_updates": 0}
    record = {"schema": SCHEMA, "commit": COMMIT, "split": "synthetic_development",
              "source_hashes": frozen_files, "frozen_source_sha256": frozen_sources,
              "diagnostic_script_sha256": script_hashes,
              "configuration_sha256": hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
              "runtime_options": {"linear_audit": bool(linear_audit), "torch_version": str(torch.__version__),
                                  "numpy_version": np.__version__, "device": "cpu"},
              "trajectories": [], "counterfactuals": [],
              "proposal_diagnostics": [], "budget_ledger": ledger,
              "closed_loop_interventions_run": False,
              "counterfactual_design": {"cut_steps": manifest.get("cut_steps", [0, 3, 7, 14]),
                  "families": ["support", "topology", "price", "amplitude"],
                  "max_linear_score_mismatch": manifest.get("max_linear_score_mismatch", .05),
                  "inverse_executor_endpoint_span_max": 8.,
                  "span_boundary_note": "span=8 is the executor closure; finite sigmoid logits lie strictly inside"},
              "deep_definition": "both_reported_separately_published_84_requires_event_manifest"}
    published_deep = set(manifest.get("deep_event_ids", []))
    recovered = {0: 0, 1: 0}
    denominator = {0: 0, 1: 0}

    with torch.no_grad():
        for name, packet in jobs.items():
            if packet.get("kind") != "micro":
                continue
            if manifest.get("packets") and name not in manifest["packets"]:
                continue
            for block, sample in packet["blocks"].items():
                if not block.endswith("_event"):
                    continue
                ds, task = case("micro", block, sample)
                if not task.recovery:
                    raise ValueError("Only original public recovery-event blocks are probed")
                ids = graph_ids(ds)
                count = len(ds.initial)
                case_ids = [f"{name}/{block}/{i}" for i in range(count)]
                for seed, net in models.items():
                    x, memory = ds.initial.clone(), None
                    initial = None
                    history, travel = [], []
                    for t in range(16):
                        ds.chart.require_feasible(x)
                        obs = ds.observe(x, reference=False)
                        if obs.reference_solves != 0:
                            raise ValueError("Unexpected reference solve in a frozen baseline state")
                        ledger["baseline_equilibrium_states"] += count
                        if t == 0:
                            initial = obs
                        history.append({k: numpy(v).copy() for k, v in readings(obs, task, initial).items()})
                        if t == 15:
                            break
                        r = obs.equilibrium.response
                        before = r.calls.copy()
                        f, _ = transport(ds, x, task.policy_input(obs))
                        y, next_memory, diag = net(f, memory)
                        if (r.calls["forward"]-before["forward"], r.calls["transpose"]-before["transpose"]) != (count, 3*count):
                            raise ValueError("V0.1 decision feedback ledger changed")
                        ledger["baseline_forward_columns"] += count
                        ledger["baseline_transpose_columns"] += 3*count
                        travel.append(numpy(.5*(y-x).abs().sum(1)))
                        probe = f.probe*ds.initial
                        delta = y-x
                        cosine = (probe*delta).sum(1)/(probe.norm(dim=1)*delta.norm(dim=1)).clamp_min(1e-30)
                        for i, valid in enumerate(f.valid):
                            nn = int(valid.sum())
                            record["proposal_diagnostics"].append({"case_id": case_ids[i], "graph_id": ids[i],
                                "seed": seed, "step": t, "probe_actual_cosine": float(cosine[i]),
                                "negative_w_fraction": float((diag["w"][i, valid] < 0).double().mean()),
                                "sigmoid_saturation_fraction": float(((diag["use"][i, valid] < .01) |
                                                                      (diag["use"][i, valid] > .99)).double().mean()),
                                "flat_positive_slope_edges": int((r.positive[i, valid] == 0).sum()),
                                "resource_count": nn,
                                "active_bound_before": int(((x[i, valid] <= ds.chart.lower[i, valid]+1e-12) |
                                                            (x[i, valid] >= ds.chart.upper[i, valid]-1e-12)).sum()),
                                "active_bound_after": int(((y[i, valid] <= ds.chart.lower[i, valid]+1e-12) |
                                                           (y[i, valid] >= ds.chart.upper[i, valid]-1e-12)).sum())})
                        if t in manifest.get("cut_steps", [0, 3, 7, 14]):
                            tables, infos = one_step_candidates(ds, x, y, diag["b"], manifest, ids, t)
                            # All alternatives branch from EXACTLY the same x,
                            # memory and request, and get 1F+3T each. The full
                            # arm reuses its already-paid packet.
                            price_raw = {"full_matched": y}
                            for arm in ("current_uniform", "current_deficit", "binding_permuted", "no_request"):
                                old = r.calls.copy()
                                ff, _ = transport(ds, x, task.policy_input(obs))
                                prior = memory
                                if arm == "current_uniform":
                                    weight = ff.objects.double()/ff.objects.sum(1, True).clamp_min(1)
                                    ff = replace(ff, present=lambda ignored, p=ff.present, w=weight: p(w))
                                elif arm == "current_deficit":
                                    weight = (-ff.margin).clamp_min(0.)*ff.objects
                                    fallback = ff.objects.double()/ff.objects.sum(1, True).clamp_min(1)
                                    weight = torch.where(weight.sum(1, True) > 0.,
                                                         weight/weight.sum(1, True).clamp_min(1e-30), fallback)
                                    ff = replace(ff, present=lambda ignored, p=ff.present, w=weight: p(w))
                                elif arm == "binding_permuted":
                                    permutation = torch.arange(ff.margin.shape[1]).expand_as(ff.margin).clone()
                                    for row, mask in enumerate(ff.objects):
                                        live = mask.nonzero().flatten()
                                        if len(live) > 1:
                                            permutation[row, live] = live.roll(1)
                                    ff = replace(ff,
                                        pull=lambda w, p=ff.pull, perm=permutation: p(w.gather(1, perm)),
                                        present=lambda w, p=ff.present, perm=permutation: p(w.gather(1, perm)))
                                elif memory is not None:
                                    prior = State(memory.memory, torch.zeros_like(memory.request))
                                price_raw[arm] = net(ff, prior)[0]
                                if (r.calls["forward"]-old["forward"], r.calls["transpose"]-old["transpose"]) != (count, 3*count):
                                    raise ValueError("Counterfactual received unequal feedback permissions")
                                ledger["offline_proposal_forward_columns"] += count
                                ledger["offline_proposal_transpose_columns"] += 3*count
                            tables["price"] = {k: x.clone() for k in price_raw}
                            infos["price"] = []
                            for i, valid in enumerate(f.valid):
                                xx, lo, hi = numpy(x[i, valid]), numpy(ds.chart.lower[i, valid]), numpy(ds.chart.upper[i, valid])
                                amount = min(movement(xx, numpy(yy[i, valid])) for yy in price_raw.values())
                                for arm, yy in price_raw.items():
                                    target, _ = shrink_native(xx, numpy(yy[i, valid]), amount, lo, hi)
                                    tables["price"][arm][i, valid] = x.new_tensor(target)
                                infos["price"].append({"identifiable": amount > 1e-12, "common_movement": amount})
                            for family, endpoints in tables.items():
                                for arm, endpoint in endpoints.items():
                                    endpoint = roundtrip_torch(ds, x, endpoint, torch, box_softmax)
                                    offline_obs = ds.observe(endpoint, reference=False)
                                    if offline_obs.reference_solves != 0:
                                        raise ValueError("Unexpected reference solve in an offline counterfactual")
                                    measured = readings(offline_obs, task, initial)
                                    ledger["offline_equilibrium_states"] += count
                                    linear = None
                                    if linear_audit:
                                        dd, = r.forward(r.pulse(endpoint-x))
                                        obj = obs.equilibrium.service
                                        local_change = (dd.q*obs.equilibrium.state.q.sign() if obj.edge else dd.p)
                                        mm = obj.margin(obs.equilibrium.state)+obj.direction*local_change/obj.scale
                                        linear = (-mm).clamp_min(0.).masked_fill(~obj.mask, 0.).amax(1)
                                        ledger["offline_actual_direction_forward_columns"] += count
                                    for i in range(count):
                                        details = infos[family][i]
                                        record["counterfactuals"].append({"case_id": case_ids[i], "graph_id": ids[i],
                                            "seed": seed, "step": t, "family": family, "arm": arm,
                                            "identifiable": bool(details.get("identifiable", True)),
                                            "movement": float(.5*(endpoint[i]-x[i]).abs().sum()),
                                            "gap_before": float(history[-1]["gap_normalized"][i]),
                                            "gap_after": float(measured["gap_normalized"][i]),
                                            "native_gap_after": float(measured["gap_native"][i]),
                                            "feasible_after": bool(measured["feasible"][i]),
                                            "cost_after": float(measured["cost"][i]),
                                            "linear_gap_after": float(linear[i]) if linear is not None else None,
                                            "design_metadata": details,
                                            "feedback_permission": "shared_or_recomputed_1_forward_3_transpose",
                                            "physical_result_available_to_policy": False})
                        # The only continued trajectory is unchanged V0.1.
                        x, memory = y, next_memory
                    for i in range(count):
                        values = {k: [h[k][i].item() for h in history] for k in history[0]}
                        record["trajectories"].append({"case_id": case_ids[i], "graph_id": ids[i], "seed": seed,
                            "arm": "full", **values, "movement": [v[i].item() for v in travel],
                            "published_deep": case_ids[i] in published_deep if "deep_event_ids" in manifest else None})
                        recovered[seed] += any(values["success"])
                    denominator[seed] += count
                    print(f"{name}/{block} seed={seed}: {count} frozen trajectories complete", file=sys.stderr)
    if not record["trajectories"]:
        raise ValueError("No authorized microvascular recovery-event blocks found")
    if "deep_event_ids" in manifest:
        for seed in (0, 1):
            available = {r["case_id"] for r in record["trajectories"] if r["seed"] == seed}
            if not published_deep.issubset(available):
                raise ValueError("Archived published-deep event IDs are missing from this panel")
        record["published_deep_event_ids"] = sorted(published_deep)
        record["published_deep_cohort_verified"] = True
    expected = manifest.get("expected_event_count")
    if expected is not None and any(n != expected for n in denominator.values()):
        raise ValueError(f"Original event denominator not reproduced: {denominator}; expected {expected}")
    for seed, expected in manifest.get("expected_recovered", {}).items():
        if recovered[int(seed)] != expected:
            raise ValueError(f"Original frozen baseline recovery not reproduced for seed {seed}")
    for seed, net in models.items():
        if model_digest(net) != initial_hashes[seed]:
            raise ValueError("Model parameters or buffers changed during diagnostics")
    for path, before in frozen_files.items():
        if digest(path) != before:
            raise ValueError("Original source artifact changed during diagnostics")
    for name, before in frozen_sources.items():
        if digest(repo/name) != before:
            raise ValueError("Frozen V0.1 source changed during diagnostics")
    for path, before in script_hashes.items():
        if digest(path) != before:
            raise ValueError("Diagnostic implementation changed during its own run")
    record["weight_state_hashes_before_after_equal"] = initial_hashes
    record["baseline_validation"] = {"events_by_seed": denominator, "recovered_by_seed": recovered}
    record["interpretation"] = "Offline frozen-cut effects; no new trained model and no claimed closed-loop recovery gain."
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--example-manifest", action="store_true")
    p.add_argument("--linear-audit", action="store_true", help="Extra offline J*actual_delta columns; never policy-visible")
    a = p.parse_args()
    if a.example_manifest:
        print(json.dumps(example_manifest(), indent=2)); return
    if a.manifest is None or a.out is None:
        p.error("--manifest and --out are required; without them no dataset is accessed")
    if not __debug__:
        raise RuntimeError("Do not disable validation with python -O")
    if a.out.exists():
        raise FileExistsError("Choose a new output path; frozen artifacts are never replaced")
    manifest = json.loads(a.manifest.read_text())
    repo, data, weights, candidate = preflight(manifest)
    result = run(manifest, repo, data, weights, candidate, a.linear_audit, a.manifest)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    # Refuse overwriting source artifacts or a pre-existing result by accident.
    if a.out.exists():
        raise FileExistsError("Choose a new output path; frozen artifacts are never replaced")
    a.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(a.out)


if __name__ == "__main__":
    main()
