"""Score frozen Neural Physarum weights on the established Suite A main table."""

import argparse
import json
from pathlib import Path
import math

import torch

from eval_genfp_factorized_main import _groups, read_archives, SPLIT_NAMES
from run_neural_physarum_v2 import TASK, _evaluate_policy, _write_json
from src.determinism import batch_fingerprint, enable_strict_determinism, sha256_file
from src.neural_physarum_v2 import NeuralPhysarumV2


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("historical", type=Path)
    parser.add_argument("archives", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", required=True, type=int, choices=range(5))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = torch.device(args.device)
    enable_strict_determinism(args.seed)
    run = args.weights / f"seed{args.seed}"
    protocol = _read(run / "protocol.json")
    weight_path = run / "rung3" / "best.pt"
    fingerprint = sha256_file(weight_path)
    if protocol["seed"] != args.seed or protocol["task"] != TASK:
        raise ValueError("Checkpoint task or seed differs from Suite A")
    if fingerprint != protocol["models"]["3"]["checkpoint_sha256"]:
        raise ValueError("Checkpoint fingerprint differs from frozen validation run")
    spec = torch.load(weight_path, map_location="cpu", weights_only=True)
    policy = NeuralPhysarumV2(
        3, width=spec["width"], max_action=spec["max_action"],
        observation_encoding=spec["observation_encoding"], pointwise_gru=spec["pointwise_gru"],
        detach_physics_obs=spec["detach_physics_obs"],
        backbone=spec.get("backbone", "gnn"), physprop_mode=spec.get("physprop_mode", "full"),
    ).to(device=device, dtype=torch.float64).eval()
    policy.load_state_dict(spec["state_dict"])
    history = _read(args.historical)
    archive, hashes = read_archives(args.archives)
    if history["archive_sha256"] != hashes:
        raise ValueError("Historical main-table archives have different hashes")
    historical_rows = {(r["group"], r["key"], r["idx"]): r for r in history["records"]}
    seen = set()
    output = {"seed": args.seed, "checkpoint_sha256": fingerprint, "variant": protocol["variant"],
              "device": str(device), "archive_sha256": hashes,
              "historical_sha256": sha256_file(args.historical), "records": []}
    for group, key, pool in _groups():
        archive_fp = batch_fingerprint(pool)
        if group == "synthetic":
            methods = archive["synthetic"]["synthetic"]["suite_a_fullcover"][SPLIT_NAMES[key]]["methods"]
            refs = methods["Best_Known_Ref"]["per_graph_mean_total"]
        elif group == "tokyo":
            refs = [archive[group]["main_table"]["Best_Known_Ref"]["total"]]
        else:
            name = "networks" if group == "sndlib" else "cases"
            refs = [archive[group][name][key]["methods"]["Best_Known_Ref"]["total"]]
        if len(refs) != pool.batch_size:
            raise ValueError(f"Reference length differs for {group}/{key}")
        for idx, ref in enumerate(refs):
            identity = (group, key, idx)
            if historical_rows[identity]["inputs_sha256"] != archive_fp:
                raise ValueError(f"Input fingerprint differs for {group}/{key}/{idx}")
            if not math.isfinite(ref) or ref <= 0:
                raise ValueError(f"Invalid objective reference for {group}/{key}/{idx}")
            graph = pool.slice(slice(idx, idx + 1)).to(device)
            row = _evaluate_policy(policy, graph)
            output["records"].append({"group": group, "key": key, "idx": idx, "reference": ref,
                                      "archive_inputs_sha256": archive_fp, **row})
            seen.add(identity)
        print(f"seed={args.seed} {group}/{key}: {len(refs)} graphs", flush=True)
    if seen != set(historical_rows):
        raise ValueError("Incomplete historical table coverage")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _write_json(args.output, output)


if __name__ == "__main__":
    main()
