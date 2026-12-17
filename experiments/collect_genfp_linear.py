"""Collect only complete, fingerprint-checked five-seed linear rows."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev

from audit_genfp_linear import SPLIT_NAMES, read_archives
from run_genfp import CASES, LINEAR_TASKS, LINEAR_TRANSFER_TASK


SEEDS = tuple(range(5))
METHODS = ("GraphGPS_RRWP", "FSNet_2025_15", "LearnedMirrorDescent_L2O")


def _positive(value):
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"Nonpositive or nonfinite linear score: {value}")
    return value


def _read_metrics(folder, seed):
    path = folder / "metrics.json"
    if not path.is_file():
        return None
    try:
        row = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    if (row["checkpoint_seed"], row["protocol"]["domain"], row["protocol"]["smoke"], row["protocol"]["steps"]) != (
        seed, "linear", False, 15,
    ):
        raise ValueError(f"Unexpected checkpoint or protocol in {path}")
    history = row["training"]
    if [e["epoch"] for e in history] != list(range(36)) or not any(e["optimizer_steps"] for e in history):
        raise ValueError(f"Incomplete training history in {path}")
    return row


def _objectives(metric, split, expected_hash, n):
    item = metric["evaluation"][split]
    if item["input_sha256"] != expected_hash:
        raise ValueError(f"Input fingerprint mismatch for {split}")
    scores = {}
    for mode in ("unit", "neural"):
        rows = item["methods"][mode]
        if len(rows) != n:
            raise ValueError(f"Unexpected graph count for {split}")
        for row in rows:
            if row["last"]["material_residual"] > 1e-10 or not row["last"]["service_feasible"]:
                raise ValueError(f"Invalid material or service output for {split}/{mode}")
        scores[mode] = [_positive(row["last"]["scores"]["total"]) for row in rows]
    return scores


def _gaps(scores, refs):
    return mean(100 * (s / _positive(r) - 1) for s, r in zip(scores, refs, strict=True))


def _new_columns(records, refs):
    out = {}
    for label in ("neural", "unit"):
        per_seed = [_gaps(record[label], refs) for record in records]
        out[label] = {"gap_pct": mean(per_seed), "seed_std_pp": stdev(per_seed), "per_seed_gap_pct": per_seed}
    neural = [mean(row) for row in zip(*(part["neural"] for part in records), strict=True)]
    unit = [mean(row) for row in zip(*(part["unit"] for part in records), strict=True)]
    out["paired_neural_minus_unit_pct"] = _gaps(neural, unit)
    out["paired_wins"] = sum(a < b for a, b in zip(neural, unit, strict=True))
    return out


def collect(root, audit_path, archives_path):
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    archive, hashes = read_archives(archives_path)
    if hashes != audit["archive_sha256"]:
        raise ValueError("Audited archive fingerprints no longer match")
    output = {"archive_sha256": hashes, "synthetic": {}, "real": {}}
    training = {}
    for task, (_, gamma, weight) in LINEAR_TASKS.items():
        training[task] = {}
        for seed in SEEDS:
            path = Path(f"{task}_s{seed}")
            location = root / path if task == LINEAR_TRANSFER_TASK and seed < 2 else root / "cpu_queue" / path
            record = _read_metrics(location, seed)
            if record is not None:
                adapter = record["protocol"]["adapter"]
                if record["suite"] != "synthetic" or (adapter["gamma"], adapter["lambda_fail"]) != (gamma, weight):
                    raise ValueError(f"Linear training task mismatch: {location}")
                training[task][seed] = record
        output["synthetic"][task] = {"ready_seeds": list(training[task]), "rows": {}}
        for split, expected in audit["synthetic"][task].items():
            saved = archive["synthetic"]["synthetic"][task][SPLIT_NAMES[split]]
            library = saved["methods"]
            refs = library["Best_Known_Ref"]["per_graph_mean_total"]
            columns = {key: _gaps(library[key]["per_graph_mean_total"], refs) for key in METHODS}
            columns["legacy_np"] = _gaps(library["NeuralPhysarum_TransferImpedance"]["per_graph_mean_total"], refs)
            scores = [_objectives(r, split, expected["input_sha256"], len(refs)) for r in training[task].values()]
            new = _new_columns(scores, refs) if len(scores) == len(SEEDS) else None
            output["synthetic"][task]["rows"][split] = {"graphs": len(refs), "archive_gap_pct": columns, "new": new}

    for suite in ("sndlib", "ieee", "tokyo"):
        expected = audit["real"][suite]
        cases = CASES[suite]
        saved = archive[suite]
        if suite == "tokyo":
            reference = saved["main_table"]["Best_Known_Ref"]["total"]
            external = archive["tokyo_external"]
            if not math.isclose(reference, external["ref_total"], rel_tol=1e-12):
                raise ValueError("Tokyo external reference mismatch")
            refs = [reference]
            columns = {
                "GraphGPS_RRWP": external["results"]["GraphGPS_RRWP"]["mean_gap_pct"],
                "FSNet_2025_15": external["results"]["FSNet-style_T15"]["mean_gap_pct"],
                "LearnedMirrorDescent_L2O": saved["main_table"]["LearnedMirrorDescent_L2O_T15"]["gap_vs_ref_pct"],
                "legacy_np": saved["main_table"]["NeuralPhysarum_TI_Full_T15"]["gap_vs_ref_pct"],
            }
        else:
            by_case = saved["networks" if suite == "sndlib" else "cases"]
            refs = [by_case[k]["methods"]["Best_Known_Ref"]["total"] for k in cases]
            columns = {
                key: _gaps([by_case[k]["methods"][method]["total"] for k in cases], refs)
                for key, method in (
                    *[(m, m) for m in METHODS], ("legacy_np", "NeuralPhysarum_TI_Full"),
                )
            }
        rows = {}
        for seed in SEEDS:
            current = _read_metrics(root / "transfer" / f"{suite}_s{seed}", seed)
            if current is None:
                continue
            train = training[LINEAR_TRANSFER_TASK].get(seed)
            if (
                current["suite"] != suite or train is None or current["weight_sha256"] != train["weight_sha256"]
                or current["protocol"] != train["protocol"] or set(current["evaluation"]) != set(cases)
            ):
                raise ValueError(f"Invalid or mismatched frozen transfer {suite}/seed{seed}")
            scores = [_objectives(current, k, expected[k]["input_sha256"], 1) for k in cases]
            rows[seed] = {mode: [part[mode][0] for part in scores] for mode in ("neural", "unit")}
        output["real"][suite] = {
            "cases": list(cases), "ready_seeds": list(rows), "archive_gap_pct": columns,
            "new": _new_columns(list(rows.values()), refs) if len(rows) == len(SEEDS) else None,
        }
    output["complete"] = (
        all(len(row["ready_seeds"]) == len(SEEDS) for row in output["synthetic"].values())
        and all(len(row["ready_seeds"]) == len(SEEDS) for row in output["real"].values())
    )
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run-root", type=Path, required=True)
    cli.add_argument("--archives", type=Path, required=True)
    cli.add_argument("--audit", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    result = collect(args.run_root, args.audit, args.archives)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
    print(f"complete={result['complete']}")
