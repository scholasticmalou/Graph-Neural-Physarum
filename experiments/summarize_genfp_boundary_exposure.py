"""Matched-head exposure contrasts with fixed and late-validation readouts."""

import argparse
from pathlib import Path

import torch

from benchmark_np_water_anchors import ANCHORS, anchor_loss
from run_neural_physarum_v2 import BATCH_SIZE, _chunks, _write_json
from src.determinism import enable_strict_determinism, sha256_file
from src.genfp_boundary_head import BoundaryMean
from summarize_genfp_boundary_heads import SPLITS, compare, directions, terminal
from summarize_np_water_causal import read
from train_genfp_boundary_exposure import (ARMS, EPOCHS, FIRST_SELECTION_EPOCH, MATCHED_UPDATE_EPOCH, PANEL_HASH,
                                           expected_counts, val_key)
from train_genfp_boundary_heads import SEEDS, STEPS, WaterCase, initial_reference, load_panels


def validate(root, panels):
    if sha256_file(panels) != PANEL_HASH:
        raise ValueError("Unexpected shared panel")
    recorded = {}
    for seed in SEEDS:
        records = {arm: read(root / f"{arm}{seed}" / "run.json") for arm in ARMS}
        for arm, r in records.items():
            for key in ("order", "initial_sha256", "params", "device", "impl_sha256", "panel_sha256"):
                if records["E"][key] != r[key]:
                    raise ValueError(f"Unmatched training input: {key}")
            history = r["history"]
            best = min(history[FIRST_SELECTION_EPOCH:], key=val_key)["epoch"]
            epochs = {"end": EPOCHS, "late_best": best}
            if arm == "D_match":
                epochs["update_matched"] = MATCHED_UPDATE_EPOCH
            if (r["seed"] != seed or r["arm"] != arm or r["panel_sha256"] != PANEL_HASH or r["views"] != epochs
                    or len(r["order"]) != EPOCHS or [e["epoch"] for e in history] != list(range(EPOCHS+1))
                    or set(r["checkpoints"]) != {str(e) for e in epochs.values()}):
                raise ValueError(f"Invalid run {arm}{seed}")
            eq, alt, pure, n = expected_counts(arm)
            for e in history[1:]:
                if e["exposure"] != [eq,alt] or e["updates"] != n or (arm != "D" and e["pure_eq_updates"] != pure):
                    raise ValueError("Exposure and update ledger differs from contract")
            for frozen in r["checkpoints"].values():
                if sha256_file(root / f"{arm}{seed}" / frozen["file"]) != frozen["sha256"]:
                    raise ValueError("Checkpoint SHA mismatch")
                for split in SPLITS:
                    rows = frozen["evals"][split]["rows"]
                    expected = records["E"]["checkpoints"][str(EPOCHS)]["evals"][split]["rows"]
                    if [x["witness"] for x in rows] != [x["witness"] for x in expected]:
                        raise ValueError("Mismatched directional witnesses and graph identities")
                    if any(len(path) != STEPS+1 for row in rows for path in row["paths"]):
                        raise ValueError("Incomplete fixed-step terminal trajectory")
        recorded[str(seed)] = records
    return recorded


def aligned_rows(data, split, arm, view):
    rows = {s: record[arm]["checkpoints"][str(record[arm]["views"][view])]["evals"][split]["rows"]
            for s, record in data.items()}
    return {**rows, "all": rows["0"]+rows["1"]}


def mechanism_set(data, split, arm, view):
    return {s: {"terminal": [terminal(rows, i) for i in (0,1)], "direction": directions(rows)}
            for s, rows in aligned_rows(data, split, arm, view).items()}


def pair_contrast(data, split, left, right):
    a, b = (aligned_rows(data, split, arm, view) for arm, view in (left, right))
    return {s: [compare(a[s], b[s], i) for i in (0,1)] for s in a}


def grad_vector(model, case):
    x = case.trace(model).shares
    scores = torch.stack([case.score(x[t])["total"] for t in ANCHORS])
    loss = anchor_loss(scores / scores[0].detach())
    params = tuple(model.parameters())
    grads = torch.autograd.grad(loss, params, allow_unused=True)
    return torch.cat([(g if g is not None else torch.zeros_like(p)).flatten() for g,p in zip(grads,params,strict=True)])


def alignment(a, b):
    dot = (a*b).sum().item()
    norm = [x.norm().item() for x in (a,b)]
    if not all(v > 0 for v in norm):
        raise ValueError("Undefined alignment with zero validation gradient")
    return {"dot": dot, "cosine": dot/(norm[0]*norm[1]), "norm_eq": norm[0], "norm_alt": norm[1],
            "eq_derivative_along_alt_unit_descent": -dot/norm[1],
            "alt_derivative_along_eq_unit_descent": -dot/norm[0]}


def validation_conflict(data, root, panels):
    enable_strict_determinism(0)
    graphs, _, _, _ = load_panels(panels, "cpu")
    val = [[WaterCase(g) for g in _chunks(head, BATCH_SIZE)] for head in graphs["validation"]]
    results = {}
    for seed, records in data.items():
        results[seed] = {}
        for arm in ARMS:
            model = BoundaryMean(metadata=False).double().eval()
            file = records[arm]["checkpoints"][str(EPOCHS)]["file"]
            model.load_state_dict(torch.load(root/f"{arm}{seed}"/file, weights_only=True, map_location="cpu"))
            g = [[grad_vector(model, c) for c in head] for head in val]
            totals = [sum(x*c.graph.batch_size for x,c in zip(grads,cases,strict=True))/20.
                      for grads,cases in zip(g,val,strict=True)]
            results[seed][arm] = {"per_batch": [alignment(a,b) for a,b in zip(*g,strict=True)],
                                  "pooled": alignment(*totals)}
    return results


def run(args):
    torch.set_num_threads(1)
    data = validate(args.root, args.panels)
    views = {v: {arm: {split: mechanism_set(data,split,arm,v) for split in SPLITS} for arm in ARMS}
             for v in ("end","late_best")}
    views["update_matched"] = {"D_match": {s: mechanism_set(data,s,"D_match","update_matched") for s in SPLITS}}
    effects = {v: {key: {s: pair_contrast(data,s,left,right) for s in SPLITS}
                   for key,left,right in (("D_vs_E",("E",v),("D",v)),
                                          ("match_vs_E",("E",v),("D_match",v)),
                                          ("match_vs_D",("D",v),("D_match",v)))}
               for v in ("end","late_best")}
    effects["update_matched"] = {
        f"match12_vs_{k}24": {s: pair_contrast(data,s,(k,"end"),("D_match","update_matched")) for s in SPLITS}
        for k in ("E","D")}
    residual = [effects["end"]["match_vs_E"][s]["all"][0]["geo_delta_pct"] for s in SPLITS]
    conflict = validation_conflict(data,args.root,args.panels) if any(x is not None and x > 2. for x in residual) else None
    _write_json(args.out, {"records": data, "views": views, "effects": effects, "conflict": conflict,
                          "panel_sha256": PANEL_HASH, "summary_sha256": sha256_file(Path(__file__))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--panels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
