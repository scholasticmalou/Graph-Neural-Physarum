"""Verify paired E/D/H provenance and separate directional from T15 comparisons."""

import argparse
import math
from pathlib import Path
from statistics import fmean, median

import torch

from run_neural_physarum_v2 import _write_json
from src.determinism import sha256_file
from summarize_np_water_causal import read
from train_genfp_boundary_heads import ARMS, EPOCHS, SEEDS, STEPS, qualifies


SPLITS = ("id", "ood")
CONTRASTS = {"distribution": ("E", "D"), "metadata": ("D", "H")}


def validate(root, panel):
    digest = sha256_file(panel)
    results = {}
    for seed in SEEDS:
        r = {arm: read(root / f"{arm}{seed}" / "run.json") for arm in ARMS}
        for arm, record in r.items():
            best = min(record["history"], key=lambda e: (-sum(e["service"]), fmean(e["log_ratio"])))
            if (record["arm"] != arm or record["seed"] != seed or record["panel_sha256"] != digest
                    or record["checkpoint_sha256"] != sha256_file(root / f"{arm}{seed}" / "best.pt")
                    or record["best_epoch"] != best["epoch"]
                    or [e["epoch"] for e in record["history"]] != list(range(EPOCHS + 1))
                    or len(record["order"]) != EPOCHS or record["history"][0]["hetero"] != 0
                    or any(e["hetero"] != (0 if arm == "E" else 32) for e in record["history"][1:])
                    or (arm != "H" and record["projection_norm"] != 0.)):
                raise ValueError(f"Invalid training provenance for {arm}{seed}")
            for field in ("initial_sha256", "order", "params", "device", "impl_sha256"):
                if record[field] != r["E"][field]:
                    raise ValueError(f"Another factor changed: {field}")
            for split in SPLITS:
                rows = record["results"][split]["rows"]
                if [x["witness"] for x in rows] != [x["witness"] for x in r["E"]["results"][split]["rows"]]:
                    raise ValueError("Unpaired directional and terminal outputs")
                if any(len(path) != STEPS+1 for x in rows for path in x["paths"]):
                    raise ValueError("Incomplete terminal trajectory")
        results[str(seed)] = r
    return results


def directions(rows):
    flips = [r for r in rows if r["witness"]["valid"]]
    by_head = []
    for i in range(2):
        joint = [r for r in rows if r["common_move"] > 1e-12 and qualifies(r["own_small"][i])
                 and qualifies(r["swapped_small"][i])]
        advantage = [(r["own_small"][i]["total"] - r["swapped_small"][i]["total"])/r["paths"][i][0]["total"]
                     for r in joint]
        by_head.append({"common": len(joint), "own_wins": sum(x < -1e-6 for x in advantage),
                        "swapped_wins": sum(x > 1e-6 for x in advantage),
                        "own_mean_advantage_pct": 100*fmean(advantage) if joint else None,
                        "own_downhill": sum(r["own_small"][i]["total"] < r["paths"][i][0]["total"]*(1.-1e-6)
                                            for r in joint)})
    return {"n": len(rows), "verified_flips": len(flips),
            "both_signs_correct": sum(all(r["correct_sign"]) for r in flips),
            "equal_sign_correct": sum(r["correct_sign"][0] for r in flips),
            "unequal_sign_correct": sum(r["correct_sign"][1] for r in flips),
            "any_model_flip": sum(r["policy_relative_logits"][0]*r["policy_relative_logits"][1] < 0. for r in flips),
            "actual_small": by_head}


def terminal(rows, head):
    end = [r["paths"][head][-1] for r in rows]
    costs = [r["total"] for r in end if qualifies(r)]
    rebounds = [r["paths"][head][-1]["total"] / min(x["total"] for x in r["paths"][head] if qualifies(x))-1.
                for r in rows if qualifies(r["paths"][head][-1])]
    return {"n": len(rows), "service": len(costs), "mean_delivered_cost": fmean(costs) if costs else None,
            "rebound_above_2pct": sum(w > .02 for w in rebounds),
            "median_rebound_pct": 100*median(rebounds) if rebounds else None}


def compare(a, b, head):
    if [x["witness"] for x in a] != [x["witness"] for x in b]:
        raise ValueError("Unmatched terminal comparison")
    common = [(p["paths"][head][-1],q["paths"][head][-1]) for p,q in zip(a,b,strict=True)
              if qualifies(p["paths"][head][-1]) and qualifies(q["paths"][head][-1])]
    return {"control": terminal(a,head), "treatment": terminal(b,head), "common": len(common),
            "wins": sum(y["total"] < x["total"] for x,y in common),
            "geo_delta_pct": 100*math.expm1(fmean(math.log(y["total"]/x["total"]) for x,y in common)) if common else None}


def run(args):
    data = validate(args.root, args.panels)
    raw = {arm: {split: {s: data[s][arm]["results"][split]["rows"] for s in ("0","1")}
                 for split in SPLITS} for arm in ARMS}
    grouped = {arm: {split: {**raw[arm][split], "all": raw[arm][split]["0"] + raw[arm][split]["1"]}
                     for split in SPLITS} for arm in ARMS}
    summary = {arm: {split: {s: {"direction": directions(rows), "terminal": [terminal(rows, h) for h in (0,1)]}
                               for s,rows in grouped[arm][split].items()} for split in SPLITS} for arm in ARMS}
    effects = {name: {split: {s: [compare(grouped[a][split][s], grouped[b][split][s], h) for h in (0,1)]
                              for s in ("0","1","all")} for split in SPLITS} for name,(a,b) in CONTRASTS.items()}
    panels = torch.load(args.panels, map_location="cpu", weights_only=True)
    _write_json(args.out, {"summary": summary, "effects": effects, "records": data, "toy": panels["toy"],
                          "candidate_counts": panels["candidate_counts"], "panel_sha256": sha256_file(args.panels),
                          "source_sha256": sha256_file(Path(__file__))})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--panels", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())
