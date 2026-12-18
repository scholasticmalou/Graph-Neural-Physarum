"""Verify C4-H against raw powers and append three rows without changing C4-G."""
import csv
import json
from pathlib import Path

import numpy as np

from experiments.coordination.cdu_final_score import OUT, ROOT, measure, ready
from experiments.coordination.cdu_speed_report import audit, read
from experiments.coordination.wireless_external import PINS, sha

OLD = ROOT / "archive/genfp_external_release_20261217"


def main():
    assert __debug__
    state = read(OUT / "status.json")
    assert ready(state) and audit()["complete"] == 2000
    assert read(OUT / "scoring_status.json")["state"] == "complete"
    result = read(OUT / "final_scores.json")
    assert result["stamp"] == read(OUT / "gate.json")["stamp"]
    assert result["script"] == sha(ROOT / "experiments/coordination/cdu_final_score.py")
    assert result["adapter"] == sha(ROOT / "experiments/coordination/wireless_cdu_replay.py")
    assert set(result["weight"]) == {"args.json", "primal_model.pt", "dual_model.pt"}
    for name, digest in result["weight"].items():
        assert sha(OUT / state["result"] / name) == digest
    assert sha(OUT / "final_arrays.npz") == result["arrays"]
    source = ROOT / "archive/genfp_c3_dist_20261217/held/draws.npz"
    assert sha(source) == result["project_input"] == PINS["fresh"]
    with np.load(source) as batch, np.load(OUT / "final_arrays.npz") as saved:
        h = batch["h"].astype(float)
        ok = batch["feasible"].astype(bool)
        np.testing.assert_array_equal(saved["feasible"], ok)
        assert ok.sum() == 231
        p = saved["project_power"]
        assert p.shape == (512, 7, 100) and p.min() >= 0 and p.max() <= 1
        signal = p * h.diagonal(axis1=1, axis2=2)[:, None, :]
        h[:, np.arange(100), np.arange(100)] = 0
        noise = 1 + np.einsum("bij,btj->bti", h, p)
        rates = np.log1p(signal / noise) / np.log(2.)
        gaps = np.maximum(1.5 - rates[:, :, :50], 0.)
        scores = np.stack([rates.mean(2), gaps.mean(2), gaps.max(2)], axis=2)
        np.testing.assert_allclose(scores, saved["project_scores"], atol=1e-12, rtol=0)
        test = saved["script_test_scores"]
        assert test.shape == (128, 7, 3)
        np.testing.assert_allclose(test[:, -1, :2].mean(0),
            [result["script_test"][key] for key in ("rate", "deficit")], atol=1e-12, rtol=0)
    stats = measure(scores, ok)
    for a, b in zip(stats, result["project"], strict=True):
        for key in a:
            np.testing.assert_allclose(a[key], b[key], atol=1e-12, rtol=0)
    files = read(OLD / "release.json")["files"]
    for name, digest in files.items():
        assert sha(OLD / name) == digest
    with (OLD / "project_panels.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 74
    for s in stats:
        rows.append(dict(category="author_training", domain="wireless", task="rate-QoS",
            panel="feasible-231-of-512", method="CDU", role="learned", seed=result["seed"],
            evidence="published_script", budget=f"{s['paid']} rate points", postprocess="none",
            instances=231, readings=231, feasible=s["best"], criterion="delivered rate >= 3",
            achieved=s["at_300"], source="archive/genfp_cdu_full_20261217/final_scores.json",
            train_run="C4-H", last_feasible=s["last"], all_512_last_rate=s["all_rate"],
            all_512_last_deficit=s["all_mean_deficit"], primary_updates=state["primal_updates"],
            dual_updates=state["dual_updates"], notes="2000 cycles; last pair; not paper Table III"))
    target = OUT / "project_panels.csv"
    with target.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(dict(project=stats, rows=len(rows), sha=sha(target),
        worst_median=float(np.median(scores[ok,-1,2])),
        within_001=int((scores[ok,-1,2] <= .01).sum())), indent=2))


if __name__ == "__main__":
    main()
