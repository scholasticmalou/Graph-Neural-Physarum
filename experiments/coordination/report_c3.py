"""Graph-paired C3 analysis. Average seeds within a base graph, never pool graph-steps."""
import csv
import json
from pathlib import Path
import sys

import numpy as np


def save(file, rows):
    with file.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def panels(scores):
    for stage in "ABC":
        base = scores[scores["stage"] == stage]
        yield stage, base[base["possible"] == 1]
        if stage == "A":
            yield "full", base


def load(path):
    return np.genfromtxt(path, names=True, delimiter=",", dtype=None, encoding="utf8").view(np.recarray)


def selected(panel, name, seed, variant="orig"):
    pick = panel[(panel.arm == name) & (panel.seed == seed) & (panel.variant == variant)]
    return pick[np.argsort(pick.draw)]


def summarize(records):
    out = []
    for stage, panel in panels(records):
        for arm, seed, variant in sorted(set(zip(panel.arm, panel.seed, panel.variant))):
            rows = selected(panel, arm, seed, variant)
            line = dict(stage=stage, arm=arm, seed=seed, variant=variant, n=len(rows))
            for key in ("reached1", "reached7", "last", "ever", "kept"):
                line[key] = int(rows[key].sum())
            for key in ("rate", "gain", "loss1", "loss", "worst", "bad", "area",
                        "move", "missed1", "missed", "feasible_steps"):
                line[key] = rows[key].mean()
            line["first_if_hit"] = (rows.first[rows.ever==1].mean() if line["ever"] else np.nan)
            line["best_if_hit"] = (np.nanmean(rows.best) if line["ever"] else np.nan)
            line["gain_kept"] = (rows.gain[rows.kept==1].mean() if line["kept"] else np.nan)
            out.append(line)
    return out


def pairs(records):
    comparisons = [("now_scale","post_scale"), ("now_write","post_write"),
                   ("now_scale","now_write"), ("post_scale","post_write"),
                   ("now_rule","now_write"), ("post_rule","post_write")]
    out = []
    for stage, panel in panels(records):
        if stage == "full":
            continue
        for a, b in comparisons:
            left, right = [], []
            for sd in (0,1):
                l = selected(panel, a, -1 if a.endswith("rule") else sd)
                r = selected(panel, b, sd)
                assert len(r) and np.array_equal(l.draw,r.draw)
                left.append(l)
                right.append(r)
            for field in ("last", "kept", "area", "loss", "gain", "gain_kept"):
                name = "gain" if field == "gain_kept" else field
                diff = np.stack([r[name]-l[name] for l,r in zip(left,right)])
                common = np.stack([(r.kept > 0) & (l.kept > 0) for l,r in zip(left,right)])
                valid = common if field == "gain_kept" else np.ones_like(common)
                n = valid.sum(0)
                use = n > 0
                vals = ((diff*valid).sum(0)[use]/n[use])
                if len(vals):
                    rng = np.random.default_rng(1731010)
                    low, high = np.quantile(rng.choice(vals, size=(10000, len(vals))).mean(1),
                                            [.025, .975])
                else:
                    low, high = np.nan, np.nan
                out.append(dict(stage=stage, base=a, compare=b, metric=field,
                                graphs=len(vals), common_pairs=common.sum(),
                                both_seeds=common.all(0).sum(), common0=common[0].sum(),
                                common1=common[1].sum(), mean=vals.mean() if len(vals) else np.nan,
                                low=low, high=high,
                                seed0=diff[0][valid[0]].mean() if valid[0].any() else np.nan,
                                seed1=diff[1][valid[1]].mean() if valid[1].any() else np.nan))
    return out


def held_state(records):
    out = []
    for stage, panel in panels(records):
        if stage == "full":
            continue
        for arm in sorted(set(records.arm)):
            for seed in (0, 1):
                rows = panel[(panel.arm==arm) & (panel.seed==seed)]
                before = rows.ok > 0
                block = rows.blocked > 0
                out.append(dict(stage=stage, arm=arm, seed=seed, steps=len(rows),
                    price_change=np.mean(rows.price_move), med_change=np.median(rows.price_move),
                    moved=np.mean(rows.move), before=before.sum(), blocked=block.sum(),
                    actual_saved=((rows.actual_ok>0)&block&(rows.actual_rate>rows.start_rate+1e-8)).sum(),
                    swap_saved=((rows.swap_ok>0)&block&(rows.swap_rate>rows.start_rate+1e-8)).sum(),
                    actual_lost=(before&(rows.actual_ok==0)).sum(),
                    swap_lost=(before&(rows.swap_ok==0)).sum(),
                    delta_deficit=(rows.swap_loss-rows.actual_loss).mean()))
    return out


def gradients(root):
    out = []
    for history in sorted((root/"runs").glob("*/history.json")):
        info = json.loads(history.read_text())
        first, last = info["rows"][0], info["rows"][-1]
        out.append(dict(arm=info["config"]["arm"], seed=info["config"]["seed"],
                        clipped=sum(r["clipped"] for r in info["rows"]),
                        steps=sum(r["updates"] for r in info["rows"]),
                        first=first["grad_first"], final=last["grad_median"],
                        max=max(r["grad_max"] for r in info["rows"]),
                        seconds=sum(r["seconds"] for r in info["rows"])))
    return out


def main(root):
    folder = root/"evaluation"
    scores = load(folder/"scores.csv")
    save(folder/"summary.csv", summarize(scores))
    save(folder/"paired.csv", pairs(scores))
    save(folder/"held.csv", held_state(load(folder/"replay.csv")))
    save(folder/"gradients.csv", gradients(root))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
