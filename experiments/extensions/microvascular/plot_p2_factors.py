"""Reproduce the four X4 panels solely from released CSV files."""
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np


stem = Path(sys.argv[1])
def table(k):
    with stem.with_name(stem.name+"_"+k+".csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))


curves = table("CURVES")
matched = table("WITHIN")
batches = table("BATCH")
ink, muted = "#183743", "#6B8088"
green, purple, rust = "#007B6B", "#724491", "#B04F2E"
plt.rcParams.update({"font.family":"sans-serif", "font.sans-serif":["Arial", "DejaVu Sans"],
    "pdf.fonttype":42, "font.size":11., "axes.spines.top":False, "axes.spines.right":False,
    "axes.edgecolor":muted, "axes.linewidth":.9, "axes.labelcolor":ink,
    "xtick.color":ink, "ytick.color":ink, "text.color":ink, "axes.titlecolor":ink})
fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.5))
fig.subplots_adjust(left=.081, right=.982, top=.925, bottom=.086, wspace=.26, hspace=.42)
a, b, c, d = axes.flat
titles = ("A    Intact pairs: dual wins", "B    Occlusions: still safe since first recovery",
          "C    What the same-target trend contributes", "D    Batches dominated by one trajectory")
for ax, title in zip(axes.flat, titles, strict=True):
    ax.set_title(title, loc="left", fontsize=14., fontweight="bold", pad=15)
    ax.grid(axis="y", color="#DFE6E8", lw=.85)
    ax.set_axisbelow(True)
    ax.tick_params(length=3)
styles = (("sq0", "Soft-0.5", muted, "s", "--"), ("o_sq", "Soft / original", purple, "^", "-."),
          ("p_sq", "Soft / corrected", green, "o", "-"))
for ax, col, label, limit in ((a, "both", "D and N safe with lower power (of 80)", (15, 85)),
                              (b, "held", "Uninterrupted recoveries to date (of 158)", (0, 134))):
    for k, name, color, marker, ls in styles:
        sub = [v for v in curves if v["label"] == k]
        y = [int(v[col]) for v in sub]
        ax.plot(range(1, 16), y, color=color, label=name, lw=2.1, marker=marker, ms=5,
                ls=ls, mec="white", mew=.52)
        ax.text(15.36, y[-1], str(y[-1]), ha="left", va="center", color=color, fontweight="bold")
    ax.set(xlim=(.75, 16.25), ylim=limit, xticks=[1, 3, 5, 7, 9, 11, 13, 15],
           xlabel="Adaptation step", ylabel=label)
a.legend(loc="lower right", frameon=False, fontsize=10., handlelength=2.8)
b.set_yticks(range(0, 131, 20))
c.axhline(0, lw=1., color=muted)
pos = np.arange(3)
for code, shift, name, color, marker in (("o", -.09, "Original", purple, "^"),
                                         ("p", .09, "Corrected", green, "o")):
    key = {r["seed"]:r for r in matched if r["arm"] == "sq" and r["statistic"] == code+"_trend"}
    vec = np.array([[float(key[q][s]) for q in ("0", "1", "all")] for s in ("mean", "lo", "hi")])
    center, lo, hi = vec*100.
    c.errorbar(pos+shift, center, yerr=[center-lo, hi-center], fmt=marker, ms=7,
               color=color, capsize=4., elinewidth=1.65, lw=0, label=name)
c.set(xticks=pos, xlim=(-.48, 2.47), ylim=(-6.65, 3.15),
      ylabel="Effect on safe vs. risky acceptance gap (pp)",
      xlabel="Within-event comparison, SoftQ-Learn")
c.set_xticklabels(["Seed 0  (54)", "Seed 1  (43)", "Pooled  (97)"])
c.legend(frameon=False, fontsize=10., loc="lower left", handletextpad=.25)
xx = np.arange(4)
for rule, title, color, shift in (("old", "Original loss", muted, -.184),
                                   ("time", "Onset loss", rust, .184)):
    idx = {v["label"]:int(v["batch90"]) for v in batches if v["loss"] == rule}
    counts = [idx[k] for k in ("p_h0", "p_h1", "p_sq0", "p_sq1")]
    bars = d.bar(xx+shift, counts, width=.32, color=color, label=title)
    d.bar_label(bars, padding=3, fontsize=10.5, color=color, fontweight="bold")
d.set(xticks=xx, ylim=(0, 119), yticks=range(0, 101, 20),
      xlabel="Corrected preview at initialization",
      ylabel="Batches with a share above 90% (of 192)")
d.set_xticklabels(["H / 0", "H / 1", "Soft / 0", "Soft / 1"])
d.legend(loc="upper right", ncol=2, frameon=False, fontsize=10.)
for ext in ("png", "pdf"):
    fig.savefig(stem.with_name(stem.name+"_FIG."+ext), bbox_inches="tight", pad_inches=.14, dpi=310)
fig.savefig(stem.parent/"preview.png", dpi=106, bbox_inches="tight", pad_inches=.14)
plt.close(fig)
