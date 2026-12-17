"""Plot sealed one-step contrasts only, without inference or candidate selection."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HOME = Path(__file__).resolve().parents[3]
STEM = "GENFP_MICRO_ACTION_WITNESS_2026-12-15_"
out = HOME / "results"
ink, muted, blue, green, red = "#142E40", "#496476", "#2667A0", "#007669", "#B44724"
plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "DejaVu Sans"], "font.size": 11,
                     "axes.unicode_minus": False, "pdf.fonttype": 42, "text.color": ink,
                     "axes.labelcolor": muted, "xtick.color": muted, "ytick.color": muted})


def read(key):
    with (out / (STEM + key + ".csv")).open(encoding="utf8", newline="") as fp:
        return list(csv.DictReader(fp))


def title(ax, label):
    ax.set_title(label, loc="left", pad=13, color=ink, fontsize=13.5, weight="bold")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DFE7EB", linewidth=.7)


fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.3))
fig.subplots_adjust(left=.088, right=.955, top=.815, bottom=.148, hspace=.56, wspace=.27)
fig.text(.041, .93, "同一个失守动作，换个走法能否保住灌注？", fontsize=19, weight="bold")
fig.text(.042, .878, "X21    合成微血管网    /    两种子首次失守切点    /    冻结材料、前史与路径提议，只比较当步结果", color=muted)
steps, states = read("ACTIONS"), read("STATES")
for col, (side, label, color) in enumerate([("event", "闭塞", green), ("N", "N300 完整定流", blue)]):
    line, scatter = axes[:, col]
    selected = [r for r in states if r["side"] == side and r["group"] == "first"]
    n = len(selected)
    rows = [r for r in steps if r["side"] == side and r["arm"] == "R"]
    x = [100*float(r["param"]) for r in rows] + [100]
    title(line, f"{'AB'[col]}    {label}：仅缩步，原失守 {n} 次")
    for k, name, c in [("safe", "全图达标", green), ("half", "达标且保留至少一半降耗", red)]:
        y = [100*int(r[k])/n for r in rows] + [0]
        line.plot(x, y, marker="o", color=c, lw=2, label=name, ms=5)
    line.set(xlim=(0, 103), ylim=(-3, 106), xticks=[12.5,25,37.5,50,62.5,75,87.5,100],
             ylabel="占首次失守切点的比例 (%)", xlabel="实际搬量占原步的比例 (%)")
    if col == 0:
        fig.legend(*line.get_legend_handles_labels(), loc="center right", bbox_to_anchor=(.956, .885),
                   ncol=2, fontsize=10, frameon=False)
    pairs = [r for r in selected if float(r["half_margin"]) >= 0]
    dx = np.array([float(r["half_margin"])-float(r["margin"]) for r in pairs])
    dy = np.array([float(r["half_estimated"])-float(r["estimated"]) for r in pairs])
    assert np.all(dx > 0)
    wrong = dy < -1e-12
    title(scatter, f"{'CD'[col]}    半步实际达标，预演却更看好原步：{sum(wrong)}/{len(dx)}")
    scatter.axhline(0, color=muted, lw=1)
    scatter.scatter(dx, dy, c=np.where(wrong, red, color), alpha=.76, s=28, linewidths=0)
    scatter.set(xlabel="真实最差余量变化（半步减原步）", ylabel="预演最差余量变化")
    scatter.set_xlim(left=0)
fig.text(.04, .039, "每个点对应一个半步达标的切点。零线下方表示原步实际失守，但两跳预演给它更高余量。上图的降耗门槛相对于原动作的当步收益。", color=muted, fontsize=10)
for ext, dpi in (("pdf", 160), ("png", 160)):
    fig.savefig(out / (STEM + "FIG." + ext), dpi=dpi)
fig.savefig(HOME / "archive/micro_action_witness_20261215/preview.png", dpi=90)
