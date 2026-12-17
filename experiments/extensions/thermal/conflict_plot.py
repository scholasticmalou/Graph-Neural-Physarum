"""Plot a thermal witness and the full collection, from the archived T1-C arrays."""
import gzip
import json
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
import pandas as pd

from conflict_review import RUN, PARENT, STEM, ROOT, table

ink, mid, cool, hot = "#143140", "#516374", "#007761", "#B24D22"


def main():
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","DejaVu Sans"],"font.size":10.5,
                         "axes.unicode_minus":False,"pdf.fonttype":42,"text.color":ink,
                         "xtick.color":mid,"ytick.color":ink})
    sample = "S161020_R295_swap1_72"
    row = pd.read_csv(table("CASES")).set_index("name").loc[sample]
    with gzip.open(PARENT/"inputs.jsonl.gz", "rt") as f:
        record = next(r for r in map(json.loads, f) if r["meta"]["sha256"] == row.original)
    assert record["meta"]["split"] == "dev"
    xy = np.array(record["inputs"]["xy"])
    with np.load(RUN/f"fields/{sample}.npz") as z:
        edges = z["edges"]
        def allocation(key):
            where = np.flatnonzero(z["direction"] == key).item()
            return z["share"][where]
        shift = allocation(row.safe_k)-allocation(row.harm_k)
    fig = plt.figure(figsize=(13.4, 6.65))
    fig.text(.037,.925,"T1-C    同样搬动 5% 材料，弱热源旁的保护点可以有两种结局", weight="bold", fontsize=16)
    fig.text(.038,.863,
             f"开发图 {row.graph}，96 节点，72 W。比较避险方案相对越限方案的材料变化；线宽表示材料份额差的绝对值。",
             fontsize=10.4, color=mid)
    g = fig.add_axes([.036,.154,.377,.601])
    g.set_title("A    材料重新分配的位置", loc="left", fontsize=12, color=ink, weight="bold", pad=9)
    g.add_collection(LineCollection(xy[edges], colors="#D1DCDF", linewidths=.75))
    for sign, color in [(1,cool),(-1,hot)]:
        pick = shift*sign>1e-10
        g.add_collection(LineCollection(xy[edges[pick]], colors=color,
                                         linewidths=1.15+4.4*abs(shift[pick])/abs(shift).max(), capstyle="round"))
    g.scatter(*xy.T, s=10, color="#89A1AC", zorder=3)
    for mask, color, mark, size in ((np.array(record["inputs"]["fixed"])>0, "#365C97","s",60),
                                    (np.array(record["inputs"]["heat"])>0, "#DF871F","o",83),
                                    (np.arange(len(xy))==row.node, ink,"D",68)):
        g.scatter(*xy[mask].T, color=color, marker=mark, s=size, zorder=5, linewidth=.9, edgecolor="white")
    for node, text, offset in [(row.node, f"保护点 {row.node}",(-57,13)),
                               (row.weak, f"弱热源 {row.weak}",(12,12))]:
        g.annotate(text, xy[node], xytext=offset, textcoords="offset points", fontsize=9.3,
                   arrowprops=dict(arrowstyle="-",color=mid), bbox=dict(fc="white",ec="none",alpha=.86,pad=.8))
    g.set_xlim(-1.,8.55)
    g.set_ylim(-.25,8.99)
    g.set_aspect("equal")
    g.axis("off")
    fig.text(.087,.111,"绿色加料",color=cool,weight="bold")
    fig.text(.156,.111,"橙红撤料",color=hot,weight="bold")
    fig.text(.225,.111,"方形定温端 · 圆形热源",color=mid)
    b = fig.add_axes([.475,.312,.47,.435])
    b.set_title("B    全部 33 对等搬量见证的保护点温度", loc="left", fontsize=12, weight="bold", pad=11,color=ink)
    items = pd.read_csv(table("ATTRIBUTION")).query("paired==1").sort_values("harmed").reset_index()
    xs = np.arange(1, len(items)+1)
    i = xs[items.name==sample].item()
    b.axvspan(i-.48, i+.48, color="#EBF1F7", zorder=-2)
    b.grid(axis="y", color="#E0E6E9")
    b.set_axisbelow(True)
    b.vlines(xs, items.avoided, items.harmed, linewidth=1.55, color="#9FB1BC")
    b.axhline(row.limit, color=ink, ls="--", lw=1.)
    for k,label,color in (("harmed","越限方案",hot), ("avoided","避险方案",cool)):
        b.scatter(xs, items[k], color=color, label=label, s=29, edgecolor="white", lw=.6, zorder=3)
    b.set_xlim(0,34)
    b.set_ylim(297.7,308.35)
    b.set_ylabel("保护点温度 / K")
    b.set_xticks([1,8,16,24,33])
    b.set_yticks([298,300,302,304,305,306,308])
    b.set_xlabel("按越限温度从低到高排列，同一竖线为同一工况")
    b.legend(frameon=False,loc="upper left",ncol=2,fontsize=9.7)
    b.annotate("图 A", (i,row.harm_temp), xytext=(i-3,307.17), textcoords="data",
               arrowprops=dict(arrowstyle="-",color=mid),fontsize=9.6)
    for s in b.spines.values():
        s.set_visible(False)
    b.tick_params(length=0, pad=5)
    for n,(k,tone,lab) in enumerate((("harm",hot,"越限"), ("safe",cool,"避险"))):
        fig.text(.466,.139-.06*n,f"图 A  {lab}     整体温升降低 {row[k+'_gain']:.3f} K      保护点 {row.initial_temp:.3f} → {row[k+'_temp']:.3f} K",
                 color=tone,fontsize=10.5,weight="bold")
    for ext in ("pdf","png"):
        fig.savefig(ROOT/f"results/{STEM}_FIG.{ext}",dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    main()
