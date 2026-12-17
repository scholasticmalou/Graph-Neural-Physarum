"""Paired rank and joint gain are different outcomes. Plot separate denominators."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[3]/"results"
SPEC = "GENFP_MICRO_REBALANCE_2026-12-16"
ink, mid, muted, teal, gold = "#182F3A", "#3F535D", "#70828C", "#007C70", "#BD591E"
plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","DejaVu Sans"],"font.size":10,
                     "axes.unicode_minus":False,"pdf.fonttype":42,"text.color":ink})


def data(name):
    with (OUT/f"{SPEC}_{name}.csv").open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


rank = {(r["cohort"],r["side"],r["method"]):r for r in data("RANK")}
choice = {(r["rule"],r["side"],r["method"]):r for r in data("CHOICE")}
support = data("SUPPORT")
fig, axes = plt.subplots(1,2,figsize=(12.8,5.0))
fig.subplots_adjust(left=.133,right=.959,bottom=.225,top=.684,wspace=.62)
fig.text(.036,.895,"X23    全网响应纠正了动作反序，但余量最大不等于分配最好",fontsize=17,weight="bold")
fig.text(.037,.817,"冻结同一起点和材料提议。左图只比较原步失守、半步安全的动作对；右图回到全部首次失守切点。",color=mid)
for ax in axes:
    ax.set_xlim(0,112)
    ax.set_ylim(3.5,-.5)
    ax.set_xticks([0,25,50,75,100],["0","25","50","75","100%"])
    ax.tick_params(axis="both",length=0,pad=8,colors=mid)
    ax.grid(axis="x",color="#DFE6E8",linewidth=.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)

a,b = axes
a.set_title("A    判对半步更安全",loc="left",color=ink,pad=15,weight="bold",fontsize=12)
a.set_yticks(range(4),["Direct  闭塞","Direct  定流","Joint  闭塞","Joint  定流"])
for j,(cohort,side) in enumerate([("direct","event"),("direct","N"),("joint","event"),("joint","N")]):
    for k,color,dy in [("S",gold,-.17),("H",teal,.17)]:
        row = rank[cohort,side,k]
        x,n = int(row["correct"]),int(row["eligible"])
        a.barh(j+dy,100*x/n,height=.225,color=color)
        a.text(100*x/n+1.6,j+dy,f"{x}/{n}",va="center",fontsize=9,color=ink)
b.set_title("B    灌注达标且至少保留一半降耗",loc="left",color=ink,pad=15,weight="bold",fontsize=12)
b.set_yticks(range(4),["取真实最大余量","全局一阶后缩步","原方向存在好动作","全部候选存在好动作"])
for side,dy,color in [("event",-.17,teal),("N",.17,"#4764A7")]:
    part = [r for r in support if r["side"]==side]
    n = len(part)
    counts = [sum(int(r["perfect_max"]) for r in part),int(choice["R",side,"T"]["wins"]),
              sum(int(r["ray"]) for r in part),sum(1-int(r["none"]) for r in part)]
    for j,x in enumerate(counts):
        b.barh(j+dy,100*x/n,height=.225,color=color,alpha=1 if j==1 else .63)
        b.text(100*x/n+1.6,j+dy,f"{x}/{n}",va="center",fontsize=9)
for x,color,text in [(.133,gold,"两跳 S"),(.239,teal,"全局 H"),(.644,teal,"Direct 闭塞"),(.787,"#4764A7","Direct 定流")]:
    fig.text(x,.092,text,color=color,weight="bold")
fig.text(.037,.019,"定流为 N300 完整图。右图第一、三、四行用真实求解结果事后归因，只有第二行在选择时看不到真值。两图均非 15 步闭环交付率。",fontsize=9,color=mid)
for ext in ["png","pdf"]:
    fig.savefig(OUT/f"{SPEC}_FIG.{ext}",dpi=145)
