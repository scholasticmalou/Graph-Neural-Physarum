"""X19: matched panels and frozen-head reach. Uses archived CSVs only."""
from pathlib import Path
import csv
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

base=Path(sys.argv[1])
stem="GENFP_MICRO_DIRECT_ADOPTION_2026-12-15"
ink,grey,jade,navy,rust="#122F44","#4B6478","#00796F","#295B88","#AF4820"
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Microsoft YaHei","DejaVu Sans"],
                     "font.size":10.7,"text.color":ink,"axes.labelcolor":ink,"xtick.color":grey,
                     "ytick.color":grey,"axes.unicode_minus":False,"pdf.fonttype":42})


def rows(name):
    with (base/"report"/(stem+"_"+name+".csv")).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def style(ax,title):
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title,loc="left",fontsize=12.7,weight="bold",pad=13,color=ink)
    ax.tick_params(length=0,pad=6)
    ax.set_axisbelow(True)


v={(r["arm"],r["panel"]):r for r in rows("VERDICT") if r["seed"]=="all"}
arms=["ratio10","price","bare","anchor","direct"]
labels=["Ratio-10","X17 单价格","X19 去 E","X19 保留 E","X20 Direct"]
panels=["legacy","42","150","300"]


def heat(ax,k,den,title,col):
    style(ax,title)
    z=np.array([[int(v[a,s][k]) for s in panels] for a in arms])
    n=np.array([[int(v[a,s][den]) for s in panels] for a in arms])
    cmap=LinearSegmentedColormap.from_list("rate",["#F3F7F7",col])
    ax.imshow(z/n,vmin=.3,vmax=1.,cmap=cmap,aspect="auto")
    ax.set(yticks=range(len(labels)),yticklabels=labels,xticks=range(4),
           xticklabels=["原面板","新 N42","N150","N300"])
    for j,i in np.ndindex(z.shape):
        ax.text(i,j,f"{z[j,i]}/{n[j,i]}",ha="center",va="center",weight="bold" if j==4 else "normal",
                color="white" if z[j,i]/n[j,i]>.71 else ink)
    ax.axhline(3.5,color="white",lw=3)


fig,((a,b),(c,d))=plt.subplots(2,2,figsize=(14.,8.7))
fig.subplots_adjust(left=.118,right=.96,top=.84,bottom=.156,wspace=.35,hspace=.56)
fig.text(.036,.942,"GenFP   /   直接输出采纳比例，能同时保住效率和灌注吗？",fontsize=18,weight="bold")
fig.text(.036,.894,"四批合成底图、两种子，完整双赢要求定压和定流都达标且降耗。保持要求闭塞后曾恢复，且恢复后从未再失守。",color=grey)
heat(a,"T1","n","A    完整图：首步双赢",navy)
heat(b,"T15","n","B    完整图：末态双赢",navy)
heat(c,"held","events","C    闭塞：持续保持",jade)
style(d,"D    N300 完整定流：每步全图达标数 / 48")
d.set_axisbelow(True)
d.grid(axis="y",lw=.7,color="#DFE7EB")
trace=rows("CURVE")
with (base.parent/"micro_shift_20261215/report/GENFP_MICRO_SHARED_SHIFT_2026-12-15_CURVE.csv").open(encoding="utf8") as f:
    trace.extend(csv.DictReader(f))
with (base.parent/"micro_price_20261215/report/GENFP_MICRO_ONE_PRICE_2026-12-15_CURVE.csv").open(encoding="utf8") as f:
    trace.extend(csv.DictReader(f))
for arm,label,col,ls in zip(arms,labels,[grey,"#87652B",navy,rust,jade],["--",":","--","-.","-"]):
    subset=[v for v in trace if v["arm"]==arm and v["panel"]=="300" and v["side"]=="N"]
    assert len(subset)==30
    counts=[sum(int(v["ok"]) for v in subset if int(v["t"])==t) for t in range(1,16)]
    assert counts[-1]==int(v[arm,"300"]["N"])
    d.plot(range(1,16),counts,ls,color=col,linewidth=2.6 if arm=="direct" else 1.55,
           marker="o" if arm=="direct" else None,label=label,ms=3.7)
d.set(xticks=np.arange(1,16,2),yticks=[0,12,24,36,48],ylim=(0,51),xlim=(.7,15.3),xlabel="材料更新步")
d.legend(loc="upper center",bbox_to_anchor=(.5,-.22),ncol=3,frameon=False,fontsize=9.2)
fig.text(.036,.05,"X19 去 E 与 Direct 的输入和可训练参数相同。\n前者输出分数偏移，后者直接给出两侧采纳比例。",fontsize=10,color=grey)
for suffix,dpi in [("_FIG.pdf",140),("_FIG.png",180),("_preview.png",95)]:
    fig.savefig(base/(stem+suffix),dpi=dpi)
