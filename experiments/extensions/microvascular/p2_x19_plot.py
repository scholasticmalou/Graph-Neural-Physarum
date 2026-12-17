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
stem="GENFP_MICRO_SHARED_SHIFT_2026-12-15"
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
arms=["ratio10","price","bare","anchor"]
labels=["Ratio-10","X17 单价格","去 E 头","保留 E 头"]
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
        ax.text(i,j,f"{z[j,i]}/{n[j,i]}",ha="center",va="center",weight="bold" if j>=2 else "normal",
                color="white" if z[j,i]/n[j,i]>.71 else ink)
    ax.axhline(1.5,color="white",lw=3)


fig,((a,b),(c,d))=plt.subplots(2,2,figsize=(14.,8.7))
fig.subplots_adjust(left=.118,right=.96,top=.84,bottom=.156,wspace=.35,hspace=.56)
fig.text(.036,.942,"GenFP   /   固定逐管分配规则，只学共同偏好",fontsize=18,weight="bold")
fig.text(.036,.894,"四批合成底图、两种子，完整双赢要求定压和定流都达标且降耗。保持要求闭塞后曾恢复，且恢复后从未再失守。",color=grey)
heat(a,"T1","n","A    完整图：首步双赢",navy)
heat(b,"T15","n","B    完整图：末态双赢",navy)
heat(c,"held","events","C    闭塞：持续保持",jade)
style(d,"D    定压初态：到 90% 采纳还差多远？")
d.grid(axis="x",linewidth=.6,color="#DFE7EB")
ys=[]
for j,z in enumerate(rows("BOUNDS")):
    arm,seed=z["arm"],z["seed"]
    name="去 E" if arm=="bare" else "保留 E"
    ys.append(name+"    "+seed)
    sample=[r for r in rows("INITIAL") if r["arm"]==arm and r["seed"]==seed]
    actual=np.median([float(r["shift"]) for r in sample])
    target=np.quantile([float(r["need90"]) for r in sample],[.25,.5,.75])
    d.hlines(j,target[0],target[2],color=navy,lw=5,alpha=.38)
    for val,marker,col in [(target[1],"D",navy),(actual,"o",jade),(float(z["upper"]),"|",rust)]:
        d.plot(val,j,marker,color=col,ms=15 if marker=="|" else 7,mew=2 if marker=="|" else 1)
d.set(yticks=range(4),yticklabels=ys,ylim=(3.5,-.5),xlim=(0,20),xlabel="共同偏移（分数单位）")
for v,marker,col,label in [(0,"o",jade,"实际偏移"),(1,"|",rust,"权重上界"),(2,"D",navy,"所需中位数")]:
    d.plot([],[],marker,color=col,ms=10 if marker=="|" else 6,label=label)
d.legend(loc="upper center",bbox_to_anchor=(.5,-.26),ncol=3,frameon=False,fontsize=10)
fig.text(.036,.048,"D 图按种子汇总四批定压初态。横线为所需偏移的四分位区间。",color=grey,fontsize=10)
for suffix,dpi in [("_FIG.pdf",140),("_FIG.png",180),("_preview.png",95)]:
    fig.savefig(base/(stem+suffix),dpi=dpi)
