"""X14 result plate. Consume only the reproducible summary tables."""
from pathlib import Path
import csv
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

base=Path(sys.argv[1])
stem="GENFP_MICRO_EXECUTION_2026-12-15"
ink,grey,jade,navy,rust,gold="#122F44","#4B6478","#00796F","#295B88","#AF4820","#976000"
arms=["base","half","unit","l_path","constant","state"]
titles=["E-Soft","Soft-0.5","Unit","L-Path 原幅","固定比例","状态比例"]
labels=["原面板","N42","N150","N300"]
panels=["legacy","42","150","300"]
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Microsoft YaHei","DejaVu Sans"],
                     "font.size":10.7,"text.color":ink,"axes.labelcolor":ink,"xtick.color":grey,
                     "ytick.color":grey,"axes.edgecolor":"#96AABA","axes.unicode_minus":False,
                     "pdf.fonttype":42})


def rows(name):
    with (base/"report"/(stem+"_"+name+".csv")).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def style(ax,title):
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title,loc="left",fontsize=13,weight="bold",pad=12,color=ink)
    ax.tick_params(length=0,pad=5)
    ax.set_axisbelow(True)


verdict={(r["arm"],r["panel"]):r for r in rows("VERDICT") if r["seed"]=="all"}
curves=rows("CURVE")


def heat(ax,k,den,title,col):
    style(ax,title)
    v=np.array([[int(verdict[a,s][k]) for s in panels] for a in arms])
    n=np.array([[int(verdict[a,s][den]) for s in panels] for a in arms])
    cmap=LinearSegmentedColormap.from_list("rate",["#F2F6F7",col])
    ax.imshow(v/n,vmin=0.,vmax=1.,cmap=cmap,aspect="auto")
    ax.set(yticks=range(6),yticklabels=titles,xticks=range(4),xticklabels=labels)
    for j,i in np.ndindex(v.shape):
        ax.text(i,j,f"{v[j,i]}/{n[j,i]}",ha="center",va="center",weight="bold" if j==5 else "normal",
                color="white" if v[j,i]/n[j,i]>.58 else ink)
    ax.axhline(2.5,color="white",lw=3)


fig,((a,b),(c,d))=plt.subplots(2,2,figsize=(14,8.9))
fig.subplots_adjust(left=.11,right=.962,top=.827,bottom=.144,wspace=.28,hspace=.52)
fig.text(.041,.949,"GenFP   /   从实际材料出发，学习一次交换执行多少",fontsize=18,weight="bold")
fig.text(.041,.902,"三组执行对照冻结同一份 L-Path 方向权重。完整双赢要求定压、定流两侧均达标且降耗；闭塞保持要求曾恢复且此后不再失守。",color=grey)
heat(a,"T15","n","A    完整图末态双赢",navy)
heat(b,"held","events","B    持续闭塞下首达后保持",jade)
style(c,"C    N300 定流侧全图达标数")
style(d,"D    N300 状态头在三类任务上的执行比例")
for ax in (c,d):
    ax.grid(axis="y",color="#DEEAEE",lw=.85)
    ax.set(xticks=[1,3,5,7,9,11,13,15],xlabel="材料更新步",xlim=(.65,15.35))


def line(ax,arm,side,k,color,label,dash="-"):
    points=[r for r in curves if r["seed"]=="all" and r["panel"]=="300" and r["side"]==side and r["arm"]==arm]
    assert [int(r["t"]) for r in points]==list(range(1,16))
    ax.plot(range(1,16),[float(r[k]) for r in points],color=color,marker="o",ms=3.8,
            lw=2,ls=dash,label=label)
for i,color,ls in [(0,navy,"--"),(3,rust,":"),(4,gold,"-."),(5,jade,"-")]:
    line(c,arms[i],"N","ok",color,titles[i],ls)
c.set(ylim=(-1,50),yticks=[0,12,24,36,48])
for side,name,color in [("D","定压",navy),("N","定流",jade),("event","闭塞",rust)]:
    line(d,"state",side,"alpha",color,name)
line(d,"constant","N","alpha",grey,"常数参照","--")
d.set(ylim=(0,1),yticks=[0,.25,.5,.75,1])
for ax in (c,d):
    ax.legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,-.235),ncol=4,
              handlelength=1.9,fontsize=10,columnspacing=1.4)
fig.text(.042,.018,"每个神经模型有两个种子；Unit 是确定性参照，仅计一份。N300 含 24 张底图、48 个闭塞事件。C、D 的曲线使用各自闭环历史。",color=grey,fontsize=10)
for suffix,dpi in [("_FIG.png",190),("_FIG.pdf",160),("_preview.png",92)]:
    fig.savefig(base/(stem+suffix),dpi=dpi,metadata={"CreationDate":None} if suffix.endswith("pdf") else {})
