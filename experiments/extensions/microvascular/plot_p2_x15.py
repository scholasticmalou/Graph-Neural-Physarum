"""X15 result plate. Consume only the reproducible summary tables."""
from pathlib import Path
import csv
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

base=Path(sys.argv[1])
stem="GENFP_MICRO_RADIUS_2026-12-15"
ink,grey,jade,navy,rust,gold="#122F44","#4B6478","#00796F","#295B88","#AF4820","#976000"
arms=["base","l_path","constant","state","ratio10","fixed","radius"]
titles=["E-Soft","L-Path 原幅","固定比例","X14 状态比例","Ratio-10","固定尺度","状态尺度"]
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
def heat(ax,k,den,title,col):
    style(ax,title)
    v=np.array([[int(verdict[a,s][k]) for s in panels] for a in arms])
    n=np.array([[int(verdict[a,s][den]) for s in panels] for a in arms])
    cmap=LinearSegmentedColormap.from_list("rate",["#F2F6F7",col])
    ax.imshow(v/n,vmin=0.,vmax=1.,cmap=cmap,aspect="auto")
    ax.set(yticks=range(len(arms)),yticklabels=titles,xticks=range(4),xticklabels=labels)
    for j,i in np.ndindex(v.shape):
        ax.text(i,j,f"{v[j,i]}/{n[j,i]}",ha="center",va="center",weight="bold" if j==4 else "normal",
                color="white" if v[j,i]/n[j,i]>.58 else ink)
    ax.axhline(3.5,color="white",lw=3)



fig,((a,b),(c,d))=plt.subplots(2,2,figsize=(14.5,9.55),gridspec_kw={"height_ratios":[1.18,1]})
fig.subplots_adjust(left=.115,right=.952,top=.842,bottom=.15,wspace=.33,hspace=.48)
fig.text(.042,.951,"GenFP   /   直接学习交换尺度，能否兼顾预防和急救？",fontsize=18,weight="bold")
fig.text(.042,.911,"分隔线上方是封存参照。下方三组均去掉总搬量与最大相对步幅的直接输入。Ratio-10 保留原比例输出，另两组改用交换尺度。",color=grey)
heat(a,"T15","n","A    定压与定流同时达标且降耗",navy)
heat(b,"held","events","B    闭塞首次达标后持续保持",jade)
style(c,"C    N300 定流侧：全图达标数 / 48")
style(d,"D    N300 闭塞：截至当步已恢复且未再失守 / 96")
for ax,limit in [(c,48),(d,96)]:
    ax.grid(axis="y",color="#DEEAEE",lw=.8)
    ax.set(xticks=[1,3,5,7,9,11,13,15],xlabel="材料更新步",xlim=(.65,15.35),
           ylim=(-1,limit*1.06),yticks=np.arange(0,limit+1,limit//4))

paths=rows("PATHS")
for label,color,ls,i in [("E-Soft",grey,":",0),("X14 状态比例",navy,"--",3),
                         ("状态尺度",gold,"-.",6),("固定尺度",rust,":",5),("Ratio-10",jade,"-",4)]:
    for ax,role in [(c,"N"),(d,"event")]:
        states=[v["states"] for v in paths if v["panel"]=="300" and v["arm"]==arms[i] and v["side"]==role]
        assert len(states)==(48 if ax==c else 96)
        count=[sum(int(z[t]=="1" and (ax==c or "10" not in z[:t+1])) for z in states) for t in range(1,16)]
        ax.plot(range(1,16),count,color=color,label=label,ls=ls,lw=2.5 if i==4 else 1.65,marker="o",ms=3.5)
handles,names=c.get_legend_handles_labels()
fig.legend(handles,names,loc="lower center",bbox_to_anchor=(.52,.039),ncol=5,frameon=False)
fig.text(.045,.018,"N300 采用 X12 独立底图 24 张、闭塞事件 48 个、训练种子 2 个。D 的曲线只在首次恢复时加入，发生失守便移除，即使后面恢复也不重新计入。",fontsize=10,color=grey)
for suffix,dpi in [("_FIG.png",190),("_FIG.pdf",160),("_preview.png",92)]:
    fig.savefig(base/(stem+suffix),dpi=dpi,metadata={"CreationDate":None} if suffix.endswith("pdf") else {})
