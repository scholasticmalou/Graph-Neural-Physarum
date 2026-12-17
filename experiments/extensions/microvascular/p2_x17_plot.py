"""X17 result plate. Consume only the reproducible summary tables."""
from pathlib import Path
import csv
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

base=Path(sys.argv[1])
stem="GENFP_MICRO_ONE_PRICE_2026-12-15"
ink,grey,jade,navy,rust,gold="#122F44","#4B6478","#00796F","#295B88","#AF4820","#976000"
arms=["base","half","unit","l_path","state","ratio10","price"]
titles=["E-Soft","Soft-0.5","Unit","L-Path 原幅","X14 状态比例","Ratio-10","单价格"]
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
        ax.text(i,j,f"{v[j,i]}/{n[j,i]}",ha="center",va="center",weight="bold" if j==6 else "normal",
                color="white" if v[j,i]/n[j,i]>.58 else ink)
    ax.axhline(5.5,color="white",lw=3)




fig,((a,b),(c,d))=plt.subplots(2,2,figsize=(14.2,9.65),gridspec_kw={"height_ratios":[1.18,1]})
fig.subplots_adjust(left=.108,right=.957,top=.844,bottom=.14,wspace=.31,hspace=.50)
fig.text(.04,.949,"GenFP   /   一个守恒价格能否替代独立采纳网络？",fontsize=18,weight="bold")
fig.text(.04,.902,"原面板为旧 N24 和 N42，另三批为独立底图。上排比较末态与过程；下排只看 N300 两种子共 48 个图种子对、96 个闭塞事件。",color=grey)
heat(a,"T15","n","A    末态双赢：定压和定流均达标且降耗",navy)
heat(b,"held","events","B    闭塞保持：首次达标后不再失守",jade)
style(c,"C    完整图定流：全图达标数 / 48")
style(d,"D    闭塞：截至当步恢复且未失守 / 96")
for ax,limit in ((c,48),(d,96)):
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#DEEAEE",lw=.8)
    ax.set(xticks=[1,3,5,7,9,11,13,15],xlim=(.6,15.4),ylim=(-1,limit*1.06),
           yticks=np.arange(0,limit+1,limit//4),xlabel="材料更新步")
paths=rows("PATHS")
for name,color,ls,i in [("E-Soft",grey,":",0),("X14 状态比例",navy,"--",4),
                         ("Ratio-10",rust,"-.",5),("单价格",jade,"-",6)]:
    for ax,role in [(c,"N"),(d,"event")]:
        states=[v["states"] for v in paths if v["panel"]=="300" and v["arm"]==arms[i] and v["side"]==role]
        assert len(states)==(48 if ax==c else 96)
        count=[sum(int(z[t]=="1" and (ax==c or "10" not in z[:t+1])) for z in states) for t in range(1,16)]
        ax.plot(range(1,16),count,color=color,label=name,ls=ls,lw=2.4 if i==6 else 1.7,marker="o",ms=3.8)
handles,names=c.get_legend_handles_labels()
fig.legend(handles,names,loc="lower center",bbox_to_anchor=(.52,.034),ncol=4,frameon=False)
fig.text(.045,.018,"神经模型各取两个种子；Unit 为确定性解析参照，仅计一份。闭塞保持在首次恢复时计入，失守后移除，不因再次恢复重新计入。",fontsize=10,color=grey)
for suffix,dpi in [("_FIG.png",190),("_FIG.pdf",160),("_preview.png",92)]:
    fig.savefig(base/(stem+suffix),dpi=dpi,metadata={"CreationDate":None} if suffix.endswith("pdf") else {})
