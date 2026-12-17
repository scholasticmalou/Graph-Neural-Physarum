"""X12 paired outcomes from compact, published numerical tables."""
from pathlib import Path
import csv
import sys
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

root=Path(sys.argv[1])
stem="GENFP_MICRO_DUAL_PATH_2026-12-15"
ink,grey,jade,navy,red="#142D46","#456076","#00776D","#245B83","#B04C23"
arms=("base","f_near","f_path","live","l_near","l_path")
labels=("E-Soft","F-Near","F-Path","Live","L-Near","L-Path")
cols=("legacy","42","150","300")
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Microsoft YaHei","DejaVu Sans"],
                     "font.size":10.8,"axes.titleweight":"bold","text.color":ink,"axes.labelcolor":ink,
                     "xtick.color":grey,"ytick.color":grey,"axes.edgecolor":"#99ABBC",
                     "axes.unicode_minus":False,"pdf.fonttype":42})


def table(k):
    with (root/"report"/(stem+"_"+k+".csv")).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def get(data,**kw):
    return next(r for r in data if all(r[k]==v for k,v in kw.items()))


def title(ax,msg):
    ax.set_title(msg,loc="left",fontsize=13,pad=11)
    for side in ("left","top","right","bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0,pad=6)


def heat(ax,label,metric,den,color):
    title(ax,label)
    values=np.array([[int(get(perf,arm=k,seed="all",split=n)[metric]) for n in cols] for k in arms])
    size=np.array([int(get(perf,arm="base",seed="all",split=n)[den]) for n in cols])
    rate=values/size
    cmap=LinearSegmentedColormap.from_list("metric",["#F0F5F7",color])
    ax.imshow(rate,vmin=0,vmax=1,aspect="auto",cmap=cmap)
    ax.set(xticks=np.arange(4),xticklabels=["原面板","N42","N150","N300"],yticks=np.arange(6),yticklabels=labels)
    for j,i in np.ndindex(values.shape):
        ax.text(i,j,f"{values[j,i]}/{size[i]}",ha="center",va="center",color="white" if rate[j,i]>.58 else ink,
                weight="bold" if values[j,i]==values[:,i].max() else "normal")
    ax.axhline(2.5,color="white",lw=3)
    ax.axvline(.5,color="white",lw=3)


perf=table("VERDICT")
power=table("POWER")
stats=table("PANELS")
fig,((a,b),(c,d))=plt.subplots(2,2,figsize=(13.65,8.35))
fig.subplots_adjust(left=.103,right=.954,top=.838,bottom=.096,wspace=.36,hspace=.49)
fig.text(.04,.948,"GenFP   /   逐边协调对交付与效率的影响",fontsize=18,weight="bold")
fig.text(.04,.90,"F：冻结基本提议；L：联合训练；Live：只解冻主干。Near 只投递一跳，Path 沿当前流路传递。所有结果取固定 E24。",color=grey)
heat(a,"A    完整图末态双赢", "T15","n",navy)
heat(b,"B    闭塞首次恢复后持续达标", "held","events",jade)
title(c,"C    N300 共同达标功率相对 E-Soft")
y=np.arange(5)
for j,(side,color,tag,mark) in enumerate([("D",navy,"定压","s"),("N",jade,"定流","o"),("event",red,"闭塞","^")]):
    vals=[get(power,split="300",arm=k,ref="base",panel=side) for k in arms[1:]]
    x,lo,hi=(np.array([float(v[key]) if v[key] and int(v["n"])>=5 else np.nan for v in vals])
             for key in ("value","lo","hi"))
    c.errorbar(x,y+.20*(j-1),xerr=np.maximum(0,np.stack((x-lo,hi-x))),capsize=2,fmt=mark,markersize=4.5,
               color=color,elinewidth=1.25,label=tag)
c.axvline(0,color=grey,ls=":",lw=1.2)
c.set(yticks=y,yticklabels=labels[1:],ylim=(4.5,-1.25),xlabel="功率差 (%) 与 95% 区间；共同达标少于 5 例不画")
c.legend(loc="upper center",ncol=3,frameon=False,borderaxespad=0.,fontsize=9.8)
c.grid(axis="x",color="#DFE7EA",lw=.75)
c.set_axisbelow(True)
title(d,"D    N300 闭塞：分支改变的材料位置")
idx=(1,2,4,5)
for j,(metric,color,label) in enumerate([("adjust",navy,"清除分支"),("near",red,"传播缩至一跳")]):
    x=np.array([float(get(stats,split="300",arm=arms[i],seed="all",side="event")[metric]) for i in idx])
    x=100*x
    d.barh(np.arange(4)+.165*(j*2-1),x,height=.285,label=label,color=color)
    for k,v in enumerate(x):
        if v>0:
            d.text(v+.015*max(1.,max(x)),k+.165*(j*2-1),f"{v:.3f}",fontsize=9.7,color=color,va="center")
d.set(yticks=np.arange(4),yticklabels=[labels[i] for i in idx],ylim=(3.5,-1.16),
      xlabel="同状态分配差（逐步累计，占总材料 %）")
d.set_xlim(0,max(.1,d.get_xlim()[1]*1.2))
d.legend(loc="upper center",ncol=2,frameon=False,borderaxespad=0.,fontsize=9.8)
d.set_axisbelow(True)
d.grid(axis="x",color="#DFE7EA",lw=.75)
for ext in ("pdf","png"):
    fig.savefig(root/(stem+"_FIG."+ext),dpi=270,bbox_inches="tight",pad_inches=.2)
fig.savefig(root/(stem+"_preview.png"),dpi=98,bbox_inches="tight",pad_inches=.2)
