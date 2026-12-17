"""X16 result plate. Consume only the reproducible summary tables."""
from pathlib import Path
import csv
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

base=Path(sys.argv[1])
stem="GENFP_MICRO_COMPONENTS_2026-12-15"
ink,grey,jade,navy,rust,gold="#122F44","#4B6478","#00796F","#295B88","#AF4820","#976000"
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



same=rows("SAME")
closed={r["arm"]:r for r in rows("CLOSED") if r["seed"]=="both"}
curves=rows("CURVE")
fig,((a,b),(c,d))=plt.subplots(2,2,figsize=(14.3,9.3),gridspec_kw={"height_ratios":[.86,1.25]})
fig.subplots_adjust(left=.101,right=.951,top=.825,bottom=.13,hspace=.52,wspace=.31)
fig.text(.045,.95,"GenFP   /   同一个降耗方向，何时需要协调？",fontsize=18,weight="bold")
fig.text(.045,.897,"上排：固定历史，只改变当步。下排：固定权重，各组独立更新 15 步。两种子共同评估，不以替代动作挑选结果。",color=grey)
def heat(ax,title,scene,metric,color):
    style(ax,title)
    stages=["s","f","mix","soft","path"]
    m=["raw","dose","equal"]
    table={(r["mode"],r["arm"]):int(r[metric]) for r in same if r["scene"]==scene and r["seed"]=="both"}
    v=np.array([[table[k,z] for z in stages] for k in m])
    cmap=LinearSegmentedColormap.from_list("mix",["#F0F5F8",color])
    ax.imshow(v,aspect="auto",cmap=cmap,vmin=0,vmax=v.max())
    ax.set(xticks=range(5),xticklabels=["基本 s","边界 f","均匀组合","Soft","加 Path"],
           yticks=range(3),yticklabels=["原幅","原执行比例","等搬量"])
    for j,i in np.ndindex(v.shape):
        ax.text(i,j,str(v[j,i]),ha="center",va="center",color="white" if v[j,i]>.58*v.max() else ink,
                weight="bold" if v[j,i]==v.max() else "normal",fontsize=12)
heat(a,"A    定压初态：达标且降耗 / 224","A","win",navy)
heat(b,"B    定流首次失守：当步能救回 / 30","B_first","ok",jade)
style(c,"C    N300 完整图双赢 / 48")
arms=["s","f","mix","soft","half","raw","path"]
labels=["基本 s","边界 f","均匀组合","仅 Soft","固定 θ","去掉 α","完整模型"]
y=np.arange(len(arms))
for t,dy,col,name in [("T1",-.167,"#A2B8C9","首步"),("T15",.167,navy,"末态")]:
    val=[int(closed[k][t]) for k in arms]
    c.barh(y+dy,val,height=.30,color=col,label=name)
    for j,v in enumerate(val):
        c.text(v+.65,j+dy,str(v),va="center",fontsize=9.5)
c.set(xlim=(0,53),ylim=(6.6,-.55),yticks=y,yticklabels=labels,xticks=[0,12,24,36,48])
c.legend(loc="lower center",bbox_to_anchor=(.5,-.208),ncol=2,frameon=False)
style(d,"D    N300 闭塞：已恢复且始终保持 / 96")
for key,color,ls,label in [("mix",grey,":","均匀组合"),("raw",rust,"--","去掉 α"),
                             ("soft",gold,"-.","仅 Soft"),("path",jade,"-","完整模型")]:
    r=[i for i in curves if i["arm"]==key and i["side"]=="event"]
    v=[sum(int(s["held"]) for s in r if int(s["t"])==t) for t in range(1,16)]
    d.plot(range(1,16),v,color=color,ls=ls,marker="o",ms=3.8,lw=2.1,label=label)
    d.text(15.35,v[-1],str(v[-1]),color=color,va="center",weight="bold")
d.set(xticks=[1,3,5,7,9,11,13,15],xlim=(.6,16.5),ylim=(0,98),yticks=[0,24,48,72,96])
d.legend(loc="lower center",bbox_to_anchor=(.5,-.208),frameon=False,ncol=4,fontsize=10,handlelength=1.7,columnspacing=1)
for ax in [c,d]:
    ax.set_axisbelow(True)
    ax.grid(axis="y" if ax==d else "x",color="#DEEAEE",lw=.8)
fig.text(.043,.022,"A 合并四批起点；B 在完整模型的首次失守处取样，不能代表全体状态。C 的 θ 固定为 0.5，去掉 α 表示执行原幅。D 再失守后不重新计入。",color=grey,fontsize=10)
for suffix,dpi in [("_FIG.png",190),("_FIG.pdf",160),("_preview.png",92)]:
    fig.savefig(base/(stem+suffix),dpi=dpi,metadata={"CreationDate":None} if suffix.endswith("pdf") else {})
