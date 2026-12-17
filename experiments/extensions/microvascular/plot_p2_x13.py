"""Decision figure for X13. Uses only the published tables."""
import csv
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

root=Path(sys.argv[1])
stem="GENFP_MICRO_MOTION_2026-12-15"
ink,grey,jade,navy,rust="#142D46","#456076","#00776D","#245B83","#B54C20"
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Microsoft YaHei","DejaVu Sans"],
                     "font.size":11,"text.color":ink,"axes.labelcolor":ink,"xtick.color":grey,
                     "ytick.color":grey,"axes.edgecolor":"#96AABA","axes.unicode_minus":False,
                     "pdf.fonttype":42})


def read(name,**filters):
    path=root/"report"/(stem+"_"+name+".csv")
    with path.open(encoding="utf8",newline="") as f:
        return [r for r in csv.DictReader(f) if all(r[k]==v for k,v in filters.items())]


def style(ax,title):
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title,loc="left",fontsize=13,weight="bold",pad=15,color=ink)
    ax.tick_params(length=0,pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="x",color="#E1E9EF",lw=.9)


fig,((a,b),(c,d))=plt.subplots(2,2,figsize=(14.2,8.8))
fig.subplots_adjust(left=.117,right=.952,top=.808,bottom=.135,wspace=.43,hspace=.57)
fig.text(.043,.946,"GenFP   /   方向值得保留，但两笔提议之间缺少退让空间",fontsize=18,weight="bold")
fig.text(.043,.897,"N300  定流    |    固定 E-Soft 历史，24 张底图 × 2 种子 × 15 步。各候选只核验当前一步，不写回下一状态。",color=grey)
style(a,"A    放开排序和采纳度，仍有强制搬量")
r=read("FLOOR",arm="l_path",time="all",history="E",seed="both",side="N")[0]
for j,(k,col) in enumerate(zip(["M","fixed","free","ref"],[rust,navy,navy,jade])):
    u=float(r[k])
    a.barh(j,u,.56,color=col)
    a.text(u+.55,j,f"{u:.2f}%",va="center",color=col,weight="bold")
a.set(yticks=range(4),yticklabels=["L-Path 实际","只放开排序","再放开采纳度","E-Soft 实际"],
      xlabel="同一历史上 15 步搬量之和 / 材料预算",xlim=(0,40),ylim=(3.55,-.55))
style(b,"B    沿原方向缩至 E 的搬量，失守大幅减少")
stages=["T1","T2-5","T6-15"]
for pos,(x,y,col,name) in enumerate([("actual","ref",rust,"L-Path 原幅"),
                                      ("matched","matched_e",navy,"L-Path 等量"),
                                      ("matched_e","ref",jade,"E-Soft")]):
    rows=read("TRIAL",arm="l_path",seed="both",history="E",side="N",action=x,ref=y)
    r={t:next(k for k in rows if k["time"]==t) for t in stages}
    yy=np.arange(3)+.25*(pos-1)
    val=[int(r[t]["fail"]) for t in stages]
    b.barh(yy,val,.21,color=col,label=name)
    for y0,u in zip(yy,val):
        b.text(u+2.5,y0,str(u),va="center",color=col,fontsize=10)
b.set(yticks=range(3),yticklabels=[f"{t}  /  {r[t]['safe']}" for t in stages],
      xlabel="起点达标后，当步失守的次数",xlim=(0,205),ylim=(2.53,-.53))
b.legend(frameon=False,loc="upper right",fontsize=10)
v=read("PAIRED",arm="l_path")
col=lambda key:np.array([float(r[key]) for r in v])
flag=lambda key:np.array([r[key]=="True" for r in v])
rescue=flag("pre_good")&~flag("actual_good")&flag("matched_good")
style(c,"C    救回的动作中，有多少超出原来的可选范围？")
xx,yy=100*col("common_move"),100*col("free")
hi=max(xx[rescue].max(),yy[rescue].max())*1.14
c.plot([0,hi],[0,hi],color=grey,ls="--",lw=1)
for m,colr in [(yy>xx+1.e-10,rust),(yy<=xx+1.e-10,navy)]:
    ok=m&rescue
    c.scatter(xx[ok],yy[ok],s=19,alpha=.72,color=colr,edgecolors="none")
c.text(.03,.92,f"{(rescue&(yy>xx+1.e-10)).sum()}/{rescue.sum()}  高于对角线",transform=c.transAxes,
       va="top",color=rust,weight="bold")
c.set(xlim=(0,hi),ylim=(0,hi),xlabel="等量回放实际搬量（%）",ylabel="两提议内最小搬量（%）")
style(d,"D    共同保持时，同量下哪一边更省功率？")
mask=flag("pre_good")&flag("matched_good")&flag("ref_good")
delta=100*np.log(col("matched_power")/col("ref_power"))[mask]
bins=np.linspace(min(-.2,delta.min()),0,22)
d.hist(delta[delta<0],bins=bins,color=jade,rwidth=.92)
d.hist(delta[delta>=0],bins=np.arange(0,delta.max()+bins[1]-bins[0],bins[1]-bins[0]),color=rust,rwidth=.92)
d.axvline(0,color=ink,lw=1.1)
d.text(.035,.93,f"{(delta<0).sum()}/{len(delta)}  L-Path 更低\n均值 {delta.mean():+.2f}",transform=d.transAxes,
       va="top",color=jade,weight="bold")
d.set(xlabel="100 × log（等量 L-Path 功率 / E-Soft 功率）",ylabel="动作数")
fig.text(.042,.028,"A 的下界来自逐边可选区间与材料守恒。B 的分母是各段起点已达标的动作。C 高于线表示连该搬量都选不到；低于线仍不保证能选到该方向。",color=grey,fontsize=10)
for suffix,dpi in [("_FIG.png",190),("_FIG.pdf",160),("_preview.png",92)]:
    fig.savefig(root/(stem+suffix),dpi=dpi,metadata={"CreationDate":None} if suffix.endswith(".pdf") else {})
