"""Build the X11 summary solely from archived reports."""
from pathlib import Path
import csv
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

base,out=map(Path,sys.argv[1:])
stem="GENFP_MICRO_PATH_SCALE_2026-12-15"


def read(label,**cond):
    folder="verification" if label=="SUMMARY" else "report"
    with (base/folder/(stem+"_"+label+".csv")).open(encoding="utf8",newline="") as f:
        return [r for r in csv.DictReader(f) if all(r[k]==str(v) for k,v in cond.items())]


ink="#152E43"
jade="#007766"
ochre="#B54F19"
blue="#39679A"
grey="#516775"
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Microsoft YaHei","DejaVu Sans"],
    "font.size":10.8,"axes.titleweight":"bold","text.color":ink,"axes.labelcolor":ink,
    "xtick.color":grey,"ytick.color":grey,"axes.edgecolor":"#9EB1BB",
    "axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42,"axes.unicode_minus":False})
fig,((a,b),(c,d))=plt.subplots(2,2,figsize=(13.4,8.65))
fig.subplots_adjust(left=.088,right=.962,bottom=.083,top=.85,wspace=.28,hspace=.56)
fig.text(.032,.95,"GenFP   /   原提议内的调整空间与规模迁移",fontsize=18,weight="bold")
fig.text(.033,.909,"A：59 条原始再失守轨迹的离线可行见证。  B–D：独立合成面板；每档 24 图、48 个闭塞事件、两个训练种子。",color=grey)

def style(ax,title):
    ax.set_title(title,loc="left",pad=15,fontsize=13.2)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=7)
    ax.grid(axis="y",color="#E3E9EB")

def series(ax,pos,arr,labels,colors):
    for j,(nums,label,color) in enumerate(zip(arr,labels,colors)):
        ax.plot(pos,nums,marker=("o","s","^")[j],linestyle=("-","--","-.")[j],
                color=color,label=label,ms=7.5,lw=2.3,markeredgecolor="white")
    ax.set_xticks(pos,["N42","N150","N300"])
    ax.set_xlim(-.2,2.25)
    ax.legend(loc="upper center",bbox_to_anchor=(.48,1.08),ncol=3,frameon=False,fontsize=9.8,columnspacing=1.4)

style(a,"A    固定受损管份额与全图搬量")
p=np.arange(3)
for offset,goal,title,color in ((-.18,"service","全图达标",jade),(.18,"restore","达标且恢复原压差",blue)):
    y=[int(read("REACH",domain=group,group="all",goal=goal)[0]["found"]) for group in ("same","interval","box")]
    a.bar(p+offset,y,width=.32,color=color,label=title)
    for x,v in zip(p+offset,y):
        a.text(x,v+1,str(v),color=color,ha="center",weight="bold")
a.set(xticks=p,xticklabels=["同额度换位置","包络内可变额度","放开提议包络"],ylim=(0,75),ylabel="找到见证的轨迹数 / 59",yticks=[0,15,30,45,59])
a.legend(loc="upper left",ncol=2,frameon=False,fontsize=9.9)
style(b,"B    完整图末态双赢与两种子一致性")
data=read("SUMMARY",arm="err")
for j,(k,label,col) in enumerate([("T15","合计 / 48",blue),("both","两种子均胜 / 24",ochre)]):
    nums=[int(r[k]) for r in data]
    den=[48,24][j]
    x=p+(j-.5)*.36
    b.bar(x,np.array(nums)*100/den,width=.316,color=col,label=label)
    for xx,q in zip(x,nums):
        b.text(xx,100*q/den+2,f"{q}/{den}",ha="center",fontsize=10.6,color=col,weight="bold")
b.set(xticks=p,xticklabels=["N42","N150","N300"],ylim=(0,119),ylabel="E-Soft 双赢率 (%)",yticks=[0,25,50,75,100])
b.legend(loc="upper right",ncol=2,frameon=False,fontsize=9.8)
style(c,"C    闭塞恢复不等于恢复后仍能降耗")
nums=[[int(r[k]) for r in data] for k in ("recovered","held","event_win")]
series(c,p,nums,["T15 达标","首次恢复后保持","T15 达标且降耗"],[jade,blue,ochre])
c.set(ylim=(0,89),ylabel="E-Soft 轨迹数 / 96",yticks=[0,20,40,60,80])
for j,color in enumerate([jade,blue,ochre]):
    for i,v in enumerate(nums[j]):
        c.text(i+.075,v+(3 if j==0 or (j==2 and not i) else -5),str(v),color=color,weight="bold")
style(d,"D    闭塞后再次失守：目标管增料与远端影响")
ev=[read("EXIT_SUMMARY",side="event",n=n)[0] for n in (42,150,300)]
nums=[[int(r[k]) for r in ev] for k in ("total","gain","gain_major")]
for j,(label,color) in enumerate(zip(("再失守","其中增料且导通升高","其中远端净损害过半"),(grey,jade,ochre))):
    xx=p+(j-1)*.245
    d.bar(xx,nums[j],width=.216,color=color,label=label)
    for i,v in zip(xx,nums[j]):
        d.text(i,v+.72,str(v),ha="center",color=color,weight="bold")
d.set(ylim=(0,47),xticks=p,xticklabels=["N42","N150","N300"],ylabel="E-Soft 轨迹数")
d.legend(loc="upper center",bbox_to_anchor=(.48,1.075),ncol=3,frameon=False,fontsize=9.4,
         columnspacing=.95,handlelength=1.3)
for ext in ("pdf","png"):
    fig.savefig(out/(stem+"_FIG."+ext),dpi=280,bbox_inches="tight",pad_inches=.21)
fig.savefig(out/(stem+"_preview.png"),dpi=96,bbox_inches="tight",pad_inches=.21)
