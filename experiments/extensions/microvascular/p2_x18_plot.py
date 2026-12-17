"""X18: distinguish a same-state action from a five-action continuation."""
import sys
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

base=Path(sys.argv[1])
stem="GENFP_MICRO_HISTORY_CROSS_2026-12-15"
ink,grey,jade,blue,rust="#122F44","#4B6478","#00796F","#295B88","#AF4820"
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Microsoft YaHei","DejaVu Sans"],
                     "font.size":11,"text.color":ink,"axes.labelcolor":ink,"xtick.color":grey,
                     "ytick.color":grey,"axes.unicode_minus":False,"pdf.fonttype":42})


def rows(name):
    with (base/"report"/(stem+"_"+name+".csv")).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def bars(ax,labels,table,caption,high,den):
    ax.set_title(caption,loc="left",fontsize=14,fontweight="bold",pad=14)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x",linewidth=.75,color="#DFE7EB")
    for j,(h,c) in enumerate([("P",rust),("R",jade)]):
        y=np.arange(len(labels))+(j-.5)*.33
        v=table[h]
        ax.barh(y,v,height=.28,color=c)
        for i,m in enumerate(v):
            ax.text(m+high*.012,y[i],str(m)+den[h],ha="left",va="center",color=ink,fontsize=10)
    ax.set(yticks=range(len(labels)),yticklabels=labels,xlim=(0,high))
    ax.tick_params(length=0,pad=5)
    ax.invert_yaxis()


s={(r["host"],r["arm"]):int(r["bad"]) for r in rows("SAME") if r["mode"]=="equal" and r["seed"]=="all"}
a={(r["host"],r["arm"]):r for r in rows("FOLLOW") if r["group"]=="both"}
n=a["P","PPP"]["n"]
pairs=["PP","RP","PR","RR"]
arms=["PPP","RPP","PRP","RRP","RRR"]
fig,(ax,bx)=plt.subplots(1,2,figsize=(13.6,6.05))
fig.subplots_adjust(left=.145,right=.96,top=.73,bottom=.18,wspace=.53)
fig.text(.038,.92,"GenFP   /   失守取决于此前的分配，还是接下来的动作？",weight="bold",fontsize=18)
fig.text(.038,.85,"N300 持续闭塞     P = 单价格     R = Ratio-10     字母依次表示总采纳量、逐管落点、执行比例的来源",color=grey)
bars(ax,["PP","RP","PR","RR"],{h:[s[h,k] for k in pairs] for h in "PR"},
     "A    同状态等搬量：单步失守次数",20,{"P":"/451","R":"/453"})
bars(bx,arms,{h:[int(a[h,k]["success"]) for k in arms] for h in "PR"},
     "B    T10 双方达标：后五步持续达标数",int(n)*1.22,dict.fromkeys("PR","/"+n))
fig.text(.055,.07,"■   单价格前史",color=rust,weight="bold")
fig.text(.216,.07,"■   Ratio-10 前史",color=jade,weight="bold")
fig.text(.397,.07,"左侧按两种前史各自达标的动作计数，越少越好。右侧用同一批事件，越多越好。",color=grey,fontsize=10)
for suffix,dpi in [("_FIG.pdf",150),("_FIG.png",195),("_preview.png",100)]:
    fig.savefig(base/(stem+suffix),dpi=dpi)
