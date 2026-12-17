"""P2-X3: closed-loop deliveries, service histories, and loss mismatch."""
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
import numpy as np

stem = Path(sys.argv[1])


def data(key):
    with stem.with_name(stem.name+"_"+key+".csv").open(encoding="utf8") as fp:
        return list(csv.DictReader(fp))


plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
                     "pdf.fonttype":42,"font.size":11.5,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.linewidth":1.,"axes.edgecolor":"#758995",
                     "axes.labelcolor":"#203A44","xtick.color":"#334E5A","ytick.color":"#334E5A",
                     "text.color":"#193444"})
fig, axes = plt.subplots(2,2,figsize=(13.4,9.1))
fig.subplots_adjust(left=.079,right=.975,bottom=.088,top=.87,hspace=.43,wspace=.25)
a,b,c,d=axes.flat
palette = {"h":("H, half","#576C8F","--","s"),
           "sq0":("Soft-0.5","#007B6C","-","o"),
           "hl":("H-Learn","#BC592A","--","D"),
           "sql":("SoftQ-Learn","#7A4789","-","^")}
for ax,title in zip(axes.flat,("A   Intact networks: both D and N win",
                        "B   Occlusions: held since first recovery",
                        "C   Service histories at T15",
                        "D   Loss trade-off for 64 relapses"),strict=True):
    ax.set_title(title,loc="left",fontsize=14,pad=12,fontweight="bold")
    ax.grid(axis="y",color="#DDE5E8",lw=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=3)
series=data("CURVES")
for axis,key,top,ticks,ylabel in ((a,"both",85,[0,20,40,60,80],"Paired wins / 80"),
                                  (b,"held",132,[0,30,60,90,120],"Uninterrupted recoveries / 158")):
    for arm,(label,col,style,symbol) in palette.items():
        vals=[int(v[key]) for v in series if v["arm"]==arm and int(v["t"])>0]
        assert len(vals)==15
        axis.plot(range(1,16),vals,color=col,lw=2.15,ls=style,marker=symbol,
                  ms=5.4,mfc="white" if style=="--" else col,label=label)
    axis.set(xlim=(.6,15.4),ylim=(0,top),xticks=[1,3,5,7,9,11,13,15],yticks=ticks,
             xlabel="Adaptation step",ylabel=ylabel)
fig.legend(*a.get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.516,.997),
           ncol=4,columnspacing=3.,frameon=False,fontsize=12.5)
scores = {v["arm"]:v for v in data("SCORES")
          if v["side"]=="D" and v["split"]=="occ" and v["seed"]=="all"}
parts={"Held":"#126F65","Lost, regained":"#B4D9D5","Lost, still short":"#DB835E","Never reached":"#DCE1E9"}
for i,arm in enumerate(palette):
    h=scores[arm]
    held,returned,ok,ever=[int(h[k]) for k in ("held","returned","ok","ever")]
    assert held+returned==ok
    start=0
    for j,(n,col) in enumerate(zip((held,returned,ever-ok,158-ever),parts.values(),strict=True)):
        c.barh(3-i,n,height=.64,left=start,color=col,edgecolor="white",lw=1.2)
        c.text(start+n/2,3-i,str(n),ha="center",va="center",color="white" if j==0 else "#193444",
               weight="bold",fontsize=10.4)
        start+=n
    assert start==158
c.set(yticks=range(4),yticklabels=[v[0] for v in reversed(list(palette.values()))],
      xticks=[0,40,80,120,158],xlim=(0,158),ylim=(-.55,4.65),xlabel="Event and seed pairs at T15")
c.grid(False)
c.spines["left"].set_visible(False)
c.tick_params(axis="y",length=0,labelsize=10)
c.legend(handles=[Patch(facecolor=v,label=k) for k,v in parts.items()],loc="upper center",
         ncol=2,frameon=False,columnspacing=1.1,fontsize=10.5,handlelength=1.4)
cases=[v for v in data("OBJECTIVE") if v["before"]=="sq0" and v["after"]=="sql"
       and v["side"]=="event" and v["held0"]=="1" and v["held"]=="0" and int(v["exit"])>0]
x,y=[np.array([float(v[k]) for v in cases]) for k in ("eff","pressure")]
x=-x
assert len(x)==64 and (x>y).sum()==62
d.fill_between([0,.205],[0,.205],[.205,.205],color="#F2F4F7",zorder=0)
d.plot([0,.205],[0,.205],ls="--",color="#566F78",lw=1.2)
d.scatter(x,y,c=np.where(x>y,"#7A4789","#BC592A"),s=32,edgecolors="white",lw=.65,alpha=.91)
d.text(.012,.130,"Higher loss: 2",size=11.5,color="#9E4E25",weight="bold")
d.text(.238,.027,"Lower loss: 62",size=11.5,color="#693F77",weight="bold")
d.set(xlabel="Reduction in mean log power",ylabel="Increase in weighted deficit loss",
      xticks=np.arange(0,.36,.07),yticks=[0,.05,.1,.15,.2],xlim=(0,.35),ylim=(-.015,.205))
for suffix in ("pdf","png"):
    fig.savefig(stem.with_name(stem.name+"_FIG."+suffix),dpi=320,bbox_inches="tight",pad_inches=.11)
fig.savefig(stem.parent/"preview.png",dpi=108,bbox_inches="tight",pad_inches=.11)
plt.close(fig)
