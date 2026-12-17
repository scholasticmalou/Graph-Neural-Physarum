"""Plot P2 with every terminal failure visible. Inputs are the archived step records."""
import csv
from collections import defaultdict
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
                     "pdf.fonttype":42,"font.size":12,"axes.linewidth":1.3,
                     "axes.spines.top":False,"axes.spines.right":False,
                     "axes.edgecolor":"#65717d","text.color":"#172b38","axes.labelcolor":"#172b38",
                     "xtick.color":"#3b515c","ytick.color":"#3b515c"})

source,dest=map(Path,sys.argv[1:])
groups=defaultdict(dict)
real=defaultdict(list)
colors={"joint":"#0F4D92","contrast":"#B64342","damage":"#008673","damage_cond":"#9A4D8E"}
with source.open(encoding="utf8") as f:
    for row in csv.DictReader(f):
        tag,arm,side=row["split"],row["arm"],row["side"]
        if tag=="real":
            real[arm,int(row["seed"])].append(row)
        if arm not in colors and arm!="unit":
            continue
        if side=="M" or tag not in ("id_24","ood_42","event_id_24","event_ood_42"):
            continue
        scene="event" if tag.startswith("event_") else "static"
        sample=(tag,int(row["index"]),int(row["seed"]))
        groups[scene,arm].setdefault(sample,{}).setdefault(side,[]).append(row)

def curve(scene,arm):
    y=[]
    for values in groups[scene,arm].values():
        out=np.ones(16,bool)
        for k in (["D","N"] if scene=="static" else ["D"]):
            states=values[k]
            assert [int(r["t"]) for r in states]==list(range(16))
            power=np.array([float(r["power"]) for r in states])
            out&=np.array([int(r["ok"])==1 for r in states])
            if scene=="static":
                out&=power<power[0]*(1.-1.e-8)
        y.append(out)
    return np.array(y)

fig=plt.figure(figsize=(13.2,9.6))
grid=fig.add_gridspec(2,2,height_ratios=(1,1.55),left=.077,right=.972,top=.875,
                      bottom=.064,wspace=.26,hspace=.38)
a,b,c=fig.add_subplot(grid[0,0]),fig.add_subplot(grid[0,1]),fig.add_subplot(grid[1,:])
for ax,head in ((a,"A   Both boundaries: service + lower power"),
                (b,"B   Persistent occlusion: full recovery")):
    ax.set_title(head,loc="left",fontsize=14,fontweight="bold",pad=16)
    ax.set(xlim=(.75,15.38),xticks=[1,3,5,7,9,11,13,15],ylim=(0,103),
           yticks=[0,25,50,75,100],xlabel="Adaptation step")
    ax.grid(axis="y",color="#dfe6e9",lw=.9)
    ax.set_axisbelow(True)
    ax.tick_params(length=3)
a.set_ylabel("Pairs passing (%)")
b.set_ylabel("Events recovered (%)")
for arm,col in colors.items():
    series=curve("static",arm)
    assert len(series)==80
    a.plot(range(1,16),100*series[:,1:].mean(0),color=col,lw=2.1,
           marker="o" if arm in ("joint","damage") else "s",markersize=4.5,clip_on=False)
    if arm.startswith("damage"):
        z=curve("event",arm)
        assert len(z)==158
        b.plot(range(1,16),100*z[:,1:].mean(0),color=col,lw=2.2,
               marker="o" if arm=="damage" else "s",markersize=4.5)
        b.plot(range(1,16),100*np.maximum.accumulate(z,1)[:,1:].mean(0),color=col,lw=1.5,ls="--")
for ax,kind in ((a,"static"),(b,"event")):
    ax.plot(15,100*curve(kind,"unit")[:,-1].mean(),"D",color="#303944",ms=7,mec="white",mew=1.1)
fig.legend(handles=[Line2D([],[],color=col,lw=2.4,label=arm) for arm,col in colors.items()]+
           [Line2D([],[],color="#44525c",lw=1.6,ls="--",label="Ever recovered (B)"),
            Line2D([],[],marker="D",ls="none",color="#303944",label="Unit at T15")],
           loc="upper center",bbox_to_anchor=(.53,.985),ncol=6,frameon=False,columnspacing=1.45)
c.set_title("C   Real network: targets below the flow requirement (out of 553)",loc="left",
            pad=7,fontsize=14,fontweight="bold")
labels=[(a,s) for a in ("absolute","joint","contrast","damage","damage_cond") for s in (0,1)]+[("unit",-1)]
c.set_xlim(-4.6,20.6)
c.set_ylim(len(labels)-.28,-2.1)
c.axis("off")
for k,t in ((-4.45,"Model"),(-1.42,"Seed"),(17.35,"T15 (nW)"),(19.55,"Service")):
    c.text(k,-1.15,t,ha="left" if k<-2 else "center",va="center",fontweight="bold",fontsize=11)
for t in range(16):
    c.text(t,-1.15,str(t),ha="center",va="center",fontweight="bold",fontsize=11)
for i,(arm,s) in enumerate(labels):
    seq=real[arm,s]
    assert [int(r["t"]) for r in seq]==list(range(16))
    if s!=1:
        c.text(-4.45,i,arm if s>=0 else "Unit",va="center",fontweight="bold",
               color=colors.get(arm,"#344751"))
    c.text(-1.42,i,str(s) if s>=0 else "-",va="center",ha="center")
    for t,value in enumerate(seq):
        n=int(value["unmet"])
        assert bool(int(value["ok"]))==(n==0)
        color="#dcefe9" if not n else ("#ffddc5" if n<=3 else "#ec9d80" if n<15 else "#993d3a")
        c.add_patch(Rectangle((t-.48,i-.465),.96,.93,facecolor=color,edgecolor="none"))
        c.text(t,i,str(n),va="center",ha="center",fontsize=10.5,
               color="#528172" if n==0 else "#6d2922" if n<15 else "white")
    final=seq[-1]
    good=int(final["ok"])
    c.text(17.35,i,f'{float(final["power"]):.2f}',ha="center",va="center",fontweight="bold" if good else None)
    c.text(19.55,i,"Pass" if good else "Fail",ha="center",va="center",
           color="#007561" if good else "#a13a33",fontweight="bold" if good else None)
    if s==1:
        c.hlines(i+.5,-4.45,20.4,color="#bccad0",lw=.9)
for suffix,dpi in (("png",170),("pdf",300)):
    fig.savefig(dest.with_suffix("."+suffix),dpi=dpi,bbox_inches="tight",pad_inches=.17)
plt.close(fig)
