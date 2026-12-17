"""Synthetic P2-X: closed-loop speed and maintenance, then same-state target accounting."""
import csv
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

root=Path(sys.argv[1])
names={"f":"F  Original","s":"S  Shared only","h":"H  Uniform half",
       "r":"R  Local response","a":"X  Full response","b":"Opposite"}
colors={"f":"#ad4f2d","s":"#866698","h":"#335b90","r":"#008371","a":"#383e48","b":"#7a858d"}
styles={"f":"-","s":":","h":"--","r":"-","a":"-."}
markers={"f":"o","s":"v","h":"s","r":"o","a":"D"}


def table(k):
    with Path(str(root)+"_"+k+".csv").open(encoding="utf8") as f:
        return [r for r in csv.DictReader(f) if r["policy"]=="damage_gated"]


curves=table("CURVES")
scores=table("SCORES")
record=next(r for r in table("STATES") if r["group"]=="event" and r["phase"]=="relapse" and r["seed"]=="all")
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
    "pdf.fonttype":42,"font.size":11.5,"axes.spines.top":False,"axes.spines.right":False,
    "axes.linewidth":1.1,"axes.edgecolor":"#808996","axes.labelcolor":"#283944",
    "xtick.color":"#3f5563","ytick.color":"#3f5563","text.color":"#1e3441"})
fig,axes=plt.subplots(2,2,figsize=(14.4,9.4))
fig.subplots_adjust(left=.07,right=.985,bottom=.085,top=.885,hspace=.44,wspace=.25)
a,b,c,d=axes.flat
for ax,title in zip(axes.flat,("A   Both boundaries: all served and lower power",
        "B   Occlusion: all targets served at this step",
        "C   Keeping service after the first recovery",
        "D   Recurrent shortfalls: one-step response"),strict=True):
    ax.set_title(title,loc="left",fontsize=14,fontweight="bold",pad=12)
    ax.set_axisbelow(True)
    ax.grid(axis="y" if ax is not d else "x",color="#dce4e8",lw=.8)
    ax.tick_params(length=3)


def plot_curve(ax,field,limit,ticks,axis):
    ax.set(xlim=(.55,15.45),xticks=[1,3,5,7,9,11,13,15],ylim=(-.035*limit,1.05*limit),yticks=ticks,
           ylabel=axis,xlabel="Adaptation step")
    for op in "fshar":
        rows=[r for r in curves if r["action"]==op and r["t"]!="0"]
        assert len(rows)==15
        ax.plot(range(1,16),[int(r[field]) for r in rows],linestyle=styles[op],marker=markers[op],
              color=colors[op],lw=2.6 if op=="r" else 1.9,ms=5 if op=="r" else 4.5,
              markerfacecolor="white" if op in "sha" else colors[op],zorder=4 if op=="r" else 2)


plot_curve(a,"dual",80,[0,20,40,60,80],"Pairs passing (out of 80)")
plot_curve(b,"recovered",158,[0,40,80,120,158],"Recovered (out of 158)")
fig.legend(handles=[Line2D([],[],label=names[k],color=colors[k],lw=2.5,ls=styles[k],marker=markers[k],
         mfc="white" if k in "sha" else colors[k]) for k in "fshra"],loc="upper center",
         ncol=5,frameon=False,columnspacing=2.3,bbox_to_anchor=(.52,.995))
for j,k in enumerate("fshra"):
    rec=next(r for r in scores if r["split"]=="events" and r["action"]==k and r["seed"]=="all")
    ever,last,kept=[int(rec[field]) for field in ("ever","ok","held")]
    for off,h,col in ((-.253,ever,"#cfd9e1"),(0,last,"#667681"),(.253,kept,"#168171")):
        c.bar(j+off,h,.23,color=col)
        c.text(j+off,h+3,str(h),ha="center",fontsize=10)
c.set(xticks=range(5),xticklabels=list("FSHRX"),ylim=(0,174),yticks=[0,40,80,120,158],
      ylabel="Event and seed pairs (out of 158)",xlabel="Allocation rule")
c.legend(handles=[Patch(color=col,label=label) for col,label in
       (("#cfd9e1","Ever"),("#667681","At T15"),("#168171","Held from first recovery"))],
       loc="upper left",ncol=3,fontsize=10,frameon=False,handlelength=1.3,columnspacing=1.2)
labels=["F","S","H","R","X","Opposite"]
for j,k in enumerate("fshrab"):
    served,one=[int(record[k+suffix]) for suffix in ("_served","_target")]
    d.barh(j,served,.55,color=colors[k])
    d.barh(j,one-served,.55,left=served,color="#c6d3dc")
    d.text(one+6,j,f"{served} / {one}",fontsize=10.5,va="center")
d.set(ylim=(5.5,-1.3),yticks=range(6),yticklabels=labels,xlim=(0,523),xticks=[0,100,200,300,400,470],
      xlabel="Graph steps (out of 470)")
d.text(.018,.95,"All served / F's most vulnerable target served",ha="left",va="center",transform=d.transAxes,
       fontsize=11,fontweight="bold",color="#324957")
for suffix in (".png",".pdf"):
    fig.savefig(str(root)+"_FIG"+suffix,dpi=245,facecolor="white",bbox_inches="tight",pad_inches=.12)
if len(sys.argv)>2:
    fig.savefig(sys.argv[2],dpi=100,bbox_inches="tight",pad_inches=.12)
plt.close(fig)
