"""Rebuild the X10 figure only from the released tables."""
import csv
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

stem = "GENFP_MICRO_FIRST_SWAP_2026-12-15"
base, dest = map(Path, sys.argv[1:])
navy, teal, orange, gray, red = "#182B3F", "#007B74", "#B65117", "#4B6072", "#9B283B"
plt.rcParams.update({"font.family":"sans-serif", "font.sans-serif":["Arial","DejaVu Sans"],
                     "pdf.fonttype":42, "axes.spines.top":False, "axes.spines.right":False,
                     "axes.edgecolor":"#7A8B9A","xtick.color":gray,"ytick.color":gray,
                     "font.size":10.6, "axes.labelcolor":navy, "text.color":navy})


def read(name, **kw):
    with (base/(stem+"_"+name+".csv")).open(encoding="utf8", newline="") as fp:
        return [r for r in csv.DictReader(fp) if all(r[k]==str(v) for k,v in kw.items())]


def setup(ax,title):
    ax.set_title(title,loc="left",color=navy,fontweight="bold",fontsize=13,pad=12)
    ax.grid(axis="y",color="#DDE4E8",lw=.75)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=6)


def line(ax,x,y,i):
    ax.plot(x,y,marker=("o","s")[i],ls=("-","--")[i],lw=2,markersize=4.7,
            color=(teal,orange)[i],mec="white",mew=.55)


fig,((a,b),(c,d))=plt.subplots(2,2,figsize=(12.6,8.65))
fig.subplots_adjust(left=.074,right=.962,bottom=.085,top=.86,wspace=.26,hspace=.48)
fig.text(.074,.962,"One changed allocation, fourteen steps of feedback",fontsize=17,
         fontweight="bold",ha="left")
fig.legend([Line2D([],[],marker="o",color=teal,lw=2),Line2D([],[],marker="s",ls="--",color=orange,lw=2)],
           ["E-Soft throughout","O-Soft first, then E-Soft"],loc="upper left",
           bbox_to_anchor=(.066,.948),ncol=2,frameon=False)

setup(a,"A   Intact networks: wins in both boundary conditions")
setup(b,"B   Occlusions: uninterrupted service from step t")
t=np.arange(1,16)
cases=read("STEPS")
for i,arm in enumerate(("e","oe")):
    rows=[r for r in cases if r["arm"]==arm and r["panel"] in ("D","N") and int(r["t"])]
    side=lambda tag:np.array([int(r["win"]) for r in rows if r["panel"]==tag]).reshape(80,15)
    wins=(side("D")*side("N")).sum(0)
    line(a,t,wins,i)
    stable=[int(r["stable"]) for r in read("SUFFIX",group="all",arm=arm)]
    line(b,t,stable,i)
    a.text(1.25,wins[0]+(0,1.7)[i],str(wins[0]),color=(teal,orange)[i],fontweight="bold",va="center")
    a.text(15.34,wins[-1]+(1.65,-1.55)[i],str(wins[-1]),color=(teal,orange)[i],fontweight="bold",va="center")
    b.text(15.32,stable[-1]+(-4,4)[i],str(stable[-1]),color=(teal,orange)[i],fontweight="bold",va="center")
a.set(xlabel="Allocation step",ylabel="Joint wins / 80",ylim=(39,85),yticks=[40,50,60,70,80])
b.set(xlabel="Start of the required suffix, t",ylabel="Trajectories / 158",ylim=(0,128))
for ax in (a,b):
    ax.set(xlim=(.65,16.55),xticks=[1,3,5,7,9,11,13,15])
b.text(.06,.87,"Kept through steps 14 and 15: 100 vs. 93",transform=b.transAxes,fontsize=10,color=gray)

setup(c,"C   Retention depends on the event location")
setup(d,"D   Stronger segment, lower flow")
# This is the only same-graph pair with reversed hard retention, not a typical case.
pair,=read("LOCATION",held_flip=1)
for k,key in enumerate(("i","j")):
    ev=pair[key]
    offset=8*k
    for i,arm in enumerate(("e","oe")):
        margins=[float(r["margin"]) for r in cases if r["arm"]==arm and
                 r["split"]==pair["split"] and r["index"]==ev and r["seed"]==pair["seed"]
                 and int(r["t"])>=10]
        line(c,np.arange(6)+offset,margins,i)
    c.text(offset+2.5,.157,"Event "+ev,ha="center",fontsize=10.8,fontweight="bold")
c.axhline(0,color=red,lw=1.2)
c.axvline(6.5,color="#C0CDD2",lw=1)
c.axhspan(-.05,0,color="#FBEDF0",zorder=-4)
c.set(ylim=(-.05,.173),xticks=[0,2,4,5,8,10,12,13],xticklabels=[10,12,14,15]*2,
      xlabel="Allocation step on the same graph and seed",ylabel="Minimum normalized margin")
rr=read("EXITS",panel="event",arm="e")
g,q=[np.array([float(r[k]) for r in rr]) for k in ("conductance","drop")]
s=np.array([r["added_and_stronger"]=="1" for r in rr])
full=np.array([r["at_upper"]=="1" for r in rr])
for mask,color,mk,desc in [(s&~full,teal,"o","Added material"),(s&full,navy,"^","Added to proposal limit"),
                           (~s,"#889BA8","s","Other")]:
    d.scatter(100*(g[mask]-1),100*(q[mask]-1),s=39,color=color,edgecolor="white",linewidth=.45,
              marker=mk,label=desc+" ("+str(mask.sum())+")",zorder=3)
z=np.linspace(-8,17,200)
d.plot(z,100/(1+z/100)-100,ls="--",lw=1.2,color=gray)
d.axvline(0,color=gray,lw=.9)
d.text(2.9,2,"Unchanged flow",color=gray,fontsize=9.6)
d.text(.98,.93,"51 / 59 stronger",transform=d.transAxes,ha="right",color=teal,fontweight="bold")
d.set(xlabel="Segment conductance change (%)",ylabel="Pressure drop magnitude change (%)",
      xlim=(-8,17),ylim=(-37,10))
d.legend(loc="lower left",frameon=True,facecolor="white",edgecolor="none",framealpha=1.,
         borderpad=.3,fontsize=9.1,handletextpad=.25,labelspacing=.22)
for ext in ("png","pdf"):
    fig.savefig(dest/(stem+"_FIG."+ext),dpi=300,bbox_inches="tight",pad_inches=.2)
fig.savefig(dest/(stem+"_preview.png"),dpi=98,bbox_inches="tight",pad_inches=.2)
