"""Locked P2-X2 plots from the compact release tables only."""
import csv
from collections import defaultdict
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

stem=Path(sys.argv[1])


def data(name):
    with Path(str(stem)+"_"+name+".csv").open(encoding="utf8") as f:
        return [v for v in csv.DictReader(f) if v["policy"]=="damage_gated"]


plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
    "pdf.fonttype":42,"font.size":11.5,"axes.spines.top":False,"axes.spines.right":False,
    "axes.linewidth":1.1,"axes.edgecolor":"#84909c","axes.labelcolor":"#243941",
    "xtick.color":"#405764","ytick.color":"#405764","text.color":"#193444"})
fig,axes=plt.subplots(2,2,figsize=(14.2,9.6))
fig.subplots_adjust(left=.075,right=.982,bottom=.08,top=.88,hspace=.42,wspace=.25)
a,b,c,d=axes.flat
for ax,title in zip(axes.flat,("A   Both boundaries: service and lower power",
      "B   Occlusions: still served since first recovery",
      "C   One-step response during recurrent failure",
      "D   First loss: 51 target observations"),strict=True):
    ax.set_title(title,loc="left",fontsize=14,fontweight="bold",pad=13)
    ax.grid(axis="y",color="#d9e2e5",lw=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=3)

recipes={"r":("R   Fixed, single","#42628e","--","s"),
         "rq":("R-Q   Fixed, multiple","#007f71","-","o"),
         "aq":("R-AQ   Adaptive, multiple","#ba512d","-","D"),
         "soft":("Soft-AQ   Soft selection","#83568f",":","^")}
series=data("CURVES")
for axis,field,limit,ticks,caption in ((a,"dual",84,[0,20,40,60,80],"Graph and seed pairs (out of 80)"),
                                         (b,"held",158,[0,40,80,120,158],"Event and seed pairs (out of 158)")):
    for tag,(name,color,style,symbol) in recipes.items():
        y=[int(r[field]) for r in series if r["action"]==tag and int(r["t"])]
        assert len(y)==15
        axis.plot(np.arange(1,16),y,color=color,lw=2.2,ls=style,marker=symbol,ms=5,
                  markerfacecolor=color if style=="-" else "white")
    axis.set(xlim=(.6,15.4),xticks=[1,3,5,7,9,11,13,15],ylim=(0,limit),yticks=ticks,
             xlabel="Adaptation step",ylabel=caption)
fig.legend(handles=[Line2D([],[],label=label,color=color,lw=2.4,ls=style,marker=symbol,
              mfc=color if style=="-" else "white") for label,color,style,symbol in recipes.values()],
              loc="upper center",bbox_to_anchor=(.53,.992),ncol=4,columnspacing=2,frameon=False)

ledger=[r for r in data("LEDGER") if r["phase"]=="relapse"]
rec=next(r for r in data("STATES") if r["side"]=="events" and r["phase"]=="relapse" and r["seed"]=="all")
assert len(ledger)==470
stack=["#247671","#ce6a3b","#98a8b9"]
for j,(label,key) in enumerate((("R","r"),("RQ","rq"),("X","a"),("XQ","xq"))):
    core=int(rec[key+"_ok"])
    new=sum(int(row[label+"_new"]) for row in ledger)
    missed=sum(int(row[label+"_remaining"]) for row in ledger)
    assert int(rec[key+"_target"])==core+new+missed
    for base,num,col in ((0,core,stack[0]),(core,new,stack[1]),(core+new,missed,stack[2])):
        c.bar(j,num,bottom=base,width=.57,color=col)
    c.text(j,core-24,str(core),ha="center",va="center",fontsize=12,color="white",fontweight="bold")
    c.text(j,core+new+missed+10,str(core+new+missed),ha="center",fontsize=11)
c.set(xticks=range(4),xticklabels=["R","R-Q","X","X-Q"],ylim=(0,533),yticks=[0,100,200,300,400,470],
      xlabel="Fixed half dose",ylabel="Graph steps (out of 470)")
c.legend(handles=[Patch(color=k,label=n) for k,n in zip(stack,("All served","New harm vs. H","Other deficit persists"))],
         loc="upper left",ncol=3,fontsize=10.2,handlelength=1.2,handletextpad=.5,columnspacing=1,frameon=False)

targets=defaultdict(dict)
for v in data("TARGET"):
    if int(v["lag"])<=3:
        targets[v["graph"],v["index"],v["seed"],v["pipe"]][-int(v["lag"])]=float(v["aq"])*100
        targets[v["graph"],v["index"],v["seed"],v["pipe"]][0]=float(v["final"])*100
x=np.arange(-3,1)
y=np.array([[z[i] for i in x] for z in targets.values()])
assert y.shape==(51,4)
low,mid,high=np.percentile(y,[25,50,75],axis=0)
d.axhline(0,color="#586879",ls="--",lw=1.2)
d.plot(x,y.T,color="#819da9",alpha=.25,lw=.9)
d.fill_between(x,low,high,color="#e8b299",alpha=.46)
d.plot(x,mid,color=recipes["aq"][1],lw=2.6,marker="o",ms=7)
for xi,yi in zip(x,mid,strict=True):
    d.annotate(f"{yi:.2f}%",(xi,yi),xytext=(0,10 if xi<0 else -17),textcoords="offset points",
               ha="center",color="#914024",fontweight="bold",bbox=dict(fc="white",ec="none",alpha=.9,pad=1))
d.set_yscale("symlog",linthresh=12,linscale=1.65)
d.set(xlim=(-3.18,.24),ylim=(-32,320),xticks=x,xticklabels=["-3","-2","-1","First loss"],
      ylabel="Flow margin (%, symmetric log scale)",xlabel="Relative step in the 38 lost trajectories")
d.set_yticks([-30,-10,-5,0,5,10,30,100,250],["-30","-10","-5","0","5","10","30","100","250"])
d.legend(handles=[Line2D([],[],color="#819da9",lw=1,label="Target"),
    Patch(color="#e8b299",alpha=.65,label="Middle 50%"),
    Line2D([],[],color=recipes["aq"][1],lw=2.3,label="Median")],
    loc="upper right",ncol=3,fontsize=10,handlelength=1.4,columnspacing=.9,frameon=False)
for ext in (".png",".pdf"):
    fig.savefig(str(stem)+"_FIG"+ext,dpi=245,facecolor="white",bbox_inches="tight",pad_inches=.14)
if len(sys.argv)>2:
    fig.savefig(sys.argv[2],dpi=100,bbox_inches="tight",pad_inches=.14)
plt.close(fig)
