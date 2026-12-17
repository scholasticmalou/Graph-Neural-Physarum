"""Plot X8 from the published tables; no use of simulation sources or weights."""
from pathlib import Path
import csv
import sys
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np


stem=Path(sys.argv[1])
def get(tag,**fields):
    with stem.with_name(stem.name+"_"+tag+".csv").open(encoding="utf8",newline="") as f:
        return [r for r in csv.DictReader(f) if all(r[k]==s for k,s in fields.items())]


green,orange,blue,ink,grey="#007961","#B04B22","#285C8D","#173645","#59717B"
neutral="#9DAFB9"
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
    "pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False,
    "axes.linewidth":.85,"axes.edgecolor":grey,"xtick.color":ink,"ytick.color":ink,
    "text.color":ink,"axes.labelcolor":ink,"axes.titlecolor":ink,"font.size":11.3})
fig,axes=plt.subplots(2,2,figsize=(14.25,9.45))
a,b,c,d=axes.flat
fig.subplots_adjust(left=.122,right=.98,bottom=.077,top=.935,wspace=.405,hspace=.51)
for ax,ttl in zip(axes.flat,("A    When to accept less","B    Same number of switches",
                       "C    The 75 missed cases with zero penalties","D    Which error changes the decision?")):
    ax.set_title(ttl,loc="left",fontsize=14.6,fontweight="bold",pad=15)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=6)
    ax.grid(axis="x",color="#DDE6EB",lw=.8)

report={(r["policy"],r["rule"]):r for r in get("RESULTS",scope="all",group="all")}
order=["Direct","Floor","State","Pair","Chord","B"]
lab=["Fixed drop","Floor only","State only","Action pair","Endpoint chord","Always half"]
loc=np.arange(len(order))[::-1]
net=[int(float(report["p",k]["net"])) for k in order]
bars=a.barh(loc,net,height=.58,color=[neutral,neutral,blue,green,blue,grey])
a.bar_label(bars,padding=4,fontweight="bold",fontsize=10.5)
a.set(xlim=(0,126),xticks=range(0,121,20),yticks=loc,yticklabels=lab,
      xlabel="Net losses averted vs. A  (1,753 decisions)")
a.axhline(.5,ls=":",lw=1,color=grey)
for i,k in enumerate(order[:-1]):
    a.text(121,loc[i],f'+{float(report["p",k]["pctA"]):.3f}%',ha="right",va="center",color=grey)
a.text(121,5.62,"Power vs. A",ha="right",va="center",color=grey,fontsize=10.4)
a.text(87,0,f'+{float(report["p","B"]["pctA"]):.3f}%',ha="center",va="center",color="white")
a.set_ylim(-.61,5.99)

def paired(ax,values,labels,legend,limit):
    loc=np.arange(len(labels))[::-1]
    for i,(name,col) in enumerate(zip(legend,(green,blue))):
        vals=values[i]
        bars=ax.barh(loc+.16-i*.32,vals,height=.273,color=col,label=name)
        annot=[f"{v:.1f}" if abs(v-round(v))>1.e-7 else str(round(v)) for v in vals]
        ax.bar_label(bars,labels=annot,padding=4,fontweight="bold",color=col,fontsize=10.4)
    ax.set(yticks=loc,yticklabels=labels,ylim=(-.52,len(labels)-.03),xlim=(0,limit))
    ax.legend(ncol=2,loc="upper left",frameon=False,fontsize=10.7,columnspacing=1.75,handlelength=1.4)

matched=["Random","StateRank","ChordRank","PairRank"]
paired(b,[[float(report[pol,k]["net"]) for k in matched] for pol in ("p","z")],
       ["Uniform draw","State rank","Chord rank","Pair rank"],["P states: 115","Neutral states: 96"],39)
b.set_xlabel("Net losses averted vs. A, fixed switch count")

subset=get("SPLIT_CASES",policy="p",zero_tie="True",**{"class":"Bonly"})
assert len(subset)==75
x=np.linspace(-2.7,7.3,900)
c.set_xscale("asinh",linear_width=2.)
c.fill_between(x,abs(x),7.45,color="#E3F1EC",zorder=0)
c.axhline(0,color=grey,lw=.85)
c.plot(x,abs(x),lw=.95,ls="--",color=green)
for name,col,txt,mark in (("est",orange,"Local check","o"),("true",green,"Archived equilibrium","^")):
    cx=100*np.array([float(r["c_"+name]) for r in subset])
    dx=100*np.array([float(r["d_"+name]) for r in subset])
    c.scatter(cx,dx,s=34,marker=mark,alpha=.85,edgecolors="white",linewidths=.45,color=col,label=txt)
c.text(-2.28,6.45,"Only B meets the target",fontsize=10.4,color=green,fontweight="bold")
c.set(xlim=(-2.7,32),ylim=(-1.95,7.45),xlabel="Common margin c (%)  ·  asinh scale",
      ylabel="Half-difference d (%)")
c.set_xticks([-2,0,2,4,8,16,30],["−2","0","2","4","8","16","30"])
c.tick_params(axis="x",which="minor",length=0)
c.legend(loc="upper right",frameon=False,fontsize=10.4,handletextpad=.25)
split={(r["policy"],r["mode"]):r for r in get("SPLIT",group="all")}
variants=["approx","contrast","level","both"]
paired(d,[[float(split[pol,k]["net"]) for k in variants] for pol in ("p","z")],
       ["Local check","True d only","True c only","True c and d"],["P states","Neutral states"],134)
d.set_xlabel("Net losses averted vs. A, retrospective substitutions")
for ext in ("png","pdf"):
    fig.savefig(stem.with_name(stem.name+"_FIG."+ext),dpi=300,bbox_inches="tight",pad_inches=.17)
if len(sys.argv)>2:
    fig.savefig(sys.argv[2],dpi=100,bbox_inches="tight",pad_inches=.16)
plt.close(fig)
