"""Offline X4a summary. All panel values read from the released data tables."""
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

stem=Path(sys.argv[1])


def records(k):
    with stem.with_name(stem.name+"_"+k+".csv").open(encoding="utf8") as fp:
        return list(csv.DictReader(fp))


ink="#183643"
blue="#426196"
green="#007E6A"
red="#B64C2D"
purple="#81408C"
gray="#82929C"
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
     "pdf.fonttype":42,"font.size":11.4,"axes.spines.top":False,"axes.spines.right":False,
     "axes.linewidth":1.,"axes.edgecolor":gray,"axes.labelcolor":ink,
     "xtick.color":"#334E5A","ytick.color":"#334E5A","text.color":ink})
fig,axes=plt.subplots(2,2,figsize=(14.2,9.5))
fig.subplots_adjust(left=.138,right=.976,top=.93,bottom=.085,wspace=.26,hspace=.39)
a,b,c,d=axes.flat
for ax,title in zip(axes.flat,("A    Correct trajectory orderings",
                      "B    OOD event 19: same first recovery",
                      "C    Concentration of deficit gradients",
                      "D    Fixed flow: power savings per action"),strict=True):
    ax.set_title(title,loc="left",fontsize=14.3,fontweight="bold",pad=14)
    if ax is not a:
        ax.grid(axis="y",color="#DDE5E8",lw=.75)
        ax.set_axisbelow(True)
    ax.tick_params(length=3)
names={"old":"Original","max":"Suffix maximum","smooth_gate":"Smooth + discount",
       "limit":"Full withholding","exp_time":"Onset, warning scale","tol_time":"Onset, tolerance scale"}
rec={r["rule"]:r for r in records("SCORES")}
values=np.array([[int(rec[k][v]) for v in ("h40","sq64","good23")] for k in names])
den=np.array([40,64,23])
cmap=LinearSegmentedColormap.from_list("correct",["#F1F4F5","#ABDAD4","#00695F"])
a.imshow(values/den,cmap=cmap,vmin=0,vmax=1,aspect="auto",interpolation="nearest")
a.set_yticks(range(len(names)),names.values(),fontsize=10.8)
a.set_xticks(range(3),["H relapses","Soft relapses","Safe savings"])
a.xaxis.tick_top()
a.tick_params(length=0,pad=6)
a.spines[["left","bottom"]].set_visible(False)
for i in range(len(names)):
    for j,v in enumerate(values[i]):
        a.text(j,i,f"{v}/{den[j]}",ha="center",va="center",fontsize=12,
               weight="bold",color="white" if v/den[j]>.76 else ink)
for i in range(1,len(names)):
    a.axhline(i-.5,color="white",lw=5 if i==4 else 1.8)
for j in (.5,1.5):
    a.axvline(j,color="white",lw=1.9)
a.set_xlabel("Counts on archived pairs, not new recoveries",labelpad=10,fontsize=10.7)
case=records("CASE19")
for key,color,lab,marker in (("sq0",green,"Soft-0.5","o"),("sql",purple,"SoftQ-Learn","^")):
    sub=[v for v in case if v["arm"]==key and int(v["step"])>=6]
    b.plot([int(v["step"]) for v in sub],[float(v["margin"])*100 for v in sub],
           color=color,lw=2.25,marker=marker,ms=6,label=lab)
b.axhline(0,color="#3F5258",lw=1.1)
b.axvspan(12.7,13.3,ymax=.63,color=red,alpha=.08)
b.annotate("Lost at T13",xy=(13,-1.39),xytext=(10.5,-4.8),fontsize=11.2,color=red,
           arrowprops=dict(arrowstyle="->",color=red,lw=1.2))
b.set(xlim=(5.7,15.3),ylim=(-7,13),xticks=np.arange(6,16),xlabel="Adaptation step",
      ylabel="Worst relative flow margin (%)")
b.legend(loc="upper right",frameon=False,fontsize=10.5)
sens=records("CONCENTRATION")
pos=np.arange(1,len(sens)+1)*100/len(sens)
for k,lab,col,style in (("tol_time","Onset, tolerance scale",purple,"-"),
                         ("exp_time","Onset, warning scale",blue,"-."),
                         ("smooth_gate","Smooth + discount",green,"-"),
                         ("old","Original",gray,":")):
    yy=100*np.array([float(v[k]) for v in sens])
    c.plot(pos,yy,lw=2.2,label=lab,color=col,ls=style)
c.axvline(1,color=gray,lw=1.1,ls="--")
i=int(np.ceil(len(sens)/100))-1
y=100*float(sens[i]["tol_time"])
c.scatter(pos[i],y,c=purple,s=35,zorder=3)
c.annotate(f"Top 1%: {y:.1f}%",xy=(pos[i],y),xytext=(1.18,83.),color=purple,
           arrowprops=dict(arrowstyle="->",color=purple))
c.set(xscale="log",ylim=(0,104),xlim=(.02,110),ylabel="Cumulative absolute derivative (%)",
      xlabel="Largest positive-deficit sensitivities (%)")
c.set_xticks([.03,.1,1,10,100],["0.03","0.1","1","10","100"])
c.legend(loc="center left",bbox_to_anchor=(.003,.343),fontsize=9.8,frameon=True,edgecolor="none",
         framealpha=.92)
data=records("N")
true,raw,upper=[100*np.array([float(v[k]) for v in data]) for k in ("actual","raw","kept")]
d.axhline(0,color=gray,lw=1.)
d.axvline(0,color=gray,lw=1.)
d.plot([-1.4,11.5],[-1.4,11.5],ls="--",lw=1.,color="#243E4A")
legend=[]
for arr,col,label in ((raw,red,"Raw preview"),(upper,green,"Fixed-flow upper bound")):
    d.scatter(true,arr,s=6,c=col,alpha=.29,lw=0,rasterized=True)
    legend.append(Line2D([],[],lw=0,color=col,marker="o",ms=6,label=label))
d.set(xlim=(-1.4,11.5),ylim=(-13.8,11.8),xlabel="Actual saving (% of current power)",
      ylabel="Predicted saving (% of current power)")
d.legend(handles=legend,loc="upper left",fontsize=10.4,frameon=True,framealpha=1.,edgecolor="none")
for ext in ("png","pdf"):
    fig.savefig(stem.with_name(stem.name+"_FIG."+ext),bbox_inches="tight",pad_inches=.11,dpi=310)
fig.savefig(stem.parent/"preview.png",dpi=103,bbox_inches="tight",pad_inches=.11)
plt.close(fig)
