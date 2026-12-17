"""Plot X6 from released tables, without model access."""
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np


stem=Path(sys.argv[1])
def rows(tag):
    with stem.with_name(stem.name+"_"+tag+".csv").open(encoding="utf8",newline="") as fp:
        return list(csv.DictReader(fp))


green,orange="#007761","#B74F2E"
blue,ink="#285D90","#173646"
grey="#667B84"
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
   "font.size":11.0,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False,
   "axes.linewidth":.82,"axes.edgecolor":grey,"xtick.color":ink,"ytick.color":ink,"text.color":ink,
   "axes.labelcolor":ink,"axes.titlecolor":ink})
fig,axes=plt.subplots(2,2,figsize=(14.65,9.7))
fig.subplots_adjust(left=.132,right=.984,top=.93,bottom=.078,wspace=.36,hspace=.48)
a,b,c,d=axes.flat
for ax,txt in zip(axes.flat,("A    First recovery: desired signs of D",
             "B    Pooled separation from constant shifts",
             "C    Full rollout: net sustained recoveries",
             "D    D alone: change in sustained recovery"),strict=True):
    ax.set_title(txt,loc="left",fontsize=14,fontweight="bold",pad=13)
    ax.set_axisbelow(True)

tags=[(arm,fold,kind) for arm in ("h","sq") for kind in ("gradient","secant") for fold in ("A","B")]
labs=[("H" if x=="h" else "Soft")+" / "+("grad" if z=="gradient" else "secant")+" / "+y
      for x,y,z in tags]
tab={(r["arm"],r["fold"],r["rule"],r["mode"]):r for r in rows("VERDICT")}
share=LinearSegmentedColormap.from_list("signed",["#A33F20","#F6E2D9","#F1F4F5","#D2EEE7","#006A5B"])
def matrix(ax,values,labels,columns,bound):
    ax.imshow(values,cmap=share,vmin=-bound,vmax=bound,aspect="auto",interpolation="nearest")
    ax.set_xticks(range(len(columns)),columns)
    ax.set_yticks(range(8),labs,fontsize=10)
    ax.tick_params(axis="both",length=0,pad=6)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for i,line in enumerate(labels):
        for j,text in enumerate(line):
            ax.text(j,i,text,ha="center",va="center",color="white" if abs(values[i,j])>.69*bound else ink,
                    fontsize=11.5,fontweight="bold")
    for i in range(7):
        ax.axhline(i+.5,lw=3.5 if i==3 else 1.,color="white")
    for j in range(len(columns)-1):
        ax.axvline(j+.5,lw=2.,color="white")

r=[tab[k+("D",)] for k in tags]
rate=np.array([[float(x["up"])/int(x["stable"]),float(x["down"])/int(x["fragile"])] for x in r])
labels=[[v["up"]+"/"+v["stable"], v["down"]+"/"+v["fragile"]] for v in r]
matrix(a,rate-.5,labels,["Stable: increase","Relapse: decrease"],.50)
a.set_xlabel("Pooled counts across both seeds",labelpad=8)
delta=np.array([[int(tab[k+(m,)]["net"]) for m in ("C","D","S","D_eq")] for k in tags])
matrix(c,delta,[[f"{s:+d}" if s else "0" for s in v] for v in delta],
       ["C","D","C + D","D, matched"],5)
c.set_xlabel("Change vs. neutral policy (out of 158)",labelpad=8)
alt={r["seed"]:r for r in rows("LANDMARK") if r["group"]=="B/secant" and r["arm"]=="sq"
     and r["contrast"]=="C-E0"}
b.grid(axis="y",lw=.7,color="#DFE6E8")
b.axhline(0,lw=1,color=grey)
for dx,name,field,color in ((-.18,"Stable","plus",green),(.18,"Relapse","minus",orange)):
    y=[100*float(alt[i][field]) for i in ("0","1","both")]
    bars=b.bar(np.arange(3)+dx,y,.33,color=color,label=name)
    b.bar_label(bars,labels=[f"{v:+.2f}" for v in y],fontsize=10.5,padding=3,color=color,fontweight="bold")
b.set(xticks=[0,1,2],xticklabels=["Seed 0","Seed 1","Pooled"],ylim=(-1.17,1.36),
      ylabel="Mean acceptance shift (pp)",xlabel="Soft / secant / B, common term only")
b.legend(frameon=False,loc="upper right",ncol=2,fontsize=10.4)
b.axvline(1.5,ymax=.88,ls=":",lw=1.1,color=grey)
d.grid(axis="x",lw=.7,color="#DFE6E8")
d.axvline(0,ymax=.89,lw=1.35,color=ink)
metrics={(q["arm"],q["target"]):q for q in rows("DELTA") if q["control"]=="E0"}
for part,shift,col,mark,label in (("full",.13,blue,"o","From start"),("landmark",-.13,orange,"s","From first recovery")):
    field=part+"_held_pp"
    stats=np.array([[float(metrics[x,y+"/"+z+"/D"][field+v]) for v in ("","_lo","_hi")] for x,y,z in tags])
    est,lo,hi=stats.T
    d.errorbar(est,np.arange(7,-1,-1)+shift,xerr=[est-lo,hi-est],color=col,fmt=mark,
               capsize=3,ms=5.5,elinewidth=1.4,label=label)
d.set(yticks=list(range(7,-1,-1)),yticklabels=labs,ylim=(-.55,8.5),
      xlabel="Change vs. neutral policy (pp), 95% graph bootstrap")
d.tick_params(axis="y",labelsize=10,length=0,pad=5)
d.legend(loc="upper left",frameon=False,ncol=2,fontsize=10.,handletextpad=.3)
for ext in ("png","pdf"):
    fig.savefig(stem.with_name(stem.name+"_FIG."+ext),dpi=310,bbox_inches="tight",pad_inches=.15)
fig.savefig(stem.parent/"preview.png",dpi=98,bbox_inches="tight",pad_inches=.14)
plt.close(fig)
