"""Plot X5 from the released tables without loading any model."""
from pathlib import Path
import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


stem=Path(sys.argv[1])
def data(name):
    with stem.with_name(stem.name+"_"+name+".csv").open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


ink="#173647"
blue="#285D91"
purple="#764792"
green="#007965"
orange="#B24A28"
grey="#647982"
pale="#DAE2E6"
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
    "pdf.fonttype":42,"font.size":11.,"axes.spines.top":False,"axes.spines.right":False,
    "axes.edgecolor":grey,"axes.linewidth":.8,"axes.labelcolor":ink,"text.color":ink,
    "xtick.color":ink,"ytick.color":ink,"axes.titlecolor":ink})
fig,axes=plt.subplots(2,2,figsize=(14.4,9.1))
fig.subplots_adjust(left=.107,bottom=.097,right=.979,top=.94,wspace=.33,hspace=.46)
a,b,c,d=axes.flat
for ax,title in zip(axes.flat,["A    Opposite signs: frequency vs. influence",
      "B    At first recovery, which way helps?",
      "C    Does a shared update vary by state?",
      "D    Hindsight choice among 31 trajectories"],strict=True):
    ax.set_title(title,loc="left",fontweight="bold",fontsize=14,pad=15)
    ax.tick_params(length=3)
    ax.set_axisbelow(True)
    ax.grid(axis="y" if ax in (a,c) else "x",lw=.75,color="#DFE6E8")
x=np.arange(4)
actions={v["label"]:v for v in data("ACTIONS") if v["group"]=="all" and v["loss"]=="time"}
for dx,key,scale,col,name in ((-.18,"flip_pct",1.,blue,"Share of decisions"),(.18,"wrong_mass",100.,orange,
                  "Share of absolute gradient")):
    y=np.array([float(actions[k][key])*scale for k in ("h0","h1","sq0","sq1")])
    rect=a.bar(x+dx,y,.33,color=col,label=name)
    a.bar_label(rect,fmt="%.1f",color=col,fontsize=10.3,fontweight="bold",padding=3)
a.set(xticks=x,xticklabels=["H / 0","H / 1","Soft / 0","Soft / 1"],ylim=(0,71),
      ylabel="Share (%)",xlabel="Rule / seed   (7,560 decisions each)")
a.legend(loc="upper left",ncol=2,fontsize=10.1,frameon=False,handlelength=1.25,columnspacing=1.5)
ph={(v["group"],v["side"]):v for v in data("PHASE") if v["label"]=="pooled"}
selected=[ph[k,s] for k in ("first_safe","first_unstable") for s in ("D","N")]
for i,row in enumerate(selected):
    y=3-i-.22*(i>=2)
    offset=0
    for k,name,col in (("down","Less",orange),("tie","Keep",pale),("up","More",green)):
        w=100*int(row[k])/int(row["n"])
        b.barh(y,w,.62,left=offset,color=col,label=name if i==0 else None)
        if w>=13:
            b.text(offset+w/2,y,f'{w:.1f}%',ha="center",va="center",color="white",fontweight="bold")
        offset+=w
b.set(xlim=(0,100),ylim=(-.9,4.32),yticks=[3,2,.78,-.22],
      yticklabels=[f"{'Stable' if j<2 else 'Relapse'} {row['side']}  ({row['n']})" for j,row in enumerate(selected)],
      xlabel="Best realized acceptance shift by onset score (%)")
b.legend(loc="upper center",frameon=False,ncol=3,fontsize=10.5)
kernel={v["mode"]:v for v in data("KERNEL") if v["label"]=="all" and v["loss"]=="time"}
modes=["gradient","secant","unit","secant_unit"]
for dx,key,col,name in ((-.18,"same",purple,"All 120 shifts same sign"),(.18,"mixed_and_same",blue,
                        "Same sign despite mixed needs")):
    y=np.array([int(kernel[k][key]) for k in modes])
    bars=c.bar(x+dx,y,.335,color=col,label=name)
    for pos,val in zip(x+dx,y):
        c.text(pos,val-36,str(val),ha="center",va="center",color="white",fontsize=10.1,fontweight="bold")
c.axhline(768,color=grey,ls=":",lw=1.)
c.set(ylim=(0,930),yticks=[0,192,384,576,768],xticks=x,
      xticklabels=["Gradient","Secant","Unit norm\n gradient","Unit norm\n secant"],
      ylabel="Batches (of 768)",xlabel="Frozen last-layer perturbation")
c.legend(loc="upper center",ncol=2,frameon=False,fontsize=9.8,handlelength=1.1,columnspacing=1.)
ranks=data("RANK")
for i,(name,col) in enumerate([("local",grey),("secant",blue),("old",purple),("time",green)]):
    vals=[r for r in ranks if r["objective"]==name]
    total=sum(int(r["can"]) for r in vals)
    all0=sum(int(r["recover"]) for r in vals)
    d.barh(3-i,all0,.61,color=col)
    d.text(all0-1,3-i,f"{all0}/{total}",color="white",fontweight="bold",ha="right",va="center")
    if i==3:
        d.axvline(total,lw=1.2,ls="--",color=ink)
d.set(xlim=(0,44),yticks=[3,2,1,0],yticklabels=["Local slope","Secant","Old score","Onset score"],
      xlabel="Uninterrupted first recoveries selected (of 42)",ylim=(-.75,4.15))
d.text(.8,3.83,"42 of 452 relapses were repairable by one shift",fontsize=10.7,color=ink,
       bbox=dict(facecolor="white",pad=1,edgecolor="none"))
for ext in ("png","pdf"):
    fig.savefig(stem.with_name(stem.name+"_FIG."+ext),bbox_inches="tight",pad_inches=.14,dpi=310)
fig.savefig(stem.parent/"preview.png",dpi=105,bbox_inches="tight",pad_inches=.13)
plt.close(fig)
