"""Render the four P2-G synthetic panels from the public tables, no model calls."""
from pathlib import Path
import csv
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

prefix=Path(sys.argv[1])
out=Path(sys.argv[2])


def rows(k):
    with Path(str(prefix)+"_"+k+".csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))


curves=rows("CURVES")
records=rows("ACUTE")
gates=rows("GATES")
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
    "font.size":11.5,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False,
    "axes.edgecolor":"#7a858e","axes.linewidth":1.15,"text.color":"#172d3c",
    "xtick.color":"#384c5d","ytick.color":"#384c5d","axes.labelcolor":"#283f50"})
ink="#2b4150"
main="#007c76"
fixed="#a9502b"
gray="#687486"
fig,axes=plt.subplots(2,2,figsize=(13.4,9.1))
fig.subplots_adjust(left=.085,right=.99,bottom=.084,top=.945,hspace=.45,wspace=.245)
a,b,c,d=axes.flat
for ax,title in zip(axes.flat,("A   Full graphs: win under both boundaries",
                              "B   Occlusions: all targets served",
                              "C   Lower gate values need not add material",
                              "D   One-step service at identical states"),strict=True):
    ax.set_title(title,loc="left",pad=12,fontsize=14,fontweight="bold")
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#e0e6ea",lw=.85)
    ax.tick_params(length=3.5)

def series(ax,field,den,ref):
    for label,col,marker,style in ((ref,ink,"D","-"),("damage_cond",fixed,"s","--"),
                                  ("damage_gated",main,"o","-")):
        z=[r for r in curves if r["arm"]==label and int(r["t"])>0]
        assert [int(r["t"]) for r in z]==list(range(1,16))
        y=[100*int(v[field])/den for v in z]
        ax.plot(range(1,16),y,marker=marker,ms=4.7,lw=2.1,color=col,label=label,
                ls=style,markerfacecolor="white" if style=="--" else col)
    ax.set(xlim=(.6,15.4),ylim=(0,104),xticks=[1,3,5,7,9,11,13,15],
           yticks=[0,25,50,75,100],xlabel="Adaptation step")
    ax.legend(loc="lower left" if ax is a else "upper left",frameon=True,fancybox=False,
              facecolor="white",edgecolor="none",framealpha=1,fontsize=10.2,ncol=3,
              borderaxespad=.3,columnspacing=.9,handlelength=2,handletextpad=.5)
series(a,"own",80,"joint")
series(b,"event",158,"damage")
a.set_ylabel("Both served and lower power (%)")
b.set_ylabel("Recovered at this step (%)")

points=[v for v in records if v["arm"]=="damage_gated"]
assert len(points)==1063
for s,col,mark in (("0","#385f9d","o"),("1","#ac4824","^")):
    xy=np.array([[100*float(v["g_diff"]),1.e4*float(v["fragile_mass"])] for v in points if v["seed"]==s])
    c.scatter(*xy.T,c=col,s=15,marker=mark,alpha=.48,edgecolor="none",label=f"Seed {s}",rasterized=False)
c.axvline(0,color=gray,ls="--",lw=1.1)
c.axhline(0,color=gray,ls="--",lw=1.1)
c.set(xlim=(-1.32,.32),ylim=(-2.15,.50),yticks=[-2,-1.5,-1,-.5,0],
      xlabel="Gate: vulnerable minus spare (percentage points)",
      ylabel="Vulnerable share vs. mean gate (bp)")
c.legend(loc="upper right",frameon=True,framealpha=1,facecolor="white",edgecolor="none",
         ncol=2,columnspacing=.9,handletextpad=.22,markerscale=1.55,fontsize=10.6)
c.text(-1.27,.26,"Lower gate, less material: 965 / 1,044",color=ink,fontsize=10.6,fontweight="bold")

labels=["acute","fresh","relapse","late"]
descriptions=["Before first\nrecovery","At first\nrecovery","After\nrelapse","Late, near\nlimit (D/N)"]
sub={r["subset"]:r for r in gates if r["arm"]=="damage_gated" and r["slice"]=="all"}
for i,(key,col,label) in enumerate((("native",main,"Edge gate"),("mean_served",gray,"Mean gate"),
                                    ("off_served",fixed,"Shared only"))):
    y=np.array([100*int(sub[k][key])/int(sub[k]["n"]) for k in labels])
    xx=np.arange(4)+(i-1)*.248
    d.bar(xx,y,width=.224,color=col,label=label)
    for x,value in zip(xx,y,strict=True):
        d.text(x,value+1.6,f"{value:.1f}",ha="center",fontsize=9.1,color=ink)
d.legend(frameon=False,ncol=3,fontsize=10.3,columnspacing=1,loc="upper left",borderaxespad=.2,
         handletextpad=.45,handlelength=1.4)
d.set(ylim=(0,120),xlim=(-.5,3.5),yticks=[0,25,50,75,100],ylabel="Served after the next action (%)")
d.set_xticks(range(4),[t+"\n"+f"n = {int(sub[k]['n']):,}" for t,k in zip(descriptions,labels,strict=True)])
d.tick_params(axis="x",labelsize=10.4,length=0,pad=8)
for suffix in (".pdf",".png"):
    fig.savefig(str(out)+suffix,dpi=240,facecolor="white",bbox_inches="tight",pad_inches=.12)
if len(sys.argv)>3:
    fig.savefig(sys.argv[3],dpi=100,bbox_inches="tight",pad_inches=.12)
plt.close(fig)
