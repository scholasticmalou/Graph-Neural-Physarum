"""X7 figure from the published CSV tables only, with no access to saved models."""
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np


stem=Path(sys.argv[1])
def rows(tag,**kw):
    path=stem.with_name(stem.name+"_"+tag+".csv")
    with path.open(encoding="utf8",newline="") as fp:
        return [r for r in csv.DictReader(fp) if all(r[k]==v for k,v in kw.items())]


green,orange,blue,ink,muted="#00786B","#AF4926","#2C5F94","#153647","#57717E"
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
    "pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False,
    "axes.linewidth":.82,"axes.edgecolor":muted,"xtick.color":ink,"ytick.color":ink,
    "text.color":ink,"axes.labelcolor":ink,"axes.titlecolor":ink,"font.size":11})
fig,axes=plt.subplots(2,2,figsize=(14.6,9.6))
a,b,c,d=axes.flat
fig.subplots_adjust(left=.145,right=.983,bottom=.085,top=.93,wspace=.44,hspace=.49)
for ax,txt in zip(axes.flat,("A    Risk after first recovery",
                        "B    Does lower acceptance help?",
                        "C    What the learned score distinguishes",
                        "D    Same state, different decision"),strict=True):
    ax.set_title(txt,loc="left",fontsize=15,fontweight="bold",pad=17)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=6)

order=("h0","h1","sq0","sq1")
labels=("H 0","H 1","Soft 0","Soft 1")
risk=rows("PROBES",policy="z",panel="external",side="D",target="risk")
idx={(r["label"],r["model"]+"/"+r["feature"]):float(r["auc"]) for r in risk}
modules=("lin/physical","lin/edge2","lin/current","lin/p_encoded","lin/p_pooled","lin/p_feature","read/logit")
names=("Physical state","GNN layer 2","GRU state","Object encoding","Weighted pool","Final hidden","Learned score")
vals=np.array([[idx[tag,key] for tag in order] for key in modules])
cmap=LinearSegmentedColormap.from_list("status",["#B04B27","#F8E8E2","#F6F7F7","#B9E3D8","#006E62"])
a.imshow(vals,cmap=cmap,norm=TwoSlopeNorm(.5,vmin=.1,vmax=.9),aspect="auto",interpolation="nearest")
a.set_xticks(range(4),labels)
a.set_yticks(range(7),names)
for line in a.spines.values():
    line.set_visible(False)
for i in range(6):
    a.axhline(i+.5,color="white",lw=3 if i==2 else 1.2)
for i in range(3):
    a.axvline(i+.5,color="white",lw=1.8)
for (i,j),v in np.ndenumerate(vals):
    a.text(j,i,f"{v:.3f}",ha="center",va="center",fontsize=11.6,
           color="white" if v>.79 else ink,fontweight="bold")
a.set_xlabel("AUROC on neutral trajectories, by allocation rule and seed",labelpad=9)
b.grid(axis="x",lw=.8,color="#DFE6E8")
b.axvline(.5,ls=":",lw=1.6,color=muted,ymax=.83)
sub=("lin/current","lin/p_encoded","lin/p_pooled","lin/p_feature","read/logit")
for task,dy,label,col,marker in (("reduce",.14,"All 268",green,"o"),("fragile_reduce",-.14,"137 later relapses",orange,"s")):
    ab={r["probe"]:r for r in rows("BOOT",policy="z",arm="both",target=task)}
    mean,lo,hi=np.array([[float(ab[name][v]) for v in ("mean","lo","hi")] for name in sub]).T
    y=np.arange(4,-1,-1)+dy
    b.errorbar(mean,y,xerr=[mean-lo,hi-mean],fmt=marker,color=col,ms=5.8,
               elinewidth=1.5,capsize=3,label=label)
b.set(xlim=(.265,.805),ylim=(-.62,5.28),yticks=range(4,-1,-1),yticklabels=names[2:],
      xticks=np.arange(.3,.81,.1),xlabel="Mean AUROC for 0.49 vs. 0.50 / 0.51, graph bootstrap 95% CI")
b.legend(loc="upper center",ncol=2,frameon=False,columnspacing=1.5,handletextpad=.25)

early={r["label"]:float(r["auc"]) for r in rows("PROBES",policy="p",side="D",panel="external",
                                                     target="risk",feature="logit",model="read")}
late={r["label"]:float(r["auc"]) for r in rows("IMMEDIATE",policy="p",task="loss",field="theta")}
c.axvline(.5,ls=":",lw=1.6,color=muted,ymax=.80)
c.grid(axis="x",lw=.8,color="#DFE6E8")
for i,k in enumerate(order):
    c.plot([early[k],late[k]],[3-i]*2,lw=2.4,color="#D9E5E7",zorder=1)
    for bank,tag,col,marker,offset,anchor in ((early,"Later relapse at entry",blue,"s",-.014,"right"),
                                         (late,"Next-step loss",green,"o",.014,"left")):
        c.scatter(bank[k],3-i,s=50,marker=marker,color=col,label=tag if i==0 else None,zorder=2)
        c.text(bank[k]+offset,3-i,f"{bank[k]:.3f}",va="center",ha=anchor,color=col,fontsize=10.2,
               fontweight="bold",bbox=dict(facecolor="white",edgecolor="none",pad=.6))
c.set(xlim=(.395,1.01),ylim=(-.52,4.08),yticks=range(3,-1,-1),yticklabels=labels,
      xticks=np.arange(.4,1.01,.1),xlabel="AUROC of lower acceptance on the trained policy's own states")
c.legend(loc="upper center",ncol=2,frameon=False,columnspacing=1.,handletextpad=.4)
case=rows("DECISIONS",policy="p")
keys=("s","other","f")
avoid=[sum(int(r["actual"])>0 and r[k]=="0" for r in case) for k in keys]
harm=[sum(r["actual"]=="0" and int(r[k])>0 for r in case) for k in keys]
assert len(case)==1753 and sum(int(r["actual"])>0 for r in case)==229
for shift,vals,col,label in ((.15,avoid,green,"Loss averted / 229"),(-.15,harm,orange,"New loss / 1,524")):
    points=d.barh(np.array([2,1,0])+shift,vals,height=.28,color=col,label=label)
    d.bar_label(points,fontsize=11,padding=4,color=col,fontweight="bold")
d.set(xlim=(0,300),ylim=(-.55,2.87),yticks=[2,1,0],yticklabels=["Shared s","Half","Full f"],
      xlabel="One-step outcomes on 1,753 decisions of the trained policy")
d.grid(axis="x",lw=.8,color="#DFE6E8")
d.legend(loc="upper center",ncol=2,frameon=False,columnspacing=1.,handlelength=1.25)
for ext in ("png","pdf"):
    fig.savefig(stem.with_name(stem.name+"_FIG."+ext),dpi=300,bbox_inches="tight",pad_inches=.16)
if len(sys.argv)>2:
    fig.savefig(sys.argv[2],dpi=100,bbox_inches="tight",pad_inches=.15)
plt.close(fig)
