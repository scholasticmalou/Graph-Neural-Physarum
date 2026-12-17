"""X9 research figures, generated exclusively from the released tables."""
import csv
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt


root=Path(sys.argv[1])
out=Path(sys.argv[2])
coord="GENFP_MICRO_COORDINATION_2026-12-15"
past="GENFP_MICRO_FEEDBACK_2026-12-15"
def rows(name,stem=coord,**kw):
    with (root/(stem+"_"+name+".csv")).open(encoding="utf8",newline="") as fp:
        return [r for r in csv.DictReader(fp) if all(r[k]==str(v) for k,v in kw.items())]


green,orange,blue,ink,grey="#007961","#AF4D27","#285C8D","#173645","#57717E"
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
   "font.size":11.1,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False,
   "axes.linewidth":.82,"axes.edgecolor":grey,"xtick.color":ink,"ytick.color":ink,
   "text.color":ink,"axes.labelcolor":ink,"axes.titlecolor":ink})

def save(fig,tag):
    for ext in ("png","pdf"):
        fig.savefig(root/(tag+"_FIG."+ext),dpi=300,bbox_inches="tight",pad_inches=.16)
    fig.savefig(out/(tag+"_preview.png"),dpi=99,bbox_inches="tight",pad_inches=.15)
    plt.close(fig)


def label(ax,title):
    ax.tick_params(length=0,pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="x",linewidth=.78,color="#DFE7EA")
    ax.set_title(title,loc="left",fontweight="bold",fontsize=14.3,pad=15)


def frozen():
    fig,(a,b)=plt.subplots(1,2,figsize=(14,4.8))
    fig.subplots_adjust(left=.14,right=.985,top=.9,bottom=.155,wspace=.19)
    label(a,"A    One-step losses averted, net")
    label(b,"B    Common margin error on missed cases")
    tab={(r["policy"],r["rule"]):r for r in rows("METRICS",past,group="all",part="all")}
    keys=["flip","pair","mean","roll","err"]
    names=["Reversed sign","No feedback","Graph mean","Wrong target","Same target"]
    for ax,col,mx,description in ((a,"net",94,"Net losses averted vs. the learned action"),
                (b,"mae_zero",.126,"Mean absolute error in normalized margin")):
        for i,(p,t,c) in enumerate((("p","Learned history",green),("z","Neutral history",blue))):
            z=[float(tab[p,k][col]) for k in keys]
            pts=ax.barh(np.arange(4,-1,-1)+.16-i*.32,z,.27,label=t,color=c)
            lab=[str(int(x)) if col=="net" else f"{x:.3f}" for x in z]
            ax.bar_label(pts,labels=lab,padding=4,color=c,fontsize=10.4,fontweight="bold")
        ax.set(yticks=np.arange(4,-1,-1),yticklabels=names if ax==a else [],ylim=(-.52,5.15),xlim=(0,mx),
               xlabel=description)
        ax.legend(loc="upper left",frameon=False,ncol=2,handlelength=1.3,columnspacing=1.3,fontsize=10.6)
    save(fig,past)


def learned():
    fig,axes=plt.subplots(2,2,figsize=(14.25,9.6))
    a,b,c,d=axes.flat
    fig.subplots_adjust(left=.126,right=.977,top=.936,bottom=.079,wspace=.40,hspace=.50)
    for ax,title in zip(axes.flat,("A    Intact: joint wins under both boundaries",
                   "B    Persistent occlusion: service",
                   "C    Same state, different reason to accept",
                   "D    Intact: first action at fixed pressure")):
        label(ax,title)
    modes=("old_sq","loss_sq","err_sq","gru_sq")
    names=("Old loss","Buffer loss","+ Error","+ Error & GRU")
    order=np.arange(3,-1,-1)
    source={r["arm"]:r for r in rows("VERDICT")}
    for ax,field,limit,axis in ((a,("T1","T15"),91,"Both feasible and lower power, out of 80"),
                              (b,("end","hold"),132,"Delivered / held from first recovery, out of 158")):
        for k,tag in enumerate(field):
            color=(blue,green)[k]
            desc={"T1":"First action","T15":"Final","end":"Final","hold":"Sustained"}[tag]
            vals=[int(source[m][tag]) for m in modes]
            y=order+.17-k*.34
            bar=ax.barh(y,vals,.268,color=color,label=desc)
            cut={"T1":75,"T15":75,"end":108,"hold":68}[tag]
            ax.vlines([cut]*4,y-.166,y+.166,color=ink,lw=2.1,zorder=4)
            for val,height in zip(vals,y):
                pos=cut if 0<cut-val<.055*limit else val
                ax.text(pos+.012*limit,height,str(val),va="center",fontweight="bold",color=color,
                        fontsize=10.5,bbox=dict(facecolor="white",edgecolor="none",pad=.23))
        ax.set(yticks=order,yticklabels=names,xlim=(0,limit),ylim=(-.55,4.13),xlabel=axis)
        ax.legend(loc="upper left",ncol=2,frameon=False,fontsize=10.3,handlelength=1.3,columnspacing=1.25)
    scores={(r["arm"],r["group"]):float(r["dose"]) for r in rows("SIGNAL",policy="p",seed="all")}
    c.axvline(.5,color=grey,linestyle=":",lw=1.25,ymax=.825)
    for i,m in enumerate(modes):
        safe,harm=scores[m,"safe"],scores[m,"protect"]
        c.plot([harm,safe],[3-i]*2,color="#C6D3DB",lw=2.5,zorder=1)
        for loc,sym,col,name,align,off in ((harm,"s",orange,"Only B safe (67)","right",-.015),
                                         (safe,"o",blue,"Both safe (823)","left",.015)):
            c.scatter(loc,3-i,color=col,marker=sym,s=48,zorder=2,label=name if i==0 else None)
            c.text(loc+off,3-i,f"{loc:.3f}",ha=align,va="center",color=col,fontweight="bold",fontsize=10.,
                   bbox=dict(facecolor="white",pad=.5,edgecolor="none"))
    c.set(ylim=(-.45,4.18),xlim=(.315,1.035),yticks=order,yticklabels=names,xlabel="Mean acceptance on identical archived decisions")
    c.legend(loc="upper left",frameon=False,ncol=2,fontsize=10.5,handlelength=1.25)
    cases=rows("FIRST_CASES",arm="err_sq",side="D")
    d.axhline(0,color=ink,lw=1.,linestyle="--")
    d.grid(axis="y",color="#DFE7EA",lw=.8)
    for name,marker,col in (("0","o",blue),("1","^",green)):
        items=[r for r in cases if r["seed"]==name]
        d.scatter([float(r["old_pct"]) for r in items],[float(r["pct"]) for r in items],
                  s=36,alpha=.88,marker=marker,color=col,label="Seed "+name,edgecolor="white",linewidths=.38)
    d.set(xlim=(-4.75,0),ylim=(-3.65,3.5),xlabel="Power change with old loss (%)",ylabel="Power change with buffer + error (%)")
    d.legend(loc="upper left",frameon=False,ncol=2,fontsize=10.5,handletextpad=.3)
    d.text(-.11,3.02,"37 / 80 above zero",ha="right",va="center",fontsize=10.6,color=orange,fontweight="bold")
    save(fig,coord)


if __name__=="__main__":
    frozen()
    learned()
