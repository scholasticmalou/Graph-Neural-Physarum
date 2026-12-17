"""U15-C1 figure. All values are taken from the scored development ledger."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT/"archive/genfp_linear_metrics_20261216"
DEST = ROOT/"results/GENFP_U15_LINEAR_METRICS_2026-12-16"
INK, MUTED, GREEN, BLUE, ORANGE = "#14303B", "#48616D", "#007764", "#2558A3", "#A54522"


def read(name):
    with (DATA/f"{name}.csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def draw():
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei", "DejaVu Sans"],
                         "pdf.fonttype":42, "axes.unicode_minus":False, "font.size":11})
    fig = plt.figure(figsize=(14,8.5))
    def label(x,y,msg,size=11,color=INK,bold=False,align="left"):
        fig.text(x,y,msg,fontsize=size,color=color,ha=align,fontweight="bold" if bold else "normal")

    label(.05,.925,"线性网   |   同样都能交付，设计质量相差多少？",21,bold=True)
    label(.05,.876,"U15-C1     合成开发集，GenFP shared v1 两种子。横轴为含初态的负载平衡次数，允许保留已核验的最佳合格结构。",12,MUTED)
    label(.05,.797,"A    混合边界：相对 MD 的功率差",14,bold=True)
    label(.535,.797,"B    同图换功能：两种成功标准",14,bold=True)
    label(.05,.754,"每档 64 张底图，阴影为底图聚类的 95% 区间。越低越好。",10.5,MUTED)
    label(.535,.754,"64 张底图 × 两种保护设置 × 两种子，共 256 对。",10.5,MUTED)
    power = [r for r in read("paired") if r["control"]=="MD" and r["task"]=="L-power"
             and r["selection"]=="best"]
    ends = [r for r in read("functions") if r["method"]=="shared" and r["selection"]=="best"]
    cuts = sorted({int(r["budget"]) for r in power})
    left, right = [fig.add_axes([x,.435,.366,.253]) for x in (.088,.575)]
    for ax in (left,right):
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#D6E0E5",linewidth=.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED,length=0,pad=7)
        ax.set_xticks(cuts)
        ax.set_xlim(1.8,18.6)
    left.set_yticks(range(-30,1,10),[f"{n}%" for n in range(-30,1,10)])
    left.set_ylim(-32,1)
    for s,color in (("0.5",BLUE),("1.5",GREEN)):
        part = sorted([r for r in power if r["stratum"]=="M_"+s],key=lambda r:int(r["budget"]))
        vals,lo,hi = [[float(r[k]) for r in part] for k in ("cost","lo","hi")]
        left.fill_between(cuts,lo,hi,color=color,alpha=.1)
        left.plot(cuts,vals,"o-",color=color,lw=2.2,ms=5,label=f"材料指数 {s}")
        left.text(16.3,vals[-1],f"{vals[-1]:.2f}%",color=color,va="center",fontsize=10)
    right.set_ylim(-4,270)
    right.set_yticks([0,64,128,192,256])
    for k,name,color in (("joint","两端均优于初态",GREEN),("own","两端还各有优势",ORANGE)):
        counts = [sum(int(r[k]) for r in ends if int(r["budget"])==n) for n in cuts]
        right.plot(cuts,counts,"o-",color=color,lw=2.2,ms=5,label=name)
        right.text(16.4,counts[-1],str(counts[-1]),color=color,va="center",fontweight="bold")
    for ax in (left,right):
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.145),ncol=2,frameon=False)
    label(.05,.288,"C    中间权重：专门设计能否胜过两个端点方案？",13,bold=True)
    label(.05,.246,"按同一权重交叉评分，分母为三项设计均合格的配置。",10,MUTED)
    score = read("scores")
    for k,x in enumerate([.135,.248,.36,.47]):
        label(x,.193,["0.25","0.50","0.75","三档合计"][k],10,MUTED,align="center")
    for j,(method,color) in enumerate((("shared",GREEN),("MD",INK),("BT",INK))):
        label(.05,.151-.044*j,method,11,color,not j)
        sub = [r for r in score if r["budget"]=="16" and r["selection"]=="best" and
               r["method"]==method and int(r["mix_n"])]
        for i,w in enumerate(("0.25","0.5","0.75",None)):
            wins,n = (sum(int(r[col]) for r in sub if w is None or r["stratum"]==w)
                      for col in ("beats","mix_n"))
            label([.135,.248,.36,.47][i],.151-.044*j,f"{wins}/{n}",11,color,not j,"center")
    lost = [r for r in read("transitions") if r["method"].startswith("shared")
            and r["first"]=="True" and r["final"]=="False"]
    improved = sum(r["both_better"]=="True" for r in lost)
    label(.554,.288,"D    如何解读专长下降？",13,bold=True)
    label(.554,.212,f"{improved} / {len(lost)}",21,ORANGE,True)
    label(.554,.158,"从首步到末截点，不再各有优势的这些配对中，",11)
    label(.554,.112,"两个目标下交付的结构各自都比首步更好。",11)
    label(.554,.062,"专长用于分析功能适应，不替代真实交付质量。",10.5,MUTED)
    for ext in (".png",".pdf"):
        fig.savefig(str(DEST)+"_FIG"+ext,dpi=140)
    plt.close(fig)


if __name__=="__main__":
    draw()
