"""C1R. Plot paired signed power differences; no optimizer or data selection."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from experiments.baselines.plot_linear import ROOT, INK, MUTED, GREEN, BLUE, ORANGE

DATA = ROOT/"archive/genfp_linear_stress_20261216"
DEST = ROOT/"results/GENFP_U15_LINEAR_STRESS_2026-12-16_FIG"


def read(name, **where):
    with (DATA/(name+".csv")).open(encoding="utf8") as f:
        return [r for r in csv.DictReader(f) if all(r[k]==v for k,v in where.items())]


def draw():
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","DejaVu Sans"],
                         "pdf.fonttype":42, "axes.unicode_minus":False, "font.size":11})
    fig = plt.figure(figsize=(14,8.8))
    def label(x,y,s,sz=11,color=INK,bold=False):
        fig.text(x,y,s,fontsize=sz,color=color,fontweight="bold" if bold else "normal")
    def axes(x,y,w,h):
        ax = fig.add_axes([x,y,w,h])
        ax.spines[:].set_visible(False)
        ax.grid(axis="y",color="#D8E3E6",lw=.7)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED,length=0,pad=6)
        return ax
    label(.05,.93,"真实拓扑压力测试   |   换成集中负荷后，降耗优势还剩多少？",20,bold=True)
    label(.05,.88,"U15-C1R    GenFP shared v1 对 MD 的输运代价差，负值更好。按已核验的最佳结构计，横轴包括初态。",12,MUTED)
    data = read("paired",family="SNDlib",selection="best",method="shared",vs="MD",task="power")
    label(.05,.815,"A    同一批通信拓扑，两种负荷与边界",14,bold=True)
    label(.05,.772,"26 份 SNDlib 输入按 25 个拓扑等权，两种子先在图内合并。阴影是按拓扑配对重采样的 95% 区间。",10.5,MUTED)
    for left,gamma in [(.098,"0.5"),(.572,"1.5")]:
        ax = axes(left,.465,.345,.24)
        ax.set_title(f"材料指数 {gamma}",loc="left",color=INK,fontsize=11.5,pad=10)
        ax.set_xlim(1.9,19)
        ax.set_ylim(-29,19)
        ax.set_xticks([2,4,6,8,11,16])
        ax.yaxis.set_major_formatter(PercentFormatter(100,0))
        ax.axhline(0,color=MUTED,lw=1)
        for panel,name,color in [("mixed","受控混合边界",GREEN),("peak","最大单笔需求",ORANGE)]:
            rows = sorted([r for r in data if r["panel"]==panel and r["gamma"]==gamma],
                          key=lambda r:int(r["budget"]))
            x,y,lo,hi = [[float(r[k]) for r in rows] for k in ("budget","delta","lo","hi")]
            ax.fill_between(x,lo,hi,color=color,alpha=.115)
            ax.plot(x,y,"o-",color=color,label=name,lw=2,ms=5)
            ax.text(16.35,y[-1],f"{y[-1]:+.2f}%",color=color,va="center",fontsize=10,
                    bbox=dict(facecolor="white",edgecolor="none",pad=1.))
        ax.legend(loc="upper center",bbox_to_anchor=(.44,-.136),ncol=2,frameon=False,fontsize=10)
    label(.05,.329,"B    电网基准给定注入：逐例看种子差异",13,bold=True)
    label(.548,.329,"C    通信网首步：等搬量后再看方向",13,bold=True)
    ax = axes(.096,.133,.346,.145)
    ax.axhline(0,color=MUTED,lw=1)
    ax.set_ylim(-16,10)
    ax.set_yticks([-15,-10,-5,0,5,10])
    ax.yaxis.set_major_formatter(PercentFormatter(100,0))
    cases = ["case14","case30","case57","case118"]
    for j,(gamma,color) in enumerate([("0.5",BLUE),("1.5",ORANGE)]):
        for i,case in enumerate(cases):
            ys = [float(r["best_md"]) for r in read("cases",graph="MATPOWER:"+case,panel="grid",gamma=gamma)]
            pos = i+(j-.5)*.21
            ax.plot([pos,pos],ys,"-",color=color,lw=1.8)
            ax.scatter([pos],[ys[0]],color=color,s=38)
            ax.scatter([pos],[ys[1]],facecolors="white",edgecolors=color,linewidth=1.8,s=37)
    ax.set_xlim(-.6,3.6)
    ax.set_xticks(range(4),cases)
    label(.054,.055,"指数 0.5",10.2,BLUE,True)
    label(.121,.055,"指数 1.5",10.2,ORANGE,True)
    label(.2,.055,"实心：种子 0      空心：种子 1",10.2,MUTED)
    for x,s in zip([.548,.68,.765,.866],["工况","指数","原幅","等搬量"]):
        label(x,.275,s,10.5,MUTED,True)
    for i,(panel,name,gamma) in enumerate([("mixed","混合","0.5"),("mixed","混合","1.5"),
                                           ("peak","最大单笔","0.5"),("peak","最大单笔","1.5")]):
        a, = [r for r in data if r["panel"]==panel and r["gamma"]==gamma and r["budget"]=="2"]
        b, = read("first",family="SNDlib",ref="MD",panel=panel,gamma=gamma)
        y = .234-.041*i
        label(.548,y,name)
        label(.68,y,gamma)
        for x,row in [(.765,a),(.866,b)]:
            v = float(row["delta"])
            label(x,y,f"{v:+.2f}%",11,GREEN if v<0 else ORANGE,True)
    label(.548,.055,"等搬量只核验首步，候选不返回策略。",10.2,MUTED)
    for ext in (".png",".pdf"):
        fig.savefig(str(DEST)+ext,dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    draw()
