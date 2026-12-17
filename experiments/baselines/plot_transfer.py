"""U17 one-page comparison. Inputs are verified ledgers from report_transfer."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.baselines.plot_linear import INK, MUTED, GREEN, BLUE, ORANGE

ROOT = Path(__file__).resolve().parents[2]
IN = ROOT / "archive/genfp_external_transfer_20261216"
OUT = ROOT / "results/GENFP_U17_EXTERNAL_2026-12-16_FIG"


def read(name):
    with (IN / (name+".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def draw():
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","DejaVu Sans"],
                         "pdf.fonttype":42,"font.size":10.5,"axes.unicode_minus":False})
    fig = plt.figure(figsize=(14.4,9.6))
    def label(x,y,s,size=11,c=INK,bold=False):
        fig.text(x,y,s,fontsize=size,color=c,fontweight="bold" if bold else "normal")
    def panel(x,y):
        ax = fig.add_axes([x,y,.372,.223])
        ax.spines[:].set_visible(False)
        ax.grid(axis="y",color="#D6E0E5",linewidth=.7)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED,length=0,pad=6)
        return ax

    label(.052,.935,"外部方法来做我们的题，GenFP 去做对方的题",21,bold=True)
    label(.052,.894,"U17    |    上排为合成开发集，允许保留已核验的最佳合格结构。下排为原生输运问题，均给 16 次平衡，含初态。",12,MUTED)
    label(.052,.826,"A    混合边界功率：前期和后期谁更低？",14,bold=True)
    label(.54,.826,"B    导热辐射：恢复初始超温的读数",14,bold=True)
    label(.052,.787,"GenFP 相对一次预测的功率差，负值更好。每档 64 图 × 2 种子。",10.5,MUTED)
    label(.54,.787,"129 个超温条件 × 2 种子。前六列对齐负载，最后一列对齐总上限。",10.5,MUTED)
    a,b = panel(.097,.528),panel(.58,.528)
    table = [r for r in read("summary") if r["seed"]=="both" and r["rule"]=="best"]
    cuts = ["2","4","6","8","11","16"]
    x = list(map(int,cuts))
    a.axhline(0,color=INK,lw=1)
    for g,c in (("0.5",BLUE),("1.5",GREEN)):
        block = {r["cut"]:r for r in table if r["task"]=="L-power" and r["stratum"]=="M_"+g}
        val,lo,hi = ([float(block[k][f]) for k in cuts] for f in ("shared_delta","lo","hi"))
        a.plot(x,val,"o-",lw=2.2,ms=5,color=c,label=f"指数 {g}")
        a.fill_between(x,lo,hi,color=c,alpha=.1)
        a.text(16.35,val[-1]+(1.6 if g=="1.5" else -1.6),f"{val[-1]:.1f}%",color=c,va="center")
    a.set(xticks=x,xlim=(1.7,19.4),ylim=(-30,51))
    a.set_yticks([-20,0,20,40],["-20%","0%","20%","40%"])
    a.legend(frameon=False,ncol=2,loc="upper right")
    h = [r for r in read("heat_cohorts") if r["initial"]=="False" and r["rule"]=="best"]
    for key,name,c in (("shared_only","GenFP",GREEN),("external_only","FSNet 图适配",ORANGE)):
        counts = [sum(int(r["joint"])+int(r[key]) for r in h if r["cut"]==k) for k in cuts+["full"]]
        b.plot(range(6),counts[:6],"o-",lw=2.2,color=c,ms=5,label=name)
        b.plot([5,6],counts[5:],"o--",lw=1.4,color=c,ms=5)
        b.text(6.17,counts[-1],str(counts[-1]),va="center",color=c,fontweight="bold")
    b.set(xlim=(-.18,6.85),ylim=(-8,248),yticks=[0,50,100,150,200])
    b.set_xticks(range(7),cuts+["总 31"])
    b.legend(frameon=False,loc="upper left",ncol=2)
    label(.052,.446,"C    原题：169 节点格网的归一耗散",14,bold=True)
    label(.54,.446,"D    指数 1：GenFP 距最优解还差在哪里？",14,bold=True)
    label(.052,.41,"耗散 / 均匀导通耗散，越低越好。8 个随机起点，GenFP 取两种子均值。",10.5,MUTED)
    label(.54,.41,"相对最优的对数差距拆为材料与路径两项。柱顶为总耗散倍数的几何均值。",10.5,MUTED)
    c,d = panel(.097,.15),panel(.58,.15)
    rows = [r for r in read("decomposition") if int(r["start"])]
    for model,offset,col,name in [(True,-.18,GREEN,"GenFP"),(False,.18,BLUE,"Bohn / Magnasco")]:
        part = [r for r in rows if r["n"]=="169" and (r["solver"]!="BM")==model]
        z = [np.mean([float(r["best_ratio"]) for r in part if float(r["gamma"])==g]) for g in (.5,1,2)]
        bars = c.bar(np.arange(3)+offset,z,.34,color=col,label=name)
        c.bar_label(bars,fmt="%.3f",color=col,padding=4)
    c.set(ylim=(0,.67),yticks=[0,.2,.4,.6])
    c.set_xticks(range(3),["指数 0.5","指数 1","指数 2"])
    c.legend(loc="upper left",frameon=False)
    v = [r for r in rows if r["solver"]!="BM" and float(r["gamma"])==1]
    def log_gap(key):
        return np.array([np.mean([np.log(float(r[key])) for r in v if int(r["n"])==n]) for n in (19,61,169)])
    mat,path = log_gap("alloc_factor"),log_gap("flow_factor")
    d.bar(range(3),mat,.49,color=BLUE,label="材料与流量不匹配")
    d.bar(range(3),path,.49,bottom=mat,color=ORANGE,label="路径绕行")
    for i,(m,p) in enumerate(zip(mat,path)):
        d.text(i,m/2,f"{m/(m+p):.1%}",color="white",ha="center",va="center",fontweight="bold")
        d.text(i,m+p+.014,f"{np.exp(m+p):.3f} 倍",ha="center",color=INK)
    d.set(ylim=(0,.58),yticks=[0,.15,.3,.45])
    d.set_xticks(range(3),["19 节点","61 节点","169 节点"])
    d.legend(frameon=False,loc="upper left",ncol=2)
    label(.052,.06,"A 的一次预测不含约束修复，阴影为按底图重采样的 95% 区间。B 在总上限处，GenFP 用 16 次负载和 15 次参考平衡，FSNet 至多用 31 次负载平衡。",10,MUTED)
    label(.052,.031,"C、D 采用 Bohn 与 Magnasco（2007）的定流格网任务。D 的蓝色百分比为材料项占对数差距的比例，不是直接节电率。",10,MUTED)
    for suffix in (".png",".pdf"):
        fig.savefig(OUT.with_suffix(suffix),dpi=150)
    plt.close(fig)


if __name__=="__main__":
    draw()
