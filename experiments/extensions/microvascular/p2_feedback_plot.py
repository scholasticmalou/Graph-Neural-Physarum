"""Source values for the frozen feedback figure: X24 SUMMARY, ONSET and BRAKE."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
STEM = "GENFP_MICRO_FEEDBACK_TRANSFER_2026-12-16"
ink,mid,teal,red,blue = "#143140","#516374","#007761","#B24D22","#265B99"


def table(suffix):
    with (ROOT/f"results/{STEM}_{suffix}.csv").open(encoding="utf8") as fp:
        return list(csv.DictReader(fp))


def setup():
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","DejaVu Sans"],"font.size":10.4,
                         "axes.unicode_minus":False,"pdf.fonttype":42,"text.color":ink,
                         "xtick.color":mid,"ytick.color":ink})


def grid(ax,label,limits):
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(label,loc="left",fontweight="bold",fontsize=12.2,color=ink,pad=13)
    ax.grid(axis="x",color="#DFE6EA")
    ax.set_xlim(*limits)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=8)


def store(fig,spec):
    for ext in ["png","pdf"]:
        fig.savefig(ROOT/f"results/{spec}_FIG.{ext}",dpi=135)


def main():
    setup()
    fig=plt.figure(figsize=(13,6))
    fig.text(.035,.915,"X24   不改变神经权重，全局反馈能改善哪些决策？",fontsize=17,weight="bold")
    fig.text(.037,.84,"同一 X22 权重与合成输入。左侧为完整轨迹，右侧为锁定采纳量和执行比例后，互换两种分数的首步实验。",color=mid)
    a,b=fig.add_axes([.147,.232,.347,.47]),fig.add_axes([.675,.232,.28,.47])
    data={r["arm"]:r for r in table("SUMMARY") if r["seed"]=="all"}
    keys=["joint","local","proposal","execution","both","brake"]
    names=["原版","仅换本构斜率","全局提议","全局执行","两处全局","原版 + 缩步"]
    grid(a,"A    完整图首末步双赢与闭塞保持",(0,110))
    a.set_xticks([0,25,50,75,100],["0","25","50","75","100%"])
    a.set_yticks(range(len(keys)),names)
    a.set_ylim(5.54,-.6)
    for k,tag,color,off in [("T1","首步双赢",blue,-.25),("T15","末态双赢",teal,0.),("held","闭塞保持",red,.25)]:
        vals = np.array([int(data[key][k]) for key in keys])
        pct = vals*100/(446 if k=="held" else 224)
        a.barh(np.arange(len(keys))+off,pct,color=color,height=.17)
        for j,z in enumerate(pct):
            a.text(z+1.1,j+off,str(vals[j]),va="center",fontsize=8.9)
    for x,label,color in [(.147,"首步 / 224",blue),(.262,"末态 / 224",teal),(.382,"保持 / 446",red)]:
        fig.text(x,.109,label,weight="bold",color=color)
    grid(b,"B    定压首步仍降耗的次数",(0,248))
    stats=[r for r in table("ONSET") if r["seed"]=="all" and r["panel"]=="all"]
    assert [r["variant"] for r in stats]==["00","01","10","11"]
    b.set_yticks(range(4),["原排序 + 原修正","原排序 + 新修正","新排序 + 原修正","新排序 + 新修正"])
    b.set_ylim(3.6,-.6)
    b.set_xticks([0,56,112,168,224])
    for i,r in enumerate(stats):
        value=int(r["win"])
        b.barh(i,value,color=teal if i<2 else red,height=.48)
        b.text(value+4,i,str(value),va="center",weight="bold")
    fig.text(.66,.109,"新旧指物理反馈来源；所有 896 次均灌注达标。",color=mid,fontsize=9.8)
    fig.text(.036,.028,"原版 + 缩步：在 13,410 步中介入 561 次。全局执行和缩步每步增加一列正向回代；两处全局增加三列正向与一列转置回代。",fontsize=9,color=mid)
    store(fig,STEM)


if __name__=="__main__":
    main()
