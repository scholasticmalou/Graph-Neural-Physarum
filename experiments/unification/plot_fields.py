"""U10. Distinguish observable information, directional control and finite-window delivery."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE=Path(__file__).resolve().parents[2]
REPORT=BASE/"archive/genfp_fields_20261216/report"
ink,gray="#163647","#476273"
colors=dict(U2="#354E59",separate="#335FAC",shared="#007664",signed="#B24922")
labels=dict(U2="原微血管 U2",separate="逐场独立",shared="共享尺度",signed="显式交互")
plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","DejaVu Sans"],"pdf.fonttype":42,
    "font.size":11,"text.color":ink,"xtick.color":gray,"ytick.color":gray,"axes.unicode_minus":False})


def rows(key):
    with (REPORT/(key+".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def draw():
    fig=plt.figure(figsize=(13.8,8.1))
    def text(x,y,s,size=11,col=ink,bold=False,align="left"):
        fig.text(x,y,s,color=col,fontsize=size,fontweight="bold" if bold else "normal",ha=align)
    text(.045,.93,"GenFP    共享尺度改善了首步，能否保住交付？",20,ink,True)
    text(.046,.875,"U10   三组只改变功能残差头的物理输入。两种子、相同 97 个可训练参数、相同训练顺序和 15 步预算。",11,gray)
    text(.045,.797,"A    从可辨识性到设计质量",14,ink,True)
    text(.535,.797,"B    混合边界微血管：当步达标且降耗",14,ink,True)
    main={r["arm"]:r for r in rows("main")}
    star={(r["arm"],r["size"]):r for r in rows("stars")}
    cells=["三边图方向","六边图残差方向","六边图执行方向","首步同量各自占优","末态双目标交付","热网达标且降温"]
    for j,arm in enumerate(("separate","shared","signed")):
        x=.23+j*.103
        text(x,.729,labels[arm],11,colors[arm],True,"center")
        a=star[arm,"3"]
        b=star[arm,"6"]
        h=next(r for r in rows("transfer") if r["task"]=="heat" and r["arm"]==arm)
        vals=(a["y"]+"/8",b["residual"]+"/4",b["y"]+"/4",main[arm]["first"]+"/256",
              main[arm]["joint"]+"/256",h["win"]+"/384")
        for i,(name,val) in enumerate(zip(cells,vals)):
            y=.673-.053*i
            if not j:
                text(.046,y,name,10.5)
            text(x,y,val,11,colors[arm],arm=="shared","center")
    ax=fig.add_axes([.57,.425,.355,.292])
    ax.spines[:].set_visible(False)
    ax.set_xlim(.45,16.1)
    ax.set_ylim(0,420)
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#DAE5E8")
    ax.set_xticks([1,3,5,10,15])
    ax.set_yticks([0,100,200,300,400])
    ax.tick_params(length=0,pad=6)
    curve={r["arm"]:r for r in rows("incumbent")}
    for arm,r in curve.items():
        x=[1,2,3,5,10,15]
        y=[int(r[k]) for k in ("first","second","third","five","ten","last")]
        ax.plot(x,y,"o-",color=colors[arm],lw=2.3,ms=4)
        ax.annotate(str(y[-1]),(15,y[-1]),xytext=(8,-4),textcoords="offset points",
                    color=colors[arm],fontweight="bold")
    for i,arm in enumerate(colors):
        text(.54+.102*i,.352,labels[arm],10.4,colors[arm],True)
    text(.046,.35,"星形图计环境与种子。B 的分母为 400 个配置。",10,gray)
    text(.046,.266,"C    同一批混合边界图，三种不同的评价",14,ink,True)
    for j,arm in enumerate(("U2","separate","shared","signed")):
        x=.046+.233*j
        r=curve[arm]
        text(x,.21,labels[arm],11,colors[arm],True)
        text(x,.153,"   /   ".join((r["first"],r["last"],r["incumbent"])),15,ink,True)
    text(.046,.087,"依次为首步、末态、预算内保留最佳合格结构的成功数。保留交付只适用于可返回既有设计的任务，不表示过程始终合格。",10.5,gray)
    for ext in ("png","pdf"):
        fig.savefig(BASE/f"results/GENFP_U10_FIELDS_2026-12-16_FIG.{ext}",dpi=115)


if __name__=="__main__":
    draw()
