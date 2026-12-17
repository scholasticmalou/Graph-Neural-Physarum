"""U8: endpoint specialization, delivery and transfer, not an architecture leaderboard."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE=Path(__file__).resolve().parents[2]
def rows(label):
    with (BASE/f"archive/genfp_function_20261216/report/{label}.csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))

ink,grey,teal,blue,rust="#142E40","#536573","#00775E","#3863A3","#B54719"
plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","DejaVu Sans"],"text.color":ink,"pdf.fonttype":42,
                     "font.size":11,"xtick.color":grey,"ytick.color":grey,"axes.unicode_minus":False})


def plot():
    fig=plt.figure(figsize=(13.4,7.6))
    def label(x,y,s,size=11,c=ink,weight="normal",ha="left"):
        fig.text(x,y,s,fontsize=size,color=c,weight=weight,ha=ha)
    label(.046,.922,"GenFP    让整体功能提前调节分配，改变了什么？",19,ink,"bold")
    label(.047,.872,"U8    64 张独立多环图 × 两种保护条件 × 两种子。每个配置从同一状态出发，只切换评价功能。",11,grey)
    label(.047,.795,"A    首步同搬量",13.5,ink,"bold")
    label(.047,.748,"两个动作各自占优且都达标",10.5,grey)
    table=rows("summary")
    for y,arm,color,title in [(.673,"late",blue,"只在执行端读功能"),(.563,"early",teal,"提议阶段也读功能")]:
        num=sum(int(r["safe"]) for r in table if r["arm"]==arm)
        label(.047,y,title,11,color,"bold")
        label(.376,y,f"{num} / 256",12,color,"bold","right")
        fig.add_artist(plt.Rectangle((.047,y-.046),.33,.019,transform=fig.transFigure,color="#E8EDF0"))
        fig.add_artist(plt.Rectangle((.047,y-.046),.33*num/256,.019,transform=fig.transFigure,color=color))
    label(.047,.451,"“各自占优”指降耗动作的功率更低，",10.3,grey)
    label(.047,.413,"同时降温动作的源温更低。",10.3,grey)
    label(.456,.795,"B    实际闭环中各自占优且都达标的配置数",13.5,ink,"bold")
    ax=fig.add_axes([.494,.44,.444,.302])
    ax.set_xlim(.5,15.8)
    ax.set_ylim(0,256)
    ax.spines[:].set_visible(False)
    ax.set_xticks([1,2,3,5,7,9,11,13,15])
    ax.set_yticks([0,64,128,192,256])
    ax.tick_params(length=0,pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#DFE6EA")
    for arm,c in (("early",teal),("late",blue)):
        series=[int(r["specific"]) for r in rows("time") if r["arm"]==arm and int(r["t"])>0]
        ax.plot(range(1,16),series,color=c,linewidth=2.3,marker="o",markersize=4)
        for i in ((1,3,15) if arm=="early" else (1,15)):
            ax.text(i,series[i-1]+11,str(series[i-1]),fontsize=11,color=c,weight="bold",ha="center")
    label(.49,.359,"按实际更新步比较，没有缩至同搬量。",10.3,grey)
    label(.939,.359,"更新步",10.3,grey,ha="right")
    label(.047,.294,"C    同一权重直接迁移：两种方案的交付对照",13.5,ink,"bold")
    transfer=rows("transfer")
    for x,title,key in ((.047,"电阻混合边界","elec_M"),(.36,"导热辐射","thermal"),(.665,"异水头水网","water_head85")):
        ref={r["arm"]:r for r in transfer if r["group"]==key}
        label(x,.238,title,11,grey)
        label(x,.173,ref["late"]["win"]+" / "+ref["late"]["count"],15,blue,"bold")
        label(x+.101,.18,"→",13,grey)
        label(x+.14,.173,ref["early"]["win"]+" / "+ref["early"]["count"],15,teal,"bold")
    label(.047,.099,"计数：电阻降耗；热网达标且降温；水网达标且降耗。热网新增 64 次交付，异水头水网共同达标时功率高 7.89%。",10.6,grey)
    label(.047,.049,"判断    功能调制改变了提议方向；后段能否保留收益、保护临界对象，仍需分别检验。",11.4,rust,"bold")
    for ext in ("pdf","png"):
        fig.savefig(BASE/f"results/GENFP_U8_FUNCTION_2026-12-16_FIG.{ext}",dpi=115)


if __name__=="__main__":
    plot()
