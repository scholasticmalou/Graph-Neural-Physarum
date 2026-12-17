"""U12: pair topology-clustered success contrasts with the four-arm delivery table."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[2]
OUT = BASE/"archive/genfp_swap_20261216/report"
ink,muted,green,blue,red = "#163645","#536D7A","#006D61","#275998","#A34522"
plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","DejaVu Sans"],"pdf.fonttype":42,
                    "axes.unicode_minus":False,"text.color":ink,"font.size":11})


def read(fn):
    with (OUT/f"{fn}.csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def draw():
    fig=plt.figure(figsize=(13.8,7.7))
    def label(x,y,s,sz=11,c=ink,b=False,align="left"):
        fig.text(x,y,s,fontsize=sz,color=c,fontweight="bold" if b else "normal",ha=align)
    label(.045,.925,"GenFP    同样由神经模型决定搬量，换成解析方向会怎样？",19,ink,True)
    label(.046,.866,"U12    冻结策略  /  1,671 个合成配置 × 2 种子  /  各自走 15 步，保留预算内最佳已核验合格图",11,muted)
    label(.045,.777,"A    四种组合的成功数",14,ink,True)
    label(.547,.777,"B    换方向后的成功率差（百分点）",14,ink,True)
    data={(r["family"],r["arm"]):r for r in read("curve") if r["t"]=="15"}
    effects={r["family"]:r for r in read("contrasts") if r["a"]=="GN" and r["b"]=="NN" and r["rule"]=="best"}
    names=[("heat","导热辐射"),("water_eq","等头水网"),("water_mix","异头水网"),
           ("D","定压微血管"),("N","定流微血管"),("M","混合微血管"),("event","持续闭塞")]
    xcols=[.188,.254,.32,.386,.452]
    for i,k in enumerate(("配置","NN","GN","NG","GG")):
        label(xcols[i],.694,k,11,(muted,green,blue,ink,ink)[i],True,"center")
    ax=fig.add_axes([.55,.258,.392,.422])
    ax.set_ylim(-.5,6.5)
    ax.set_yticks([])
    ax.set_xlim(-46,26)
    ax.set_xticks([-40,-20,0,20])
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=muted,length=0,pad=6)
    ax.axvline(0,c="#B4C6CC",lw=1.1)
    for i,(f,k) in enumerate(names):
        y=.283+(6-i)*.422/7
        label(.045,y,k,11)
        nums=[data[f,"NN"]["ncase"]]+[data[f,arm]["best"] for arm in ("NN","GN","NG","GG")]
        for j,v in enumerate(nums):
            label(xcols[j],y,v,11,(muted,green,blue,ink,ink)[j],j in (1,2),"center")
        v,lo,hi=[float(effects[f][t]) for t in ("diff","low","high")]
        c=red if v<0 else green
        ax.plot([lo,hi],[6-i,6-i],color=c,lw=2)
        ax.scatter(v,6-i,s=34,color=c)
        tx = (lo-1 if v<0 else hi+1) if abs(v)<10 else (hi+1 if v<0 else lo-1)
        ax.text(tx,6-i,f"{v:+.1f}",ha="left" if tx>hi else "right",va="center",color=c)
    label(.046,.139,"第一位表示方向，第二位表示搬量。N 为神经策略，G 为解析镜像步。闭塞只要求恢复，其他任务还要求优于初态。",10.8)
    label(.046,.081,"图 B 为 GN 减 NN，横线为按底图聚类的 95% 区间。两臂每步读取各自当前状态，因此相同的是搬量规则，非全程搬量数值。",10.4,muted)
    for ext in ("png","pdf"):
        fig.savefig(BASE/f"results/GENFP_U12_SWAP_2026-12-16_FIG.{ext}",dpi=112)


if __name__=="__main__":
    draw()
