"""Render the U1-U7 evidence overview directly from the verified tables."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

BASE=Path(__file__).resolve().parents[2]
ROOT=BASE/"archive"
C={"ink":"#142F3C","body":"#3A5361","teal":"#006E63","orange":"#B14222","blue":"#185A98","line":"#D5E1E4"}
plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","DejaVu Sans"],"font.size":11,
                     "pdf.fonttype":42,"text.color":C["ink"],"axes.unicode_minus":False})


def records(phase,name):
    with (ROOT/f"genfp_{phase}_20261216/report/{name}.csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def draw():
    fig=plt.figure(figsize=(14,9),facecolor="white")
    ax=fig.add_axes([0,0,1,1])
    ax.set_xlim(0,140)
    ax.set_ylim(90,0)
    ax.axis("off")
    def put(x,y,label,size=11,color="ink",bold=False,align="left"):
        return ax.text(x,y,label,fontsize=size,va="center",ha=align,
                       fontweight="bold" if bold else "normal",color=C[color])
    def rule(y,x=4,end=136):
        ax.plot([x,end],[y,y],color=C["line"],lw=.8)
    put(4,4.7,"GenFP    同一套神经适应律，四种输运系统",21,"ink",True)
    put(136,5.2,"合成研究   /   U1–U7   /   2026.12.16",11,"body",False,"right")
    put(4,9,"两种子各一套冻结权重。微血管训练，电阻、水与热网零样本迁移。蓝色为本轮训练的读出，灰色为沿用的计算。",11,"body")
    items=[(4,22,"物理状态","势、通量、参考场","body"),(31,21,"单骨架","两层 GNN + GRU","body"),
           (57,22,"边界提议","分场增量 97 参数","blue"),(84,21,"路径协调","两提议 + 功能反馈","body"),
           (110,26,"逐边执行","平衡分配 145 参数","blue")]
    for i,(x,w,title,content,col) in enumerate(items):
        ax.add_patch(Rectangle((x,12.6),w,10.4,facecolor="#EFF4F6" if col=="body" else "#E7F2FF",edgecolor="none"))
        put(x+w/2,15.7,title,12.5,col,True,"center")
        put(x+w/2,20,content,10.5,col,False,"center")
        if i:
            ax.annotate("",(x-.4,17.8),(x-4.6,17.8),arrowprops=dict(arrowstyle="->",color=C["body"]))
    put(4,26.3,"每次只更新一次记忆，按同一预算执行。实际动作的预演留给下一步核对；反馈基于当前平衡点，不使用下一步真值。",10.5,"body")
    rule(29)
    put(4,32.8,"A    微血管：逐边协调能否兼顾效率与保持？",14,"ink",True)
    put(74,32.8,"B    同一分场增量在不同域的作用",14,"ink",True)
    dn={r["arm"]:r for r in records("execution","dn") if r["panel"]=="all"}
    mix=records("execution","summary")
    for i,t in enumerate(["条件","D/N 双赢","闭塞保持","混合双赢","混合保持"]):
        put([4,25,37.3,49.5,61.8][i],37,t,10.2,"body",True,"left" if not i else "center")
    for i,(arm,title) in enumerate([("parent","分场提议"),("global","全图统一"),("local","逐边协调")]):
        y=41.6+4.6*i
        rows=[r for r in mix if r["arm"]==arm and r["seed"]=="all"]
        r=dn["B04" if i==0 else arm]
        values=[r["T15"]+"/224",r["held"]+"/446"]+[str(sum(int(row[k]) for row in rows))+"/400" for k in ("last","held")]
        put(4,y,title,11,"teal" if i==2 else "ink",i==2)
        for x,t in zip([25,37.3,49.5,61.8],values):
            put(x,y,t,11,"teal" if i==2 else "ink",i==2,"center")
    put(4,56,"与原 B04 比：共同达标时三类任务的功率等权下降 4.30%。",10,"body")
    put(4,59.2,"双赢指末态达标且降耗；D/N 要求同图两侧同时满足。",10,"body")
    u7=records("ablation","summary")
    for x,title in [(74,"末态达标且改善"),(101,"关闭"),(114,"开启"),(129,"净变化")]:
        put(x,37,title,10.2,"body",True,"left" if x==74 else "center")
    for i,(name,title) in enumerate([("micro","微血管 M"),("electric","电阻 M"),("water_head85","异头水网"),("thermal","导热辐射")]):
        subset=[v for v in u7 if v["name"].startswith(name)]
        count,a,b=[sum(int(z[k]) for z in subset) for k in ("n","without","enabled")]
        y=41.6+i*4.6
        put(74,y,title)
        put(101,y,f"{a}/{count}",11,"body",False,"center")
        put(114,y,f"{b}/{count}",11,"ink",True,"center")
        put(129,y,f"{b-a:+d}" if a!=b else "0",11,"teal" if b>a else "orange" if b<a else "body",True,"center")
    put(74,59.2,"关闭只去掉提议增量，不删除主干或逐边协调。",10,"body")
    rule(62)
    put(4,66,"C    与水网原模型 W1 的差距：等量和等步给出不同判断",14,"ink",True)
    pts=records("anchors","direction")
    full=records("anchors","water_compare")
    for i,(title,head) in enumerate([("等水头",100),("异水头",85)]):
        y=74.5+i*4.8
        put(4,y,title,11,"body",True)
        values=[float(next(p["delta"] for p in pts if p["phase"]==k and p["head"]==str(head))) for k in ("first","path")]
        values+=[float(next(p["delta"] for p in full if p["n"]=="0" and p["label"]=="head"+str(head)))]
        for x,t,v in zip([31,57,83],["首步等量","累计等量","各走 15 步"],values):
            if not i:
                put(x,70.5,t,10,"body",True,"center")
            put(x,y,f"{v:+.2f}%",12,"teal" if v<0 else "orange",True,"center")
    put(101,71.5,"负数代表统一权重更省电。",10.6,"body")
    put(101,75.4,"共同达标集按各列单独确定。",10.6,"body")
    put(101,79.3,"等量回放不计入模型成绩。",10.6,"body")
    rule(82.3)
    put(4,86.2,"下一步    保留共用骨架，检验把整体功能需求提前到提议阶段。",12.5,"teal",True)
    put(136,86.2,"计数含种子与重复工况，不等于独立拓扑数。",10,"body",False,"right")
    for ext in ("pdf","png"):
        fig.savefig(BASE/f"results/GENFP_UNIFICATION_2026-12-16_FIG.{ext}",dpi=125)


if __name__=="__main__":
    draw()
