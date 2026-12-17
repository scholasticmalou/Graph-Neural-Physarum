"""X25 progression and the physical origin of re-adaptation losses."""
from p2_feedback_plot import ROOT,setup,store,ink,mid,blue,teal,red,plt,csv,np
SPEC = "GENFP_MICRO_FEEDBACK_ADAPT_2026-12-16"


def rows(k):
    with (ROOT/f"results/{SPEC}_{k}.csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def style(ax,title):
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.grid(axis="y",color="#DFE7EC")
    ax.tick_params(length=0,pad=5)
    ax.set_axisbelow(True)
    ax.set_title(title,loc="left",pad=17,weight="bold",color=ink,fontsize=11.7)


if __name__=="__main__":
    setup()
    fig,(a,b,c)=plt.subplots(1,3,figsize=(15.2,5.4))
    fig.subplots_adjust(left=.053,bottom=.225,right=.973,top=.662,wspace=.30)
    fig.text(.03,.895,"X25   同一套预演，开放主干后首步更快，但有 80 条闭塞轨迹不再恢复",fontsize=17,weight="bold")
    fig.text(.03,.812,"同起点、同批序，两种子均续训 24 轮。右图按每一步出手前的最弱管分解，计入最弱对象换位。",color=mid)
    style(a,"A   完整图双赢（224 条）")
    style(b,"B   闭塞后恢复（446 条）")
    for ax in (a,b):
        ax.set_xticks([1,3,5,10,15])
        ax.set_xlim(.8,17.7)
    a.set_ylim(130,237)
    b.set_ylim(100,451)
    early=rows("EARLY")
    recover=rows("RECOVERY")
    for j,(arm,color,name) in enumerate([("global_heads",teal,"只训练采纳与执行"),("global_live",blue,"连同路径与主干训练")]):
        series=[(a,[int(r["pair"]) for r in early if r["arm"]==arm]),
                (b,[int(r["ever"]) for r in recover if r["group"]=="all" and r["arm"]==arm])]
        for ax,vals in series:
            assert len(vals)==15
            ax.plot(range(1,16),vals,color=color,lw=2,marker="o" if j==0 else "s",ms=4)
            ax.text(15.4, vals[-1]+((-4 if j==0 else 4) if ax==a else 0),str(vals[-1]),color=color,weight="bold",va="center")
        fig.text(.060+.217*j,.089,name,color=color,weight="bold")
    style(c,"C   第 2–5 步平均余量贡献")
    z=[r for r in rows("ROUTE") if r["group"]=="all" and r["start"]=="2"]
    for arm,color,off in (("global_heads",teal,-.18),("global_live",blue,.18)):
        r=next(item for item in z if item["arm"]==arm)
        y=np.array([float(r[k]) for k in ("own","network","handoff","change")])
        bars=c.bar(np.arange(4)+off,y,width=.32,color=color)
        c.bar_label(bars,labels=[f"{v:.3f}" for v in y],padding=3,fontsize=8)
    c.set_ylim(-.135,.155)
    c.axhline(0,color=mid,lw=.8)
    c.set_xticks(range(4),["本管导通","压差变化","对象换位","净改善"])
    fig.text(.482,.089,"A 按当步算；B 按截至当步至少达标一次算；C 为全部闭塞样本的 1,784 个图步。",fontsize=9.4,color=mid)
    store(fig,SPEC)
