"""Factorial frozen comparison. All rows use the global_live mother state."""
from p2_feedback_plot import ROOT,setup,store,ink,mid,blue,teal,red,plt,csv,np

STEM = "GENFP_MICRO_FEEDBACK_REDUCTION_2026-12-16"


def data():
    with (ROOT/f"results/{STEM}_SUMMARY.csv").open(encoding="utf8") as fp:
        return {r["arm"]:r for r in csv.DictReader(fp) if r["seed"]=="all"}


if __name__=="__main__":
    setup()
    fig=plt.figure(figsize=(14,5.75))
    fig.text(.035,.895,"X26    完整图高效形成与闭塞恢复依赖不同的分配能力",fontsize=18,weight="bold")
    fig.text(.036,.814,"同一套联合续训权重，单独干预前向计算。数字为各自分母中的通过数，不是不同训练模型之间的排名。",color=mid)
    axes=[fig.add_axes([x,.19,.286,.502]) for x in (.155,.609)]
    vals=data()
    titles=["A    逐管排序与神经修正","B    提议、采纳量与执行幅度"]
    selections=[[("global_live","完整模型"),("rank","仅显式排序"),("neural","仅神经修正"),("no_credit","再去掉归因输入"),("uniform","均匀混合")],
                [("global_live","完整模型"),("only_f","只用条件提议"),("only_s","只用共享提议"),("half_quota","采纳量固定一半"),("full_move","执行整步")]]
    for ax,labels,title in zip(axes,selections,titles):
        ax.set_title(title,loc="left",fontsize=13,color=ink,fontweight="bold",pad=13)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_axisbelow(True)
        ax.set_xlim(0,111)
        ax.set_ylim(4.55,-.55)
        ax.set_xticks([0,25,50,75,100],["0","25","50","75","100%"])
        ax.tick_params(length=0,pad=7)
        ax.set_yticks(range(5),[name for key,name in labels])
        ax.grid(axis="x",color="#E3EBEA")
        for dy,metric,den,color in [(-.165,"T15",224,blue),(.165,"held",446,teal)]:
            for j,(key,_) in enumerate(labels):
                count=int(vals[key][metric])
                pct=count*100/den
                ax.barh(j+dy,pct,height=.24,color=color)
                ax.text(pct+1.4,j+dy,str(count),va="center",color=ink,fontsize=10)
    fig.text(.156,.066,"完整图末态双赢 / 224",color=blue,weight="bold")
    fig.text(.377,.066,"闭塞持续保持 / 446",color=teal,weight="bold")
    fig.text(.606,.066,"两种子、四批合成图；闭塞未达标者计入分母。",color=mid,fontsize=10)
    store(fig,STEM)
