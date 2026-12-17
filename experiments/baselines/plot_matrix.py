"""Generate U18 one-page scorecard from the validated synthetic-only matrix."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.baselines.plot_linear import INK, MUTED, BLUE, ORANGE, GREEN, ROOT
from experiments.baselines.report_matrix import BASE, csv_read

OUT = ROOT/"results/GENFP_U18_MATRIX_2026-12-16_FIG"


def draw():
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","DejaVu Sans"],
                         "pdf.fonttype":42,"font.size":11,"axes.unicode_minus":False})
    fig = plt.figure(figsize=(14.4,9.4))
    def note(x,y,msg,size=11,color=INK,bold=False,ha="left"):
        fig.text(x,y,msg,fontsize=size,color=color,fontweight="bold" if bold else "normal",ha=ha)
    note(.05,.925,"合成开发集    |    直接分配、可行性修复与多步反馈",21,bold=True)
    note(.05,.878,"共同负载与起点，保留已付费核验的最佳合格解。每个模型两个固定种子；同一张图上的条件和种子不算独立网络。",12,MUTED)
    note(.05,.812,"A    从初始服务不足到恢复",14,bold=True)
    note(.54,.812,"B    同一组共同合格样本，效率差怎么变？",14,bold=True)
    note(.05,.773,"柱高为恢复比例，柱顶为恢复数。FSNet 的两根柱来自同一份权重。",10,MUTED)
    note(.54,.773,"GenFP 相对 PDL 的成本差。固定案例和种子，负值为 GenFP 更低。",10,MUTED)
    matrix = [r for r in csv_read(BASE/"matrix.csv") if r["rule"]=="best"]
    ax = fig.add_axes([.081,.495,.398,.228])
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#D6E0E5",lw=.65)
    ax.tick_params(length=0,colors=MUTED,pad=8)
    tags = (("fresh","W-"),("public","T-"),("public","M-event"))
    for j,(method,cut,name,color) in enumerate([("PDL","2","PDL",BLUE),("FSNet","2","FSNet 预测","#DB9256"),
                       ("FSNet","full","FSNet 修复",ORANGE),("GenFP","full","GenFP",GREEN)]):
        x = np.arange(3)+(j-1.5)*.208
        values,labels = [],[]
        for phase,task in tags:
            g = [t for t in matrix if t["phase"]==phase and t["task"].startswith(task) and
                 t["method"]==method and t["cut"]==cut]
            n = sum(int(t["deficit"]) for t in g)
            ok = sum(int(t["recover"]) for t in g)
            labels.append(str(ok))
            values.append(100.*ok/n)
        b = ax.bar(x,values,width=.19,color=color,label=name)
        ax.bar_label(b,labels=labels,fontsize=9.5,color=color,padding=3)
    ax.set(ylim=(0,108))
    ax.set_yticks([0,25,50,75,100],[f"{i}%" for i in (0,25,50,75,100)])
    ax.set_xticks(range(3),["新增水网 /126","热网 /258","闭塞 /446"])
    ax.legend(loc="upper center",bbox_to_anchor=(.48,-.19),frameon=False,ncol=4,fontsize=9.5,columnspacing=1)
    same = {(r["phase"],r["task"]):r for r in csv_read(BASE/"same_pairs.csv") if r["vs"]=="pdl"}
    for i,msg in enumerate(("任务","配对","首次分配","总预算末")):
        note([.54,.726,.827,.945][i],.71,msg,10.5,MUTED,ha="right" if i else "left")
    for i,(phase,task,title,unit) in enumerate([("fresh","W-equal","等头水网","%"),("fresh","W-unequal","异头水网","%"),
            ("public","T-radiation","热源加权温升"," K"),("public","M-event","闭塞后耗散","%")]):
        r = same[phase,task]
        yy = .65-.056*i
        note(.54,yy,title,11.5)
        note(.726,yy,r["n"],11,MUTED,ha="right")
        for k,u in (("first",.827),("full",.945)):
            v = float(r[k])
            note(u,yy,f"{v:+.2f}"+unit,12,GREEN if v<0 else ORANGE,True,"right")
    note(.54,.397,"横向只比较相同目标。水网与闭塞看相对耗散，热网看温升差。",10,MUTED)
    note(.05,.323,"C    CDU 的起点梯度：约束项大，是否一定妨碍效率？",14,bold=True)
    note(.05,.284,"只读训练输入，随机初始乘子。反向指约束与效率的梯度合力同效率梯度内积为负。按对象平均仅作诊断。",10.5,MUTED)
    for i,(title,d) in enumerate([("线性保护","function"),("水网","water"),("微血管","micro"),("热网","heat")]):
        r = [v for v in csv_read(BASE/"scales.csv") if v["domain"]==d]
        numbers = [sum(int(t[k]) for t in r) for k in ("n","signed_reversed","averaged_reversed")]
        n,old,new = numbers
        left = .05+i*.232
        note(left,.22,title,11.5,bold=True)
        note(left,.165,f"{old}/{n}",19,ORANGE if old>0 else INK,True)
        note(left,.118,f"按对象平均后   {new}/{n}",10.5,MUTED)
    note(.05,.043,"计费：PDL 一次分配共 2 次负载；GenFP 16 次负载，异头水网和热网另加 15 次参考；FSNet 最多 16 或 31 次，含线搜索。CDU 本轮未训练。",10,MUTED)
    for suffix in (".png",".pdf"):
        fig.savefig(OUT.with_suffix(suffix),dpi=120)
    plt.close(fig)


if __name__=="__main__":
    draw()
