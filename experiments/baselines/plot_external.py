"""U16: paired external comparisons. The native-depth repairs are not padded to T15."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.baselines.plot_linear import ROOT, INK, MUTED, GREEN, BLUE, ORANGE
from experiments.baselines.report_external import OUT, read, get

DEST = ROOT/"results/GENFP_U16_EXTERNAL_2026-12-16_FIG"


def draw():
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","DejaVu Sans"],"pdf.fonttype":42,
                         "axes.unicode_minus":False,"font.size":11})
    fig = plt.figure(figsize=(14.4,9.2))
    def title(x,y,s,size=11,c=INK,bold=False):
        fig.text(x,y,s,fontsize=size,color=c,weight="bold" if bold else "normal")
    def plot(x,y,w,h):
        a=fig.add_axes([x,y,w,h])
        a.spines[:].set_visible(False)
        a.set_axisbelow(True)
        a.tick_params(colors=MUTED,length=0,pad=6)
        a.grid(axis="y",color="#D7E1E3",lw=.75)
        return a
    title(.05,.93,"外部同题对照   |   恢复服务和继续降耗，谁做得更好？",20,bold=True)
    title(.05,.882,"U16    全部为合成设计任务。GenFP 使用已冻结的统一模型；FSNet、CDU 分别在水网和微血管域内训练。",11.5,MUTED)
    title(.05,.804,"A    新水网：从欠压恢复的读数",14,bold=True)
    title(.532,.804,"B    固定同一批合格方案后，成本差怎么变？",14,bold=True)
    title(.05,.762,"63 个欠压配置 × 两种子。横轴为满载平衡次数上限。",10.5,MUTED)
    title(.532,.762,"首步起共同合格的 158 对，GenFP 相对 FSNet，负值更低。",10.5,MUTED)
    def keep(v,task):
        return v["task"]==task and v["phase"]=="fresh" and v["cut"].isdigit()
    a = plot(.087,.47,.35,.238)
    b = plot(.588,.47,.337,.238)
    water = [r for r in read(OUT/"water_table.csv") if keep(r,"start_bad") and
             r["selection"]=="best" and r["seed"]=="both"]
    costs = [r for r in read(OUT/"water_fixed.csv") if keep(r,"all")]
    cuts = [int(r["cut"]) for r in water]
    assert [int(r["cut"]) for r in costs]==cuts
    for ax in [a,b]:
        ax.set_xticks(cuts)
        ax.set_xlim(1.9,18.6)
    for field,label,color in [("win","FSNet 修复路径",BLUE),("shared_win","GenFP",GREEN)]:
        y = [int(r[field]) for r in water]
        a.plot(cuts,y,"o-",color=color,label=label,ms=5,lw=2.2)
        a.text(16.4,y[-1],str(y[-1]),color=color,va="center",weight="bold")
    a.set_ylim(0,130)
    a.set_yticks([0,30,60,90,126])
    a.legend(frameon=False,ncol=2,loc="upper center",bbox_to_anchor=(.45,-.14),fontsize=10)
    y,lo,hi = [[float(r[k]) for r in costs] for k in ("nn_pct","lo","hi")]
    b.axhline(0,color=MUTED,lw=.8)
    b.fill_between(cuts,lo,hi,color=ORANGE,alpha=.11)
    b.plot(cuts,y,"o-",color=ORANGE,ms=5,lw=2.2)
    b.text(16.2,y[-1],f"{y[-1]:.1f}%",va="center",fontsize=10,color=ORANGE)
    b.set_yticks([-25,0,50,100,150,200],[f"{t}%" for t in (-25,0,50,100,150,200)])
    title(.533,.383,"第 8 次开始反超；阴影按 27 张底图配对重采样。",10.5,MUTED)
    title(.05,.301,"C    微血管：相同 8 次平衡，窗内合格且完成任务",13,bold=True)
    title(.545,.301,"D    CDU 验证：初始和最后的乘子",13,bold=True)
    micro = [r for r in read(OUT/"micro_table.csv") if r["phase"]=="public" and r["cut"]=="8"
             and r["selection"]=="best" and r["seed"]=="both" and r["task"]!="all"]
    for x,name in zip([.05,.186,.30,.404],["任务","GenFP","CDU","BT"]):
        title(x,.247,name,11,MUTED,True)
    for i,r in enumerate(micro):
        y = .202-i*.04
        title(.05,y,{"M-D":"定压","M-N":"定流","M-M":"混合","M-event":"闭塞恢复"}[r["task"]])
        for x,k,c,s in ((.186,"shared_win",GREEN,1),(.30,"win",BLUE,1),(.404,"BT_win",INK,2)):
            title(x,y,f"{int(r[k])//s}/{int(r['n'])//s}",11,c)
    chk = get(OUT/"cdu_check.json")["rows"]
    d = plot(.576,.100,.34,.145)
    mean = np.mean([[v["multiplier"] for v in r["layers"]] for r in chk],0)
    d.plot(range(7),mean,"o-",lw=2.3,color=BLUE,ms=5)
    d.set_xticks(range(7))
    d.set_yticks([0,2,4])
    d.set_ylim(-.2,5.6)
    d.set_xlim(-.15,6.8)
    d.text(6.16,.28,f"{mean[-1]:.3f}",color=BLUE,fontsize=10)
    title(.05,.026,"两种子按各自题目计数。BT 确定性参照不重复计种子。",10,MUTED)
    title(.545,.026,"横轴为对偶更新次数，纵轴为平均乘子。末层 69/128 全部归零。",10,MUTED)
    for ext in (".pdf",".png"):
        fig.savefig(str(DEST)+ext,dpi=140)
    plt.close(fig)


if __name__=="__main__":
    draw()
