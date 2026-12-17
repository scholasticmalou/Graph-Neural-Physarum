"""One-page C2-C4 development comparison, using only archived states."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.baselines.plot_linear import ROOT, INK, MUTED, BLUE, GREEN, ORANGE

BASE = ROOT/"archive/genfp_service_stress_20261216"
OUT = ROOT/"results/GENFP_U15_SERVICE_STRESS_2026-12-16_FIG"


def rows(key):
    with (BASE/(key+".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def draw():
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","DejaVu Sans"],"pdf.fonttype":42,
                         "axes.unicode_minus":False,"font.size":10.5})
    fig = plt.figure(figsize=(14,9.2))
    def text(x,y,msg,size=11,color=INK,bold=False):
        fig.text(x,y,msg,fontsize=size,color=color,weight="bold" if bold else "normal")
    text(.05,.933,"统一模型压力测试   |   形成、恢复、保持是三种不同的能力",20,bold=True)
    text(.05,.883,"U15-C2 / C3 / C4    冻结 shared v1 双种子。每例对齐完整平衡次数；MD、BT 分别为固定镜像步与带回退的数值法。",11.5,MUTED)
    text(.05,.797,"A    五城：末态最大欠压（m）",14,bold=True)
    text(.05,.751,"相同起点。最右列是 BT 按总预算返回的末接受态。",10.5,MUTED)
    table = {(v["graph"],v["method"]):v for v in rows("development") if v["cut"]=="full" and v["selection"]=="last"}
    for x,k in zip((.05,.166,.25,.33,.413),("水网","初态","种子 0","种子 1","BT")):
        text(x,.692,k,10.5,MUTED,True)
    for i,name in enumerate(("Balerma","ZhiJiang","Modena","Hanoi","Pescara")):
        y = .642-i*.047
        text(.05,y,name)
        text(.166,y,format(float(table[name.lower(),"BT"]["gap0"]),".2f"))
        for x,m in zip((.25,.33,.413),("shared0","shared1","BT")):
            v = table[name.lower(),m]
            ok = v["ok"]=="True"
            text(x,y,"达标" if ok else format(float(v["gap"]),".2f"),11,GREEN if ok else ORANGE,True)
    text(.54,.797,"B    972 节点微血管：合格图功率（nW）",14,bold=True)
    text(.54,.751,"仅标已接受且 553 条目标均合格的状态。横轴为材料更新次数。",10.5,MUTED)
    ax = fig.add_axes([.576,.47,.366,.23])
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,colors=MUTED,pad=6)
    ax.grid(axis="y",color="#D8E3E6",lw=.75)
    ax.set_xticks([0,3,6,9,12,15])
    ax.set_xlim(-.2,19.1)
    ax.set_ylim(15,76)
    with np.load(BASE/"micro_stress/secomb.npz") as data:
        for method,label,col in [("MD","MD",ORANGE),("BT","BT",MUTED),
                                 ("shared0","种子 0",BLUE),("shared1","种子 1",GREEN)]:
            field = "static/"+method+"/"
            accepted = data[field+"accepted"][:,0]
            ix = np.maximum.accumulate(accepted*np.arange(len(accepted)))
            ok = data[field+"ok"][ix,0]
            v = np.where(ok,data[field+"cost"][ix,0],np.nan)
            ax.plot(v,"o-",color=col,ms=3.7,lw=1.8)
            ax.text(15.45,v[ok][-1],label,color=col,va="center",weight="bold")
    text(.05,.344,"C    起点有缺口时，预算内实际恢复了多少？",14,bold=True)
    text(.05,.298,"每个配置分别评价两个种子，不把种子当独立网络。热网压力项是实测边界上的合成设计题。",10.5,MUTED)
    labels = ["水网合成","五城","闭塞合成","热网合成","热网压力"]
    slots = [.23,.36,.485,.64,.80]
    for x,label in zip(slots,labels):
        text(x,.24,label,10.5,MUTED,True)
    data = rows("witnesses")
    groups = [[r for r in data if r["kind"]==k and r["scope"]==s]
              for k,s in [("water","synthetic"),("water","stress"),("micro","synthetic"),
                          ("heat","synthetic"),("heat","stress")]]
    for i,(key,label,col) in enumerate([("neural","shared",GREEN),("MD","MD",ORANGE),("BT","BT",MUTED)]):
        y = .192-.047*i
        text(.05,y,label,11.5,col,True)
        for x,block in zip(slots,groups):
            a = sum(int(r[key]) for r in block)
            n = len(block)*(2 if key=="neural" else 1)
            text(x,y,f"{a}/{n}   {100*a/n:.0f}%",11,col,True)
    text(.05,.035,"图中恢复指至少一次达标。五城只有 5 个工程算例，微血管实网只有 1 个解剖标本，不作跨域合并。",10,MUTED)
    for ext in (".png",".pdf"):
        fig.savefig(str(OUT)+ext,dpi=145)
    plt.close(fig)


if __name__=="__main__":
    draw()
