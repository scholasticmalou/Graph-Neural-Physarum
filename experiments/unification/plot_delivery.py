"""Read-only U9 figure: finite-budget performance versus specialization."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
R=ROOT/"archive/genfp_delivery_20261216/report"
ink="#143241"
muted="#526577"
teal="#007663"
blue="#214F92"
red="#AE4024"
plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","DejaVu Sans"],"font.size":11,
                     "text.color":ink,"xtick.color":muted,"ytick.color":muted,
                     "axes.unicode_minus":False,"pdf.fonttype":42})


def read(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def main():
    fig=plt.figure(figsize=(13.2,7.2))
    def txt(x,y,v,size=11,color=ink,strong=False,align="left"):
        fig.text(x,y,v,fontsize=size,color=color,fontweight="bold" if strong else "normal",ha=align)
    txt(.044,.92,"GenFP    两项设计都在改善，为什么“各自占优”的配置反而变少？",19,ink,True)
    txt(.045,.864,"U9   固定工况、固定权重，复核 Early 的 64 张底图 × 两种保护条件 × 两种子。各自占优衡量两条轨迹的相对次序。",11,muted)
    budget=read(R/"budget.csv")
    times=[1,2,3,5,10,15]
    for j,(name,col) in enumerate([("A   降耗任务：功率降幅（%）",teal),("B   降温任务：源温降幅（K）",blue),
                                  ("C   两目标各自占优且达标（组）",red)]):
        axis=fig.add_axes([.063+.325*j,.514,.246,.235])
        if j<2:
            z=[-float(r["joint_cost"]) for r in budget if r["arm"]=="early" and int(r["power"])==1-j]
            x=times
        else:
            z=[int(r["specific"]) for r in read(ROOT/"archive/genfp_function_20261216/report/time.csv")
               if r["arm"]=="early" and int(r["t"])>0]
            x=list(range(1,16))
        axis.set_title(name,loc="left",pad=15,fontsize=11.8,fontweight="bold")
        axis.set_xlim(.6,16.6)
        axis.set_ylim(0,[61,5.8,269][j])
        axis.set_xticks([1,3,5,10,15])
        axis.set_yticks([[0,20,40,60],[0,2,4],[0,64,128,192,256]][j])
        axis.spines[:].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis="y",color="#DCE5E8")
        axis.tick_params(length=0,pad=5,labelsize=10)
        axis.plot(x,z,color=col,marker="o",ms=4,lw=2.3)
        for pos in [0,-1]:
            shift=(23,-5) if not pos and j<2 else (19,9) if not pos else (0,9)
            axis.annotate((f"{z[pos]:.2f}" if j<2 else str(z[pos])),(x[pos],z[pos]),
                          xytext=shift,textcoords="offset points",fontsize=11,color=col,ha="center",fontweight="bold")
    txt(.044,.422,"A、B 固定使用全程达标的 254、256 条轨迹，按各自起点计算。C 的分母恒为 256。横轴均为材料更新步。",10.7,muted)
    txt(.044,.34,"T1 到 T15 有 111 组不再各自占优：109 组两项都继续改善，2 组越限。另有 14 组新进入各自占优。",13,ink,True)
    txt(.044,.267,"两组越限的保护点余量",11.8,ink,True)
    for x,v in ((.33,"越限前"),(.475,"原比例预演"),(.63,"执行点预演"),(.775,"实际余量"),(.91,"首次越限")):
        txt(x,.267,v,10.8,muted,True,"center")
    cases=sorted(read(R/"crossings.csv"),key=lambda r:int(r["step"]))
    for i,r in enumerate(cases):
        y=.205-.058*i
        txt(.044,y,r["graph"]+"   /   种子 "+r["seed"])
        for x,k in ((.33,"current"),(.475,"prior"),(.63,"readback"),(.775,"actual")):
            v=float(r[k])
            txt(x,y,f"{v:+.4f}",11,red if v<0 else teal,True,"center")
        txt(.91,y,"T"+r["step"],11,ink,True,"center")
    txt(.044,.067,"原比例预演是当前执行层的输入；执行点预演留给下一步。817027 出现漏报，817014 的执行层已看到风险。",11,muted)
    for ext in ("pdf","png"):
        fig.savefig(ROOT/f"results/GENFP_U9_DELIVERY_2026-12-16_FIG.{ext}",dpi=115)


if __name__=="__main__":
    main()
