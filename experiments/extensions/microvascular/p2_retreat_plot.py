"""X27 figures. Read only verified tables. No rounded counts entered by the drawing code."""
from p2_feedback_plot import ROOT, setup, store, plt, np, ink, mid, teal, red, blue
import pandas as pd

STEM = "GENFP_MICRO_RETREAT_2026-12-16"
ARCHIVE = ROOT/"archive/micro_retreat_20261216"
TRACK = "#E1E9E9"


def read(key, group="report"):
    return pd.read_csv(ARCHIVE/group/f"{STEM}_{key}.csv")


def frame(ax, lines=True):
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0, pad=5)
    if lines:
        ax.grid(axis="x", color=TRACK, linewidth=.8)
        ax.set_axisbelow(True)


def comparison():
    order = ["brake", "original", "uniform", "A04", "A20", "B20", "B04"]
    rows = read("JOINT").set_index("arm").loc[order]
    names = ["X24 机械缩步", "X25 原排序", "恒用均匀混合", "A04 材料 · 紧凑", "A20 材料 · 平缓",
             "B20 分数 · 平缓", "B04 分数 · 紧凑"]
    fig = plt.figure(figsize=(13.9, 5.55))
    fig.text(.035,.92, "X27    在宽松状态压低物理排序，能否兼顾首步效率和后续保持？",
             fontsize=16, weight="bold")
    fig.text(.036,.853, "四批合成微血管，两种子。完整图要求同一底图在定压、定流两侧均达标且降耗；闭塞保持要求曾恢复且此后不再失守。",
             fontsize=10.4, color=mid)
    y = np.arange(len(order))
    for i, (axis, title, den, tone) in enumerate([("T1_224","A    完整图首步双赢",224,blue),
                                                  ("T15_224","B    完整图末态双赢",224,teal),
                                                  ("held446","C    闭塞持续保持",446,red)]):
        ax = fig.add_axes([.146+.292*i,.202,.242,.519])
        frame(ax)
        ax.set_title(title+"  / "+str(den), loc="left", fontsize=12.1, weight="bold", pad=11, color=ink)
        ax.set_xlim(0,den*1.2)
        ax.set_ylim(len(y)-.4, -.6)
        ax.set_yticks(y, names if i==0 else [])
        ax.set_xticks([0, den//2, den])
        ax.axhspan(len(y)-1.48, len(y)-.52, color="#EDF5F2", zorder=-2)
        ax.barh(y, rows[axis], height=.47, color=tone)
        for j, value in enumerate(rows[axis]):
            ax.text(value+.025*den, j, f"{value}", weight="bold" if j==6 else "normal",
                    va="center", fontsize=10)
    fig.text(.036,.062, "A 只在材料落点上退让，B 保留逐管神经修正。两档都从 0.02 开始退让，04 和 20 分别在 0.04 和 0.20 完全退让。",
             fontsize=10.3, color=mid)
    store(fig, STEM)
    plt.close(fig)


def space():
    v = read("M_STEPS", "mixed")
    z = v[v.arm=="original"]
    d = read("M_SPACE").query("set == 'all'").set_index("point").loc[
        ["origin","s","f","flat","quota","interval","outside"]]
    fig = plt.figure(figsize=(13.6, 5.9))
    fig.text(.04,.92,"混合边界 M    功率方向读得准，提议却很少允许降耗", weight="bold", fontsize=16)
    fig.text(.04,.85,"X25 原权重的 1,200 个图步。左图比较当前切线与实际变化；右图固定同一起点，逐次改变允许的材料落点并真实重解。",
             fontsize=10.3,color=mid)
    left = fig.add_axes([.083,.242,.327,.493])
    frame(left)
    left.grid(axis="y",color=TRACK)
    left.set_title("A    实际动作的方向判读",loc="left",weight="bold",pad=12,color=ink)
    wrong = z.truth != z.sign
    limits = [np.floor(100*min(z.slope.min(), z.actual.min()))-.3,
              np.ceil(100*max(z.slope.max(), z.actual.max()))+.1]
    left.plot(limits, limits, color=mid, lw=1., linestyle="--")
    left.axhline(0, color=ink, linewidth=.85)
    left.axvline(0, color=ink, linewidth=.85)
    for keep, color in [(~wrong & (z.truth>0), blue), (~wrong & (z.truth<0), teal), (wrong, red)]:
        left.scatter(z.slope[keep]*100, z.actual[keep]*100, s=26 if color==red else 10,
                     alpha=1 if color==red else .57, c=color, edgecolors="none", zorder=3)
    left.set(xlim=limits, ylim=limits, xlabel="一阶预计功率变化 / %", ylabel="真实功率变化 / %")
    left.text(.041,.872,f"判对 {len(z)-wrong.sum():,}/{len(z):,}，{wrong.sum()} 次误判都在零点附近",
              fontsize=10.2, transform=left.transAxes, bbox=dict(fc="white", ec="none", pad=2.2))
    right = fig.add_axes([.613,.242,.33,.493])
    frame(right)
    right.set_title("B    真实达标且降耗的动作数", loc="left",weight="bold",pad=12,color=ink)
    y = np.arange(len(d))
    right.barh(y, d.both, height=.54, color=[blue, mid, mid, mid, teal, teal, red])
    right.set_yticks(y,["原策略","共享提议 s","条件提议 f","同配额均匀","固定配额最优一阶","区间内最优一阶","区间外同搬量见证"])
    right.set_ylim(6.6,-.5)
    right.set_xlim(0,len(z))
    right.set_xticks([0,300,600,900,1200])
    for j,both in enumerate(d.both):
        right.text(both+24,j,str(both),va="center")
    right.set_xlabel("图步数 / 1,200")
    fig.text(.04,.06, "右图除原策略外均为离线检验。区间外见证只保留材料盒、总预算与原实际搬量；它还造成 362 次失守，不能当作可直接执行的神经策略。",
             fontsize=10,color=mid)
    store(fig, STEM+"_M")
    plt.close(fig)


if __name__ == "__main__":
    setup()
    comparison()
    space()
