"""Render the U11 design-versus-delivery summary from the matched ledgers."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[2]
REPORT = BASE/"archive/genfp_budget_20261216/report"
INK, SUB, GREEN, ORANGE, RULE = "#132F3A","#476472","#007361","#A54824","#D9E4E7"
plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","DejaVu Sans"],"pdf.fonttype":42,
                    "axes.unicode_minus":False,"text.color":INK,"font.size":11})


def rows(name):
    with (REPORT/(name+".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def draw():
    fig = plt.figure(figsize=(14,8.6))
    def text(x,y,s,size=11,c=INK,bold=False,align="left"):
        fig.text(x,y,s,ha=align,color=c,fontsize=size,fontweight="bold" if bold else "normal")
    text(.046,.934,"GenFP     允许保留好图后，神经策略还赢在哪里？",20,INK,True)
    text(.047,.89,"U11    合成配对  /  每条轨迹含初态共 16 次负载平衡  /  两个神经种子与同一确定性参照配对",11,SUB)
    text(.046,.813,"A    持续闭塞：合格结构出现与末态交付",14,INK,True)
    text(.53,.813,"B    同一批闭塞事件，不同的成功条件",14,INK,True)
    ax = fig.add_axes([.084,.511,.357,.255])
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y",color=RULE)
    ax.set_xticks([1,3,5,7,10,15])
    ax.set_yticks([0,100,200,300,400])
    ax.set_ylim(-5,454)
    ax.tick_params(colors=SUB,length=0,pad=6)
    curve = rows("curve")
    colors = {"shared":GREEN,"Unit":ORANGE,"MD":INK,"BT":INK}
    for method in ("shared","Unit"):
        line = [r for r in curve if r["family"]=="event" and r["arm"]==method]
        for y,dash,marker in (("best","-","o"),("last","--","s")):
            ax.plot([int(r["t"]) for r in line],[int(r[y]) for r in line],
                    color=colors[method],lw=2,ls=dash,ms=4,marker=marker,
                    mfc=colors[method] if y=="best" else "white")
    text(.055,.433,"shared",10.5,GREEN,True)
    text(.115,.433,"Unit",10.5,ORANGE,True)
    text(.164,.433,"实线为曾恢复，虚线为当步达标。横轴：材料更新步。",10,SUB)
    for x, label in zip((.665,.746,.827,.908),("曾恢复","末态","恢复后守住","回选多交付")):
        text(x,.746,label,10.5,SUB,False,"center")
    for i,key in enumerate(colors):
        row = next(r for r in curve if r["family"]=="event" and r["arm"]==key and r["t"]=="15")
        y = .688-.058*i
        text(.533,y,key,12,colors[key],True)
        for x,k in zip((.665,.746,.827,.908),("found","served","held","loss")):
            text(x,y,row[k],12,colors[key],i==0,"center")
    text(.532,.455,"分母 446 个配对配置。Unit 与 shared 的交付差从 199 缩至 14。",10.4,SUB)
    text(.046,.348,"C    shared 相对解析镜像步 MD 的最佳合格功率差",14,INK,True)
    text(.046,.303,"负值表示功率较低。每列固定两种口径都合格的样本；同路程截在两条路径中较短的一端。",10.5,SUB)
    data = {(r["family"],r["stage"]):r for r in rows("movement")}
    for j,(k,label) in enumerate([("power","同图降耗"),("elec","混合电阻"),("D","微血管定压"),("N","微血管定流"),("M","微血管混合"),("event","持续闭塞")]):
        x = .251+j*.122
        row = data[k,"fixed_full"]
        text(x,.243,label,11,INK,True,"center")
        text(x,.206,"n = "+row["common"],9.6,SUB,False,"center")
        for index,stage in enumerate(("fixed_full","fixed_travel")):
            y = .147-index*.059
            if j==0:
                text(.047,y,("同负载求解次数","再限累计搬量")[index],11,SUB)
            v = float(data[k,stage]["cost"])
            text(x,y,f"{v:+.2f}%",13,GREEN if v<0 else ORANGE,True,"center")
    text(.047,.029,"MD 直接执行一阶材料步，BT 允许回退。图 C 的路程核查另算物理平衡，只用于分析；完整求解、辅助列和目标梯度见账本。",9.8,SUB)
    for ext in ("png","pdf"):
        fig.savefig(BASE/f"results/GENFP_U11_BUDGET_2026-12-16_FIG.{ext}",dpi=120)


if __name__=="__main__":
    draw()
