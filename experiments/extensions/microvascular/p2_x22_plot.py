"""Visualize full-panel outcomes and distinct frozen-cut effects."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
RUN=ROOT/"archive/micro_joint_20261216"
STEM="GENFP_MICRO_JOINT_READOUT_2026-12-16_"
ink,muted,teal,blue,amber="#142E40","#496476","#007669","#2667A0","#B44724"
plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","DejaVu Sans"],"font.size":10.6,
    "axes.unicode_minus":False,"pdf.fonttype":42,"text.color":ink,"axes.labelcolor":muted,
    "xtick.color":muted,"ytick.color":muted})


def rows(suffix):
    with (RUN/"report"/(STEM+suffix+".csv")).open(encoding="utf-8",newline="") as fp:
        return list(csv.DictReader(fp))


def style(ax, title):
    ax.set_title(title,loc="left",pad=12,color=ink,weight="bold",fontsize=12.5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#E0E9EC",lw=.8)
    ax.tick_params(length=0,pad=6)
    ax.set(ylim=(0,111),yticks=[0,25,50,75,100],ylabel="比例 (%)")


fig,((a,b),(c,d))=plt.subplots(2,2,figsize=(14,9))
fig.subplots_adjust(left=.08,right=.963,top=.817,bottom=.159,hspace=.475,wspace=.24)
fig.text(.039,.928,"X22    让采纳与执行一起学习，能否同时保住效率和灌注？",fontsize=18,weight="bold")
fig.text(.04,.879,"四批合成图，两个种子。前三格为完整闭环，末格只在 X20 归档切点交换两种读出。",color=muted)
arms=[("anchor","X19 anchor",muted),("direct","X20 Direct",amber),("joint","X22 联合",teal)]
verdict={(r["panel"],r["arm"]):r for r in rows("VERDICT") if r["seed"]=="all"}
panels=["legacy","42","150","300"]
for axis,key,den,title in ((a,"T1","n","A    完整图首步双赢"),(b,"T15","n","B    完整图末态双赢"),
                           (c,"held","events","C    闭塞首达后守到末态")):
    style(axis,title)
    labels=["原组","新 N42","N150","N300"]
    axis.set_xticks(range(4),[f"{name}  /  {verdict[p,'joint'][den]}" for p,name in zip(panels,labels)])
    for j,(arm,name,col) in enumerate(arms):
        rec=[verdict[p,arm] for p in panels]
        vals=[100*int(r[key])/int(r[den]) for r in rec]
        x=np.arange(4)+.252*(j-1)
        bars=axis.bar(x,vals,width=.226,color=col,label=name)
        axis.bar_label(bars,labels=[r[key] for r in rec],fontsize=9,padding=3,color=ink)
fig.legend(*a.get_legend_handles_labels(),frameon=False,loc="center right",bbox_to_anchor=(.97,.886),ncol=3)
style(d,"D    同状态：达标且保留至少一半原步降耗")
swap={(r["side"],r["arm"]):r for r in rows("SWAP") if r["seed"]=="all" and r["group"]=="first"}
codes=("00","10","01","11")
d.set_xticks(range(4),["原读出","换采纳","换执行","同时换"])
for side,offset,col,name in (("event",-.18,blue,"闭塞 / 150"),("N",.18,teal,"定流 / 30")):
    rec=[swap[side,k] for k in codes]
    bars=d.bar(np.arange(4)+offset,[100*int(r["half"])/int(r["n"]) for r in rec],width=.34,label=name,color=col)
    d.bar_label(bars,labels=[r["half"] for r in rec],fontsize=9,padding=3,color=ink)
d.legend(frameon=False,ncol=2,loc="upper center",bbox_to_anchor=(.5,-.14))
fig.text(.04,.043,"柱高为比例，数字为通过数。双赢要求同底图同种子的定压与定流都达标且各自降耗。单步回放不计入闭环总分。",color=muted)
for ext,dpi in (("pdf",160),("png",160)):
    fig.savefig(ROOT/"results"/(STEM+"FIG."+ext),dpi=dpi)
fig.savefig(RUN/"preview.png",dpi=90)
