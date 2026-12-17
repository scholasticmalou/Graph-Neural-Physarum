"""Paired analysis of C3-D without treating repeated seeds as independent graphs."""
from pathlib import Path
import argparse
import numpy as np

from .report_c3 import load, selected, save
from .c3_gate_report import requirements

BOOT_SEED = 1731010


def paired_values(a,b,metric):
    diff = a[metric]-b[metric]
    graph = diff.mean(0)
    rng = np.random.default_rng(BOOT_SEED)
    # Resample blocks of two seeds at the same channel, in bounded chunks.
    means = np.concatenate([graph[rng.integers(len(graph), size=(500,len(graph)))].mean(1)
                            for _ in range(20)])
    low,high = np.quantile(means,[.025,.975])
    return dict(n=len(graph),metric=metric,mean=graph.mean(),low=low,high=high,
                seed0=diff[0].mean(),seed1=diff[1].mean(),
                reference=b[metric].mean(),candidate=a[metric].mean())


def read_pair(table,arm):
    cols = [selected(table,arm,seed) for seed in (0,1)]
    if not len(cols[0]):
        cols = [selected(table,arm,-1)]*2
    assert len(cols[0]) and np.array_equal(cols[0].draw,cols[1].draw)
    return np.stack(cols)


def compare(folder,targets,controls):
    data = load(folder/"scores.csv")
    A = data[data.stage=="A"]
    stats = []
    for condition,block in (("full",A),("feasible",A[A.possible==1]),("infeasible",A[A.possible==0])):
        for arm in targets:
            a = read_pair(block,arm)
            for control in controls:
                if control==arm:
                    continue
                b = read_pair(block,control)
                assert np.array_equal(a["draw"],b["draw"])
                fields = ["rate","loss"] if condition!="feasible" else ["last","rate","loss","area"]
                for key in fields:
                    stats.append(dict(panel=condition,arm=arm,other=control,**paired_values(a,b,key)))
    save(folder/"distribution.csv",stats)
    return stats


def report(folder,targets):
    score = load(folder/"scores.csv")
    base = ["now_scale","use_post_net","use_now_net"]
    extra = ["help","credit","both"]
    controls = [m for m in base+extra if m in score.arm]
    stats = compare(folder,targets,controls)
    gates = requirements(folder)
    save(folder/"joint.csv",gates)
    for arm in targets:
        for g in gates:
            if g["target"]==arm and g["reference"]=="now_scale":
                print(arm,"joint vs now_scale",g["joint"],"A/B/C lower",
                      *np.round([g[k] for k in ("A_low","B_lo","C_lo")],5))
        for s in stats:
            if s["arm"]==arm and s["other"]=="use_post_net" and (
                    s["panel"]=="full" or s["metric"]=="last"):
                print(arm,s["metric"],"net, E, diff, low, high, seeds",*np.round(
                    [s[k] for k in ("candidate","reference","mean","low","high","seed0","seed1")],6))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder",type=Path)
    cli.add_argument("arms",nargs="+")
    args = cli.parse_args()
    report(args.folder,args.arms)
