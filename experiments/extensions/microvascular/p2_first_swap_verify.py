"""X10: independent audit from raw records. No new physical or neural actions."""
from collections import defaultdict
from itertools import product
from pathlib import Path
import argparse
import csv
import json
import numpy as np

from p2_first_swap_stats import BASE, TREE, STEM, SYN, read, sha


def sign(a):
    return (a > 1.e-12) - (a < -1.e-12)


def audit(report):
    setup = TREE / "archive/micro_learn_20261215/finished.json"
    assert sha(setup) == "32d05957a55d65ef6afdec3ecdc13cb4a459730ed75fe47b0994653dfe7adb3f"
    index = read(setup)["setup"]
    receipt = read(report / (STEM+"_AUDIT.json"))
    assert receipt["source"] == sha(BASE/"sealed.json")
    for k, s in receipt["files"].items():
        assert sha(report/k)==s
    with (report/(STEM+"_CASES.csv")).open(encoding="utf8", newline="") as fp:
        cases = {(r["split"],int(r["seed"]),int(r["index"]),r["panel"]):r for r in csv.DictReader(fp)}
    assert len(cases)==318
    series, matched = {}, []
    for seed in (0,1):
        root = BASE / ("sq"+str(seed))
        meta = read(root / "manifest.json")["raw"]
        for split in SYN:
            for panel in ("D","N","event"):
                part = "event_"+split if panel=="event" else split
                tag = part+"_"+("D" if panel=="event" else panel)
                for arm in ("e","oe"):
                    prefix = arm+"_"+tag
                    keys = meta[prefix]["keys"]
                    assert keys == index[part]["keys"] and sha(root/(prefix+".npz")) == meta[prefix]["hash"]
                    with np.load(root/(prefix+".npz")) as a:
                        q = np.abs(a["Q"])
                        tgt = a["tgt"]
                        floor = a["qmin"]
                        diff = np.where(tgt, floor-q, -np.inf)
                        ok = (diff<=1.e-6).all(2)
                        slack = ((1.e-6-diff)/np.maximum(.1,floor)).min(2)
                        p = a["power"]
                        win = ok & (p<p[:1]*(1-1.e-8))
                        raw_ell = np.log(p[1:]/p[0])
                        u = 1.-slack[1:]/.02
                        g = np.exp(-np.logaddexp(0.,u))
                        f = 1.-((1-g)[::-1].cumsum(0)[::-1]-(1-g))/15
                        J = (.02*np.logaddexp(0.,u) + 1.-g*f/(1+np.exp(raw_ell))).mean(0)
                        np.testing.assert_allclose(J,a["loss"],atol=2.e-11,rtol=0)
                        np.testing.assert_array_equal(ok,a["ok"])
                        np.testing.assert_allclose(slack,a["margin"],rtol=1.e-12,atol=1.e-12)
                        poses = a["x"][0]
                        risk = a["error"]
                        assert not risk[0].any()
                        for j,graph in enumerate(keys):
                            k = (part,seed,j,panel)
                            row = cases[k]
                            assert graph == row["graph"]
                            first = next((t for t,z in enumerate(ok[:,j]) if z),16)
                            stable = next((t for t in range(16) if ok[t:,j].all()),16)
                            held = first<16 and ok[first:,j].all()
                            assert [first,stable,held] == [int(row[arm+"_"+field]) for field in ("first","stable","held")]
                            assert abs(J[j]-float(row[arm+"_J"])) < 2.e-11
                            series[arm,k] = dict(ok=ok[:,j],wins=win[:,j],pos=poses[j],p=p[:,j])
                            if panel=="event":
                                ev=index[part]["events"][j]
                                k0=(split,seed,ev["graph_idx"],"D")
                                assert graph==cases[k0]["graph"] and not tgt[j,ev["occluded_edge"]]
                                np.testing.assert_array_equal(series[arm,k0]["pos"],poses[j])
                                if arm=="oe":
                                    corr = cases[k0]
                                    matched.append(dict(seed=seed,graph=graph,split=part,index=j,
                                            pipe=ev["occluded_edge"],base_index=ev["graph_idx"],
                                            dJ_intact=corr["dJ"],dJ_event=row["dJ"],
                                            first_intact=corr["direct"],first_event=row["direct"],
                                            area=row["diff_area"],stable=row["diff_stable"],held=row["diff_held"],
                                            dose_intact=float(corr["oe_theta1"])-float(corr["e_theta1"]),
                                            dose_event=float(row["oe_theta1"])-float(row["e_theta1"])))
    assert len(series)==636 and len(matched)==158
    assert all(float(v["oe_theta1"]) > float(v["e_theta1"]) for v in cases.values())
    return series,matched


def group_pairs(matched):
    by_graph = defaultdict(list)
    for row in matched:
        by_graph[row["graph"],row["seed"]].append(row)
    paired = []
    for (graph,seed),rows in by_graph.items():
        if len(rows)==1:
            continue
        assert len(rows)==2 and rows[0]["pipe"]!=rows[1]["pipe"]
        a,b=rows
        d=dict(graph=graph,seed=seed,split=a["split"],i=a["index"],j=b["index"],
               edge_i=a["pipe"],edge_j=b["pipe"])
        for z in ("dJ_event","first_event","area","stable","held"):
            x,y = float(a[z]),float(b[z])
            d.update({z+"_i":x,z+"_j":y,z+"_flip":int(sign(x)*sign(y)<0)})
        paired.append(d)
    assert len(paired)==78
    return paired


def attribution(series):
    # D and N are separate trajectories. Pair their outcomes without executing a new policy.
    labels=[k for arm,k in series if arm=="e" and k[-1]=="D"]
    assert len(labels)==80
    crossed=[]
    for d,n in product(("e","oe"),repeat=2):
        together = []
        for k in labels:
            left=series[d,k]
            right=series[n,(*k[:3],"N")]
            together.append((left["wins"]&right["wins"], left["ok"]&right["ok"]))
        wins,ok=map(np.stack,zip(*together))
        crossed.append(dict(D=d,N=n,T1=wins[:,1].sum(),T5=wins[:,5].sum(),T10=wins[:,10].sum(),
                            T15=wins[:,15].sum(),both_safe=ok[:,15].sum(),throughout=ok.all(1).sum()))
    curves=[]
    for arm in ("e","oe"):
        for group in ("all","id","ood"):
            keys=[k for a,k in series if a==arm and k[-1]=="event"
                  and (group=="all" or group+"_" in k[0])]
            ok=np.stack([series[arm,k]["ok"] for k in keys])
            for j in range(1,16):
                curves.append(dict(arm=arm,group=group,t=j,n=len(keys),now=ok[:,j].sum(),
                           reached=ok[:,:j+1].any(1).sum(),stable=ok[:,j:].all(1).sum(),
                           entered_now=(ok[:,j]&~ok[:,j-1]).sum()))
    return crossed,curves


def main(report,dest):
    series,matched=audit(report)
    paired=group_pairs(matched)
    cross,curves=attribution(series)
    dest.mkdir(parents=True,exist_ok=False)
    files={}
    for name,rr in (("MATCHED",matched),("LOCATION",paired),("CROSS",cross),("SUFFIX",curves)):
        path=dest/(STEM+"_"+name+".csv")
        with path.open("x",encoding="utf8",newline="") as fp:
            w=csv.DictWriter(fp,fieldnames=rr[0].keys())
            w.writeheader()
            w.writerows(rr)
        files[path.name]=sha(path)
    with (dest/(STEM+"_CHECK.json")).open("x",encoding="utf8") as fp:
        json.dump(dict(code=sha(Path(__file__)),audit=sha(report/(STEM+"_AUDIT.json")),
                       verified=len(series),files=files),fp,indent=2)
    print(cross)
    print("matched",len(matched), "different locations",len(paired))
    for k in ("dJ_event","first_event","area","stable","held"):
        print(k,sum(row[k+"_flip"] for row in paired))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("report",type=Path)
    p.add_argument("dest",type=Path)
    cfg=p.parse_args()
    main(cfg.report,cfg.dest)
