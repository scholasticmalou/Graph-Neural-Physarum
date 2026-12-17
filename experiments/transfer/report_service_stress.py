"""Per-domain U15 scorecards. Costs are computed over pairwise feasible intersections."""
from collections import defaultdict
from pathlib import Path
import json
import math

import numpy as np

from experiments.baselines.report_linear import group, pool, read, resamples
from experiments.baselines.score_linear import write_csv
from experiments.transfer.service_stress import BASE, EXPECTED, INTAKE, sha

KEYS = ("kind","scope","task","cut","selection")


def verified(kind,scope):
    root = BASE/(kind+"_"+scope)
    proof = json.loads((root/"complete.json").read_bytes())
    pin = proof["pin"]
    assert pin["inputs"]==INTAKE and pin["metrics"]==sha(Path("experiments/baselines/service_metrics.py"))
    assert pin["script"]==sha(Path("experiments/transfer/service_stress.py"))
    assert pin["protocol"]==sha(Path("experiments/protocols/GENFP_U15_SERVICE_STRESS_2026-12-16.md"))
    for name,h in proof["files"].items():
        if sha(root/name)!=h:
            raise ValueError(f"Changed artifact: {root/name}")
    records = read(root/"delivery.csv")
    assert proof["configs"]*56==proof["rows"]==len(records)
    for r in records:
        assert r["kind"]==kind
        r["scope"]=scope
        if r["selection"]=="best":
            assert (r["ok"]=="True")==(r["reached"]=="True")==bool(r["cost"])
        if r["win"]=="True":
            assert r["ok"]=="True"
        if r["cut"]=="full":
            assert int(r["complete"]) in (16,31)
    return records


def cluster_estimate(pairs, heat, intervals):
    # Average within the graph first. Empty intersections get no fabricated score.
    clusters = defaultdict(list)
    for a,b in pairs:
        assert a["graph"]==b["graph"] and a["case"]==b["case"] and a["cost0"]==b["cost0"]
        values = clusters[a["nodes"],a["graph"]]
        if a["ok"]==b["ok"]=="True":
            ca,cb = float(a["cost"]),float(b["cost"])
            values.append(ca-cb if heat else math.log(ca/cb))
    n = sum(len(v) for v in clusters.values())
    cnt = sum(bool(v) for v in clusters.values())
    result = dict(common=n,common_graphs=cnt,delta=None,lo=None,hi=None)
    if not cnt:
        return result
    keys = sorted(clusters)
    means = np.array([np.mean(clusters[k]) if clusters[k] else np.nan for k in keys])
    convert = (lambda v:v) if heat else (lambda v:100*np.expm1(v))
    result["delta"] = convert(np.nanmean(means))
    if intervals and cnt>1:
        draw = resamples(tuple(k[0] for k in keys))
        num,den = draw@np.nan_to_num(means),draw@np.isfinite(means).astype(float)
        result["lo"],result["hi"] = convert(np.quantile(num[den>0]/den[den>0],[.025,.975]))
    return result


def splits(block):
    yield "all",block
    for (k,),sub in group(block,"initial_ok").items():
        yield ("start_ok" if k=="True" else "start_bad"),sub
    for (n,),sub in group(block,"nodes").items():
        yield "N"+n,sub
    if block[0]["kind"]=="heat":
        for (w,),sub in group(block,"watts").items():
            yield w+"W",sub
        if block[0]["scope"]=="stress":
            for (c,),sub in group(block,"label").items():
                yield c,sub


def counts(rows):
    def positives(k):
        return sum(r[k]=="True" for r in rows)
    def mean(k):
        a = [float(r[k]) for r in rows if r.get(k)]
        return np.mean(a) if a else None
    out = dict(n=len(rows),graphs=len({r["graph"] for r in rows}),
               **{k:positives(k) for k in ("initial_ok","ok","win","reached","held","relapsed")},
               only_service=sum(r["ok"]=="True" and r["win"]=="False" for r in rows),
               loss_events=sum(int(r["losses"]) for r in rows),rejects=sum(int(r["rejected"]) for r in rows),
               avg_first=mean("first"),avg_gap0=mean("gap0"),avg_gap=mean("gap"),
               avg_count=mean("count"),avg_gap_sum=mean("gap_sum"),avg_travel=mean("travel"))
    if rows[0]["kind"]=="heat":
        out.update(sensor=positives("sensor"),other=positives("other"),cooled_lost=positives("cooled_but_lost"))
    return out


def joint(rows):
    subset = [r for r in rows if r["task"] in ("M-D","M-N") and r["scope"]=="synthetic"]
    for (cut,rule),series in group(subset,"cut","selection").items():
        pairs = []
        for (graph,method),g in group(series,"graph","method").items():
            assert len(g)==2 and {r["task"] for r in g}=={"M-D","M-N"}
            pairs.append(dict(graph=graph,method=method,cut=cut,selection=rule,
                              ok=all(r["ok"]=="True" for r in g),win=all(r["win"]=="True" for r in g),
                              held=all(r["held"]=="True" for r in g)))
        assert len(pairs)==112*4
        for (method,),g in group(pool(pairs),"method").items():
            by_graph = group(g,"graph")
            yield dict(method=method,selection=rule,cut=cut,n=len(g),graphs=len(by_graph),
                       ok=sum(r["ok"] for r in g),win=sum(r["win"] for r in g),held=sum(r["held"] for r in g),
                       all_seeds_win=sum(all(r["win"] for r in v) for v in by_graph.values()))


def summarize(records):
    totals,comparisons = [],[]
    for key,series in group(records,*KEYS).items():
        for split,block in splits(series):
            base = dict(zip(KEYS,key),split=split)
            methods = group(pool(block),"method")
            for (method,),g in methods.items():
                totals.append(dict(**base,method=method,**counts(g)))
            for ref in ("MD","BT"):
                index = {r["case"]:r for r in methods[ref,]}
                neural = methods["shared",]
                assert len(neural)==2*len(index)
                pairs = [(r,index[r["case"]]) for r in neural]
                if base["cut"]=="full":
                    assert all(a["complete"]==b["complete"] for a,b in pairs)
                comp = cluster_estimate(pairs,key[0]=="heat",key[1]=="synthetic" and
                                        split=="all" and key[3] in ("16","full"))
                comparisons.append(dict(**base,vs=ref,n=len(pairs),unit="K" if key[0]=="heat" else "%",
                    nn_only=sum(a["ok"]=="True" and b["ok"]=="False" for a,b in pairs),
                    ref_only=sum(b["ok"]=="True" and a["ok"]=="False" for a,b in pairs),**comp))
    return totals,comparisons


def witnesses(rows):
    data = (r for r in rows if r["cut"]=="full" and r["selection"]=="best" and r["initial_ok"]=="False")
    for (domain,scope,name),block in group(data,"kind","scope","case").items():
        sample = block[0]
        flags = {r["method"]:int(r["ok"]=="True") for r in block}
        assert set(flags)=={"shared0","shared1","MD","BT"}
        yield dict(kind=domain,scope=scope,case=name,graph=sample["graph"],task=sample["task"],
                   label=sample["label"],gap0=sample["gap0"],**flags,
                   neural=flags["shared0"]+flags["shared1"],controls=flags["MD"]+flags["BT"])


if __name__=="__main__":
    assert sha(BASE/"source/intake.json")==INTAKE
    rows = []
    for domain in EXPECTED:
        for phase in ("synthetic","stress"):
            rows.extend(verified(domain,phase))
    totals,comparisons = summarize(rows)
    write_csv(BASE/"counts.csv",totals)
    write_csv(BASE/"cost_pairs.csv",comparisons)
    write_csv(BASE/"joint.csv",list(joint(rows)))
    write_csv(BASE/"witnesses.csv",list(witnesses(rows)))
    write_csv(BASE/"development.csv",[r for r in rows if r["scope"]=="stress" and r["kind"]!="heat"
                                     and r["cut"] in ("16","full")])
    print("Verified",len(rows),"records;",len(totals),"strata;",len(comparisons),"paired strata.")
