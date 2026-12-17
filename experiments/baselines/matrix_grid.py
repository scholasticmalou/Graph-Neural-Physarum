"""Cross-method development reference, with denominators tied to actual seeds."""
from collections import defaultdict
import math
import numpy as np
from experiments.baselines.report_matrix import BASE, U16, U17, group, csv_read, write_csv


def available(pairs):
    result = []
    for t in pairs:
        for label,prefix,paid in (("GenFP","shared","shared_total"),
                                  ("FSNet","fs","fs_calls"),("PDL","pdl","pdl_calls")):
            result.append(dict(phase=t["phase"],case=t["case"],graph=t["graph"],task=t["task"],
                               method=label,seed=t["seed"],cut=t["cut"],rule=t["rule"],
                               initial=t["initial"],ok=t[prefix+"_ok"],win=t[prefix+"_win"],
                               cost=t[prefix+"_cost"],calls=int(t[paid])))
    tests = {(r["case"],r["cut"],r["rule"]):r for r in pairs if r["seed"]=="0"}
    for r in csv_read(U16/"matched.csv.gz"):
        if r["cut"] not in ("2","8","16","full"):
            continue
        prior = tests[r["case"],r["cut"],r["selection"]]
        assert prior["shared_win"]==r["shared0_win"] and prior["shared_ok"]==r["shared0_ok"]
        for label,f in (("MD","MD_"),("BT","BT_"),("SQP","")):
            result.append(dict(phase="public",case=r["case"],graph=r["graph"],task=r["task"],
                               method=label,seed="",cut=r["cut"],rule=r["selection"],
                               initial=prior["initial"],ok=r[f+"ok"],win=r[f+"win"],cost=r[f+"cost"]))
    for r in csv_read(U16/"micro_full.csv.gz"):
        if r["phase"]!="public" or r["cut"] not in ("2","8"):
            continue
        result.append(dict(phase="public",case=r["case"],graph=r["graph"],task=r["task"],
                           method="CDU-U16",seed=r["seed"],cut=r["cut"],rule=r["selection"],
                           initial=r["initial"],ok=r["ok"],win=r["win"],cost=r["cost"],calls=int(r["attempted"])))
    for r in csv_read(U16/"water_full.csv.gz"):
        if r["phase"]!="fresh" or r["seed"]!="0" or r["cut"] not in ("2","8","16","full"):
            continue
        for label in ("MD","BT"):
            result.append(dict(phase="fresh",case=r["case"],graph=r["graph"],task=r["task"],
                               method=label,seed="",cut=r["cut"],rule=r["selection"],initial=r["initial"],
                               ok=r[label+"_ok"],win=r[label+"_win"],cost=r[label+"_cost"]))
    # The service-free one-shot comparator occupies one row, not three copies.
    for r in csv_read(U17/"paired.csv.gz"):
        if r["task"] not in ("L-function-plain","L-power") or r["cut"] not in ("2","8","16","full"):
            continue
        for label,prefix in (("predictor",""),("GenFP","shared_"),("MD","MD_"),("BT","BT_")):
            if label in ("MD","BT") and r["seed"]=="1":
                continue
            result.append(dict(phase="public",case=r["case"],graph=r["graph"],task=r["task"],
                               method=label,seed=r["seed"] if label in ("predictor","GenFP") else "",
                               cut=r["cut"],rule=r["rule"],initial=r["initial"],ok=r[prefix+"ok"],
                               win=r[prefix+"win"],cost=r[prefix+"cost"] if prefix else r["physical"]))
    return result


def counts(rows):
    keys = ("phase","task","method","cut","rule")
    seen = set()
    for key,g in group(rows,*keys).items():
        assert all(r["win"]!="True" or r["ok"]=="True" for r in g)
        pairs = group(g,"case")
        size = len({r["seed"] for r in g})
        assert all(len(a)==size==len({r["seed"] for r in a}) for a in pairs.values())
        assert key not in seen
        seen.add(key)
        yield dict(zip(keys,key),configs=len(pairs),graphs=len({r["graph"] for r in g}),seeds=size,
                   readings=len(g),success=sum(r["win"]=="True" for r in g),
                   feasible=sum(r["ok"]=="True" for r in g),
                   deficit=sum(r["initial"]=="False" for r in g),
                   recover=sum(r["initial"]=="False" and r["ok"]=="True" for r in g),
                   all_seeds=sum(all(r["win"]=="True" for r in a) for a in pairs.values()),
                   paid_mean=np.mean([int(r["calls"]) for r in g]) if "calls" in g[0] else None)


def flow(pairs):
    # On the same weights, which raw predictions did FSNet repair? PDL is not its ablation.
    for (phase,task),g in group(pairs,"phase","task").items():
        cases = group((r for r in g if r["rule"]=="best"),"case","seed")
        counter = defaultdict(int)
        for sub in cases.values():
            frames = {r["cut"]:r for r in sub}
            a,z = frames["2"],frames["full"]
            assert a["initial"]==z["initial"]
            if z["initial"]=="True":
                continue
            counter["deficit"] += 1
            counter["raw"] += a["fs_ok"]=="True"
            counter["fixed"] += z["fs_ok"]=="True"
            counter["gained"] += a["fs_ok"]=="False" and z["fs_ok"]=="True"
            for p in ("shared","pdl"):
                for q in ("fs","shared"):
                    if p==q:
                        continue
                    counter[p+"_only_vs_"+q] += z[p+"_ok"]=="True" and z[q+"_ok"]=="False"
        if counter:
            assert counter["fixed"]==counter["raw"]+counter["gained"]
            yield dict(phase=phase,task=task,**counter)


def same_pairs(pairs):
    """Freeze exact case and seed before changing the budget. Do not select on improvement."""
    joint = [r for r in pairs if r["rule"]=="best" and r["cut"] in ("2","full")]
    for (phase,task,weight),g in group(joint,"phase","task","weight").items():
        for key in ("fs","pdl"):
            both = defaultdict(list)
            for sub in group(g,"case","seed").values():
                a,b = sorted(sub,key=lambda r:r["cut"])
                if any(r[p+"_ok"]!="True" for p in ("shared",key) for r in (a,b)):
                    continue
                def gap(r):
                    x,y = float(r["shared_cost"]),float(r[key+"_cost"])
                    return x-y if task=="T-radiation" or weight else math.log(x/y)
                both[a["graph"]].append([gap(a),gap(b)])
            if not both:
                continue
            out = np.mean([np.mean(x,axis=0) for x in both.values()],axis=0)
            if not weight and task!="T-radiation":
                out = 100*np.expm1(out)
            yield dict(phase=phase,task=task,weight=weight,vs=key,n=sum(map(len,both.values())),
                       graphs=len(both),first=out[0],full=out[1])


def matched_boundaries(pairs):
    subset = [r for r in pairs if r["task"] in ("M-D","M-N")]
    keys = ("graph","seed","cut","rule")
    for key,g in group(subset,*keys).items():
        assert len(g)==2 and {r["task"] for r in g}=={"M-D","M-N"}
        d,n = sorted(g,key=lambda r:r["task"])
        assert d["initial"]==n["initial"]=="True"
        row = dict(zip(keys,key),D=d["case"],N=n["case"])
        for method in ("shared","fs","pdl"):
            state = [r[method+"_win"]=="True" for r in (d,n)]
            row[method] = ("neither","D","N","both")[int(state[0])+2*int(state[1])]
        yield row


if __name__=="__main__":
    pairs = csv_read(BASE/"paired.csv.gz")
    methods = available(pairs)
    rows = list(counts(methods))
    main = [r for r in rows if r["cut"]=="full" and r["phase"]=="public" and r["rule"]=="best"]
    for method in ("GenFP","MD","BT","FSNet","SQP","PDL","predictor"):
        expected = 448 if method=="predictor" else 1671 if method in ("GenFP","MD","BT") else 1223
        assert sum(r["configs"] for r in main if r["method"]==method)==expected
    write_csv(BASE/"matrix.csv",rows)
    write_csv(BASE/"same_pairs.csv",list(same_pairs(pairs)))
    dn = list(matched_boundaries(pairs))
    assert len(dn)==112*2*4*2
    write_csv(BASE/"matched_boundaries.csv",dn)
    write_csv(BASE/"repair.csv",list(flow(pairs)))
    print("matrix rows",len(rows))
