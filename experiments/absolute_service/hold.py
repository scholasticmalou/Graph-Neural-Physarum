"""P1a: compare continuing the sealed P0 trajectory with holding its current design."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from check_queries import ARCHIVE, INDEX_SHA, panels
from verify import TOL, read, sha

OLD = ARCHIVE.parent / "sec_ppr_20261214"
OLD_SHA = "73dc31c8bd5969e426862d7ac1a98b2bb6e80c70e0aef1ca03453300847597f9"
HELD = ("saved", "flat_or_worse")
OUTCOMES = (*HELD, "returned", "lost", "ineligible")


def observe(room, power, x, cut):
    """Indices are states T0...T15. Hold makes no moves after the eligible cut."""
    bad = room < -TOL
    ok = ~bad.any(axis=1)
    if cut == "first":
        hits = np.flatnonzero(ok)
        j = int(hits[0]) if hits.size else -1
    else:
        j = int(cut)
    row = dict(j=j, outcome="ineligible", first_exit=None, harmed=None, area=None,
               end_gap=None, move=None, net=None, start_kw=None, end_kw=None, log_gain=None)
    if j < 0 or j >= len(ok)-1 or not ok[j]:
        return row
    lost = np.flatnonzero(~ok[j+1:])
    depth = np.maximum(0, -room[j+1:].min(axis=1))
    row.update(harmed=int(bad[j+1:].any(axis=0).sum()), area=float(depth.sum()),
               end_gap=float(depth[-1]), move=float(.5*np.abs(np.diff(x[j:],axis=0)).sum()),
               net=float(.5*np.abs(x[-1]-x[j]).sum()), start_kw=float(power[j]),
               end_kw=float(power[-1]))
    if lost.size:
        row.update(outcome="returned" if ok[-1] else "lost", first_exit=int(j+1+lost[0]))
    else:
        g = float(np.log(power[j]/power[-1]))
        row.update(outcome="saved" if g>1.e-8 else "flat_or_worse", log_gain=g)
    return row


def segments(power, old):
    if not np.array_equal(power[:1], old[:1]):
        raise ValueError("nominal initial powers do not match")
    d = np.log(power[[0,3,10,15]]/old[[0,3,10,15]])
    parts = np.diff(d)
    np.testing.assert_allclose(parts.sum(), d[-1], atol=1.e-12, rtol=0)
    return dict(early=float(parts[0]), middle=float(parts[1]), late=float(parts[2]),
                total=float(d[-1]))


def inputs():
    assert sha(OLD/"evaluated.json") == OLD_SHA
    legacy = read(OLD/"evaluated.json")["files"]
    cuts, drift = [], []
    for panel in panels():
        assert panel["source"] == legacy[str(panel["i"])]
        for r in panel["rows"]:
            path = ARCHIVE/"eval"/r["file"]
            assert sha(path) == r["sha"]
            with np.load(path) as f:
                users = f["target"]
                room = np.concatenate([f["start_room"][None], f["actual_room"]])
                power = np.vstack([f["start_kw"], f["actual_kw"]])
                x = np.concatenate([f["x"][:1],f["actual"]])
                assert np.array_equal(x[:-1], f["x"])
            assert room.shape[:2] == power.shape == x.shape[:2] == (16,8)
            assert all(np.isfinite(a).all() for a in (room,power,x)) and (power>0).all()
            nominal = r["task"] == "nominal" and r["arm"] == "sec"
            if nominal:
                old_path = OLD/"eval"/path.name
                assert sha(old_path) == r["reference"]
                with np.load(old_path) as f:
                    old = np.vstack([f["start_kw"], f["actual_kw"]])
                    assert (old>0).all() and np.isfinite(old).all()
                    assert np.array_equal(x[0], f["x"][0]) and np.array_equal(users, f["target"])
            for i,key in enumerate(panel["keys"]):
                meta = dict(key=key, tag=panel["tag"], size=panel["split"].split("_")[-1],
                            seed=r["seed"], head=panel["head"], task=r["task"], arm=r["arm"])
                margins = room[:, i, users[i]]
                for cut in ("3", "10", "first"):
                    cuts.append(dict(**meta, cut=cut, **observe(margins,power[:,i],x[:,i],cut)))
                if nominal:
                    w = r["w1"][i]
                    assert w["ok"] and w["diss"]>0 and (margins >= -TOL).all()
                    rel = float(np.log(power[-1,i]/w["diss"]))
                    drift.append(dict(**meta, w1_log=rel, tail=int(rel>np.log(1.1)),
                                      **segments(power[:,i], old[:,i])))
    assert len(cuts)==14400 and len(drift)==800
    return cuts, drift


def groups(rows, keys):
    g = defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in keys)].append(r)
    return g


def summarize(rows):
    counts = Counter(r["outcome"] for r in rows)
    active = [r for r in rows if r["outcome"] in HELD]
    eligible = len(rows)-counts["ineligible"]
    result = dict(n=len(rows), eligible=eligible, **{k:counts[k] for k in OUTCOMES})
    result["coverage"] = counts["saved"]/eligible if eligible else None
    for field in ("log_gain","move","net"):
        result[field] = float(np.mean([r[field] for r in active])) if active else None
    result["power_pct"] = float(100*np.expm1(-result["log_gain"])) if active else None
    return result


def paired(rows):
    """Bootstrap by topology, including all conditions of each sampled graph."""
    pairs = groups(rows, ("key","seed","head"))
    members = defaultdict(lambda: np.zeros(6))
    for (key,_,_), pair in pairs.items():
        assert sorted(v["arm"] for v in pair) == ["plain","sec"]
        a,b = sorted(pair,key=lambda v:v["arm"])
        m = members[key]
        if "ineligible" in (a["outcome"],b["outcome"]):
            continue
        m[:3] += (1, int(a["outcome"]=="saved"), int(b["outcome"]=="saved"))
        if a["outcome"] in HELD and b["outcome"] in HELD:
            m[3:] += (1, a["log_gain"], b["log_gain"])
    n = len(members)
    data = np.stack(list(members.values()))
    draws = np.random.default_rng(1214).multinomial(n,np.full(n,1/n),size=5000)
    v = np.vstack([data.sum(axis=0), draws@data])
    both = dict(pairs=len(pairs), topologies=n, common=int(v[0,0]), common_held=int(v[0,3]))
    for col,name in ((0,"coverage_diff_pp"),(3,"power_ratio_change_pct")):
        present = v[:,col] > 0
        if not present[0]:
            both[name] = None
            continue
        d = (v[present,col+2]-v[present,col+1])/v[present,col]
        change = d*100 if col==0 else 100*np.expm1(-d)
        both[name] = dict(value=float(change[0]), valid_draws=len(change)-1,
                          ci=np.quantile(change[1:], [.025,.975]).tolist() if len(change)>1 else None)
    return both


def reduce(cuts, drift):
    stats, split, timing = {}, {}, {}
    for (task,cut), rows in groups(cuts, ("task","cut")).items():
        for keys in ((), ("seed",), ("size","head")):
            for label,batch in groups(rows, keys).items():
                group = "_".join(f"{k}{v}" for k,v in zip(keys,label)) or "all"
                name = f"{task}/T{cut}/{group}" if cut!="first" else f"{task}/first/{group}"
                stats[name] = {arm:summarize(v) for (arm,),v in groups(batch,("arm",)).items()}
                if cut != "first":
                    stats[name]["paired"] = paired(batch)
        if cut == "first":
            for (arm,j), batch in groups(rows, ("arm","j")).items():
                remaining = "never" if j<0 else str(15-j)
                split[f"{task}/{arm}/{remaining}"] = summarize(batch)
    for (size,head), rows in groups(drift, ("size","head")).items():
        for tail_only in (False,True):
            cohort = [r for r in rows if not tail_only or r["tail"]]
            rec = dict(n=len(cohort), tail=sum(r["tail"] for r in cohort))
            if cohort:
                rec["w1_pct"] = float(100*np.expm1(np.mean([r["w1_log"] for r in cohort])))
                for field in ("early","middle","late","total"):
                    x = np.array([r[field] for r in cohort])
                    rec[field] = dict(mean=float(x.mean()), median=float(np.median(x)),
                                      worse=float((x>0).mean()))
            timing[f"{size}{head}/"+("tail" if tail_only else "all")] = rec
    return dict(hold=stats, first_by_remaining=split, nominal=timing)


def save(dest):
    if dest.exists():
        raise FileExistsError(dest)
    cuts,drift = inputs()
    result = reduce(cuts,drift)
    dest.mkdir(parents=True,exist_ok=False)
    digests = {}
    for name,records in (("cuts.csv",cuts),("nominal.csv",drift)):
        with (dest/name).open("x",encoding="utf-8-sig",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
        digests[name] = sha(dest/name)
    result.update(source=sha(Path(__file__)), evaluated=INDEX_SHA, previous=OLD_SHA, files=digests)
    with (dest/"summary.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print("P1a",dest,sha(dest/"summary.json"))


def self_test():
    # Synthetic only. No archive access, learned weights, or evaluation output.
    r = np.full((16,2),-TOL)
    w = np.linspace(2.,1.,16)
    x = np.tile([.5,.5],(16,1))
    x[5] = [.6,.4]
    safe = observe(r,w,x,3)
    assert safe["outcome"]=="saved" and safe["net"]==0 and abs(safe["move"]-.2)<1.e-12
    assert observe(r,w[::-1],x,3)["outcome"]=="flat_or_worse"
    r[4,0] = -1.
    recovered = observe(r,w,x,3)
    assert recovered["outcome"]=="returned" and recovered["first_exit"]==4
    assert recovered["log_gain"] is None and recovered["harmed"]==1
    r[15,1] = -.1
    assert observe(r,w,x,3)["outcome"]=="lost"
    r[:15] = -1.
    assert observe(r,w,x,"first")["j"]==-1
    r[15] = 0
    assert observe(r,w,x,"first")["outcome"]=="ineligible"
    assert abs(segments(w,np.full(16,2.))["total"]-np.log(.5))<1.e-15
    toy = [dict(task="wide",cut="3",key="k",size="id",head=0,seed=0,arm=a,**row)
           for a,row in (("plain",recovered),("sec",safe))]
    result = paired(toy)
    assert result["coverage_diff_pp"]["value"]==100 and result["common_held"]==0
    assert summarize(toy)["coverage"]==.5
    block = [dict(arm=a,seed=i,task="wide",key=f"k{i}",size="id",head=1,cut="10",
                  **observe(np.zeros((16, 2)), pw, x, 10))
             for i in (0,1) for a,pw in (("sec",w),("plain",np.ones(16)))]
    report = reduce(toy+block,[dict(size="id",head=1,w1_log=0.,tail=0,
                                    **segments(w,np.full(16,2.)))])
    pair = report["hold"]["wide/T10/all"]["paired"]
    assert pair["common_held"]==2 and pair["power_ratio_change_pct"]["value"]<0
    assert report["nominal"]["id1/tail"]["n"] == 0
    json.dumps(report,allow_nan=False)
    print("PASS: synthetic P1a contract, no P0 data read.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--self-test", action="store_true")
    action.add_argument("--output", type=Path, help="Run P1a in a new directory")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        save(args.output)
