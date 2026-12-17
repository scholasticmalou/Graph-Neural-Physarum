"""Validate frozen fork traces and aggregate by task, fork time and base instance."""
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from .equal_future import report
from .prepare_c3 import digest
from .report_c3 import save

ROOT = Path("archive/genfp_c4_fork_20261217")
ARCH = Path("archive/genfp_c3_dist_20261217")
OLD = Path("archive/genfp_coordination_c3_20261217")
PROTOCOL = Path("experiments/protocols/GENFP_C4_FORK_2026-12-17.md")
HERE = Path(__file__).parent


def read(path):
    return json.loads(path.read_bytes())


def verify(z):
    np.testing.assert_allclose(z["length"][0],z["length"][1],atol=1e-9,rtol=0.)
    assert np.isfinite(z["cost"]).all() and (z["length"]>=0).all()
    for key,t in (("start_gap",1),("end_gap",-1)):
        g = z[key]
        tol = z["tol"]
        ok = (g<=tol).all(-1)
        np.testing.assert_array_equal(ok,z["ok"][:,:,t])
        harm = ((g-g[::-1]>tol)|((g>tol)&(g[::-1]<=tol))).any(-1)
        cost = z["cost"][:,:,t]
        dom = ~harm & (cost+z["eps"]<cost[::-1])
        np.testing.assert_array_equal(dom,z["dom"][:,:,t])
    np.testing.assert_array_equal(z["bad"]==0,z["ok"])
    assert (z["first"]>=-1e-9).all() and (z["last"]>=-1e-9).all()


def records():
    base = read(ROOT/"base.json")
    assert base["script"]==digest(HERE/"fork_baseline.py")
    assert base["sha"]==digest(ROOT/"base.npz")
    with np.load(ROOT/"base.npz") as f:
        original = dict(f)
    clusters = read(Path("archive/genfp_linear_stress_20261216/inputs.json"))["records"]
    mapping = {}
    with Path("archive/genfp_shared_tasks_20261216/cases.csv").open() as src:
        for r in csv.DictReader(src):
            mapping[r["case"]] = r
    pin = read(ROOT/"gate.json")
    for path, value in pin.items():
        if path.endswith("models/manifest.json"):
            continue
        file = HERE/Path(path).name if path.endswith(".py") else Path(path)
        assert digest(file)==value, file
    for mode in ("real","synthetic"):
        assert read(ROOT/(mode+".json"))["pin"]==pin
    for source in ("wireless","linear","micro","linear_real","micro_real"):
        for f in sorted((ROOT/source).glob("*.json")):
            doc = read(f)
            radio = source=="wireless"
            raw = f.with_suffix(".npz")
            if radio:
                meta = doc["meta"]
                assert meta["protocol"]==digest(PROTOCOL)
                assert meta["script"]==digest(HERE/"fork_wireless.py")
                assert meta["common"]==digest(HERE/"equal_future.py")
                assert meta["weight"]==digest(ARCH/f"distributed/credit_{meta['seed']}/last.pt")
                assert meta["inputs"]==digest(OLD/f"data/{meta['panel']}.npz")
                assert meta["archive"]==digest(ARCH/f"marginal/{f.stem}.npz")
            else:
                meta = doc
                assert doc["pin"]==pin
                mode = "real" if source.endswith("real") else "synthetic"
                assert doc["bill"]==read(ROOT/(mode+".json"))["jobs"][f.stem]
            assert digest(raw)==meta["sha"]
            cached = {}
            if source in ("linear","micro"):
                extra = ROOT/"free"/f.name
                info = read(extra)
                assert info["script"]==digest(HERE/"free_follow.py")
                assert info["sha"]==digest(extra.with_suffix(".npz")) and info["parent"]==meta["sha"]
                with np.load(extra.with_suffix(".npz")) as fp:
                    cached = dict(fp)
            blocks = defaultdict(list)
            for r in doc["rows"]:
                key = str(r["t"]) if radio else f"{r['block']}/{r['seed']}/{r['t']}"
                blocks[key].append(r)
            with np.load(raw) as fp:
                data = dict(fp)
            if not radio:
                for key,arr in data.items():
                    if key.endswith("/0/1/first"):
                        np.testing.assert_array_equal(arr,data[key.replace("/0/1/first","/1/1/first")])
            for key, rows in blocks.items():
                prefix = key+"/"
                z = {k[len(prefix):]:v for k,v in data.items() if k.startswith(prefix)}
                verify(z)
                for row, rec in zip(rows,report(z),strict=True):
                    # Wireless logs use a chunk-local row alongside the global draw.
                    if radio:
                        assert row["row"] == row["draw"] % 64
                        row["row"] = row["draw"]
                    assert all(rec[k]==row[k] for k in rec)
                    i = row["row"]
                    a = row["early"]
                    t = row["t"]
                    score = z["cost"][:,i]
                    eps = z["eps"][i]
                    if radio:
                        row.update(task="W-feasible" if row["possible"] else "W-infeasible",
                                   graph=str(row["draw"]),case=str(row["draw"]))
                        assert np.array_equal(z["locks"][:,i]==16,z["ok"][:,i,-1])
                        free = -z["free_rate"][:,i],z["free_last"][:,i]
                    else:
                        if source=="linear_real":
                            row["graph"] = clusters[row["graph"]]["cluster"]
                        if source in ("linear","micro"):
                            assert row["graph"]==mapping[row["case"]]["graph"]
                        free = None
                        if t==1 and cached:
                            track = cached[prefix+"track"][:,i]
                            free = track[:,-1,0],track[:,-1,1]>0
                            np.testing.assert_allclose(track[:,0,0],score[:,1],atol=1e-8)
                            source_key = f.stem+"/"+row["block"]+"/"+str(row["seed"])+"/"
                            raw = original[source_key+"volume"][i]
                            v = z["length"][0,i,0]
                            j = row["seed"]
                            assert v<=raw+1e-10
                            prior = original[source_key+"cost"][:,i]
                            good = original[source_key+"ok"][:,i]
                            if abs(raw-v)<1.e-12:
                                np.testing.assert_allclose(track[j,:,0],prior[1:],rtol=1.e-7,atol=1.e-8)
                                np.testing.assert_array_equal(track[j,:,1],good[1:])
                            row.update(raw_first=raw,aligned_first=v,raw_last=int(good[-1]),
                                       raw_cost=prior[-1])
                    valid = a>=0
                    both = valid and row["common"]
                    w = max(0,a)
                    # Mixed costs are compared in their native dimensionless units.
                    ratio = row["task"] not in ("L-function-guard","L-function-plain","function") and not radio
                    def improvement(j):
                        old,new = score[1-w,j], score[w,j]
                        return 100*(1-new/old) if ratio else old-new
                    checkpoints = [1,2,3,5,-1]
                    margins = score[0]-score[1]
                    subset = np.all(z["ok"][:,i,checkpoints]) and np.all(abs(margins[checkpoints])>eps)
                    row.update(now_gain=improvement(1) if valid else None,
                               last_gain=improvement(-1) if both else None,
                               selected=valid,eligible=both,horizon=bool(subset))
                    for j in checkpoints[:-1]:
                        row["match"+str(j)] = int(margins[j]*margins[-1]>0) if subset else None
                    if free is not None:
                        c,ok = free
                        row.update(own0=int(ok[0]),own1=int(ok[1]),
                                   open_cost0=c[0],open_cost1=c[1],
                                   open_best=0 if c[0]+eps<c[1] else 1 if c[1]+eps<c[0] else -1)
                        row.update(free_common=int(valid and ok.all()),
                                   free_flip=int(valid and ok.all() and c[w]>c[1-w]+eps),
                                   free_lost=int(valid and not ok[w] and ok[1-w]),
                                   free_gained=int(valid and ok[w] and not ok[1-w]))
                    if radio:
                        row.update(initial_better=score[0,1]-score[1,1],final_better=score[0,-1]-score[1,-1],
                                   free_better=free[0][0]-free[0][1],
                                   gap_delta=z["end_gap"][1,i].mean()-z["end_gap"][0,i].mean(),
                                   fatal=int(row["lost"] and row["lock1"]==t))
                    yield row


def cross_check(data):
    # At T1 the two materials being compared are identical across continuations.
    # Later cuts do not satisfy that condition: their prefixes depend on the driver.
    cases = defaultdict(dict)
    for row in data:
        if row["t"]==1 and row["source"] not in ("valid","train"):
            cases[row["case"]][row["seed"]]=row
    for key,pair in cases.items():
        assert set(pair)=={0,1}
        a,b = pair[0],pair[1]
        assert a["early"]==b["early"]
        for mode in (("equal","free") if "open_best" in a else ("equal",)):
            wins = []
            benefit = []
            for s,row in enumerate((a,b)):
                k = "own" if mode=="free" else "last"
                price = "open_cost" if mode=="free" else "cost"
                c = [row[price+str(i)] for i in (0,1)]
                active = [row[k+str(i)] for i in (0,1)]
                if all(active):
                    if mode=="free":
                        winner = row["open_best"]
                    elif row["cost_flip"]:
                        winner = 1-a["early"]
                    elif row["cost_held"]:
                        winner = a["early"]
                    else:
                        winner = -1
                    wins.append(winner)
                    benefit.append(c[s]-c[1-s] if "function" in a["task"] else 100*(1-c[1-s]/c[s]))
            group = "no_early" if a["early"]<0 else "service" if len(wins)<2 else (
                "tie" if -1 in wins else "self" if wins==[0,1] else "other" if wins==[1,0]
                else "both_keep" if wins[0]==a["early"] else "both_flip")
            yield dict(panel=a["source"],task=a["task"],case=key,graph=a["graph"],
                       mode=mode,group=group,early=a["early"],
                       swapping_gain=np.mean(benefit) if len(wins)==2 and a["early"]>=0 else None)


def clustered(rows,key):
    block = defaultdict(list)
    for r in rows:
        if r.get(key) is not None:
            block[r["graph"]].append(r[key])
    if not block:
        return {}
    v = np.array([np.mean(x) for x in block.values()])
    rng = np.random.default_rng(1731010)
    means = [rng.choice(v,(250,len(v))).mean(1) for _ in range(20)]
    lo,hi = np.quantile(means,[.025,.975])
    return {key:float(v.mean()),key+"_lo":float(lo),key+"_hi":float(hi)}


def write(file, rows):
    names = list(dict.fromkeys(k for row in rows for k in row))
    save(ROOT/file,[{k:r.get(k) for k in names} for r in rows])


def amount(rows):
    for task in sorted({r["task"] for r in rows if "raw_cost" in r}):
        all_rows = [r for r in rows if "raw_cost" in r and r["task"]==task]
        values=[]
        ok = np.zeros(3,dtype=int)
        for r in all_rows:
            s = r["seed"]
            masks = [r["raw_last"],r[f"own{s}"],r[f"own{1-s}"]]
            ok += masks
            if all(masks):
                a,b,c = r["raw_cost"],r[f"open_cost{s}"],r[f"open_cost{1-s}"]
                denom = 1. if "function" in task else a/100.
                values.append(dict(graph=r["graph"],shrink=(a-b)/denom,
                                   direction=(b-c)/denom,total=(a-c)/denom))
        line=dict(task=task,n=len(all_rows),raw=ok[0],scaled=ok[1],swap=ok[2],
                  common=len(values),same=sum(abs(r["raw_first"]-r["aligned_first"])<1.e-12
                                              for r in all_rows))
        for key in ("shrink","direction","total"):
            line.update(clustered(values,key))
        if values:
            assert abs(line["total"]-line["shrink"]-line["direction"])<1.e-10
        yield line


def summarize(groups):
    for (src,task,t),items in sorted(groups.items()):
        row = dict(panel=src,task=task,t=t,n=len(items),graphs=len({r["graph"] for r in items}))
        for field in ("selected","tie","eligible","reverse","cost_flip","cost_held","lost","gained",
                      "horizon","match1","match2","match3","match5","free_common","free_flip",
                      "free_lost","free_gained","fatal"):
            if field in items[0]:
                row[field]=sum(int(r[field] or 0) for r in items)
        for k in ("lost","reverse","cost_flip"):
            counts = defaultdict(set)
            for r in items:
                if r[k]:
                    counts[r["case"]].add(r["seed"])
            row[k+"_graphs"] = len({r["graph"] for r in items if r[k]})
            row[k+"_both"] = sum(len(v)==2 for v in counts.values())
        row.update(clustered(items,"last_gain"))
        row.update(clustered(items,"now_gain"))
        neg = [abs(r["last_gain"]) for r in items if r["cost_flip"]]
        row["median_flip"] = np.median(neg) if neg else None
        if src in ("valid","train"):
            for key in ("initial_better","final_better","free_better","gap_delta"):
                row.update(clustered(items,key))
        yield row


def four_way(data):
    subset = {}
    for row in data:
        if row["task"] in ("L-power","M-M") and row["t"]==1 and row["seed"]==0:
            subset[row["name"],row["block"],row["row"]]=row
    samples=[]
    for path in sorted((ROOT/"four").glob("*.json")):
        info=read(path)
        assert digest(path.with_suffix(".npz"))==info["sha"]
        assert info["script"]==digest(HERE/"four_way.py")
        parent="linear" if path.stem.startswith("elec") else "micro"
        assert digest(ROOT/parent/(path.stem+".npz"))==info["origin"]
        with np.load(path.with_suffix(".npz")) as fp:
            for key in fp.files:
                if not key.endswith("/state"):
                    continue
                block=key[:-6]
                values=fp[key]
                v=fp[block+"/volume"]
                assert abs(v-v[0]).max()<1.e-9 and np.isfinite(values).all()
                np.testing.assert_allclose(values[:2,:,0],values[2:,:,0],atol=1.e-9)
                for i in range(values.shape[1]):
                    r=subset.pop((path.stem,block,i))
                    summary=dict(task=r["task"],case=r["case"],graph=r["graph"],
                                 volume=v[0,i].sum(),early=r["early"])
                    for j in range(4):
                        suffix=str(j//2)+str(j%2)
                        cost,ok,gap=values[j,i].T
                        summary["cost"+suffix]=cost[-1]
                        summary["ok"+suffix]=int(ok[-1])
                        summary["gap"+suffix]=gap[-1]
                        summary["held"+suffix]=int(ok.all())
                    samples.append(summary)
    assert not subset and len(samples)==328
    write("four.csv",samples)


def distance_check():
    record = read(ROOT/"distance.json")
    assert digest(HERE/"fork_distance.py")==record["source"]
    for k,pin in record["hashes"].items():
        assert digest(ROOT/"four"/(k+".npz"))==pin
    by_case = {}
    with (ROOT/"four.csv").open() as f:
        for item in csv.DictReader(f):
            by_case[item["case"]]=item
    with np.load(ROOT/"base.npz") as file:
        original=dict(file)
    groups = defaultdict(list)
    for row in record["rows"]:
        name,block,i = row["case"].split("/")
        s = row["seed"]
        key = f"{name}/{block}/{s}/"
        cost = original[key+"cost"][:,int(i)]
        ok = original[key+"ok"][:,int(i)]
        assert ok[0]
        assert int(ok[-1])==row["full_ok"]
        assert row["four_ok"]==int(by_case[row["case"]][f"ok{s}{s}"])
        np.testing.assert_allclose(row["four_cost"],float(by_case[row["case"]][f"cost{s}{s}"]))
        if row["comparable"]:
            assert abs(row["target"]-row["spent"])<1.e-9
        before_loss = np.logical_and.accumulate(ok)
        row.update(held=int(ok.all()),best=cost[ok].min(),safe_best=cost[before_loss].min(),
                   best_good=int(cost[ok].min()<cost[0]*(1.-1.e-8)),
                   safe_good=int(cost[before_loss].min()<cost[0]*(1.-1.e-8)),
                   fraction=row["target"]/row["full_volume"])
        groups[row["task"],s].append(row)
    assert sum(map(len,groups.values()))==656
    items = []
    for (task,s),all_rows in sorted(groups.items()):
        matched=[r for r in all_rows if r["comparable"]]
        common=[r for r in matched if r["four_ok"] and r["stop_ok"]]
        for r in common:
            r["saving"] = 100*(1-r["four_cost"]/r["stop_cost"])
        info = dict(task=task,seed=s,n=len(all_rows),matched=len(matched),
                    common=len(common),fraction=np.median([r["fraction"] for r in all_rows]),
                    at=np.median([r["at"] for r in matched]),
                    flow_only=sum(r["four_ok"] and not r["stop_ok"] for r in matched),
                    stop_only=sum(r["stop_ok"] and not r["four_ok"] for r in matched))
        for key in ("held","best_good","safe_good","full_ok","four_ok"):
            info[key]=sum(r[key] for r in all_rows)
        for key in ("full_ok","stop_ok","four_ok"):
            info["paired_"+key]=sum(r[key] for r in matched)
        info.update(clustered(common,"saving"))
        items.append(info)
    write("volume.csv",items)
    write("volume_examples.csv",record["rows"])


def main():
    data = list(records())
    assert len(data)==5660+790+4608
    assert len({(r["source"],r["case"],r["t"],r["seed"]) for r in data})==len(data)
    groups = defaultdict(list)
    for row in data:
        groups[row["source"],row["task"],row["t"]].append(row)
        if row["source"] in ("valid","train"):
            groups[row["source"],"W-full",row["t"]].append(row)
    write("cases.csv",data)
    write("summary.csv",list(summarize(groups)))
    cross = list(cross_check(data))
    write("continuation.csv",cross)
    block = defaultdict(list)
    for row in cross:
        block[row["task"],row["mode"]].append(row)
    totals = []
    for (task,mode),v in sorted(block.items()):
        line = dict(task=task,mode=mode,n=len(v))
        for tag in ("no_early","service","tie","self","other","both_keep","both_flip"):
            line[tag] = sum(x["group"]==tag for x in v)
        line.update(clustered(v,"swapping_gain"))
        totals.append(line)
    write("cross.csv",totals)
    write("amount.csv",list(amount(data)))
    four_way(data)
    distance_check()
    (ROOT/"report.json").write_text(json.dumps(dict(rows=len(data),protocol=digest(PROTOCOL),
        analyzer=digest(Path(__file__)), files={n:digest(ROOT/n) for n in
            ("summary.csv","cases.csv","continuation.csv","cross.csv","amount.csv","four.csv",
             "volume.csv","volume_examples.csv")}),
        indent=2))
    print("verified",len(data),"paired suffixes")


if __name__=="__main__":
    main()
