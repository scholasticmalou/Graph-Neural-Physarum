"""Audit the released tables from states, keeping fixed references and training seeds separate."""
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
import sys

ROOT, RESULTS, ANALYSIS, OUT=map(Path,sys.argv[1:])
OUT.mkdir(exist_ok=True)
TOL=1e-6


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def rows(path):
    with path.open(encoding="utf8") as f:
        yield from csv.DictReader(f)


def write(name,records):
    with (OUT/name).open("x",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def key(r):
    return (r["split"],r["arm"],r["seed"],r["index"],r["side"])


def main():
    doc=read(RESULTS/"results.json")
    post=read(ANALYSIS/"post.json")
    assert post["input"]==sha(ROOT/"synthetic.json")
    for f,h in doc["files"].items():
        assert sha(RESULTS/f)==h
    gates=[read(ROOT/f"gate_{side}.json") for side in ("cpu","cuda")]
    for g in gates:
        assert math.isclose(g["fd"],g["vjp"],rel_tol=1.e-5)
        assert g["contrast"]>g["common"]
        for path,h in g["signature"].items():
            p=ROOT/Path(path).name
            if p.exists():
                assert sha(p)==h
    synthetic=read(ROOT/"synthetic.json")
    assert all(h==sha(ROOT/f) for f,h in synthetic["signature"].items()
               if f.startswith("seal_") or f=="p2_assess.py")
    assert read(ROOT/"anatomy.json")["signature"]==synthetic["signature"]
    batches=0
    for stage in "ABC":
        for name,rec in read(ROOT/f"seal_{stage}.json")["runs"].items():
            assert rec["weights"]==sha(ROOT/name/"e24.pt")
            log=read(ROOT/name/"history.json")
            for r in log:
                assert abs(r["loss"]-r["eff"]-rec["scale"]*r["gap"])<1.e-10
                for item in (r["diag"] or {}).values():
                    assert math.isclose(item["mean"]**2+item["diff"]**2,(item["d"]**2+item["n"]**2)/2,
                                        rel_tol=1e-9,abs_tol=1e-13)
                batches+=1
    assert batches==2688
    paths={key(r):r for r in rows(RESULTS/"paths.csv")}
    steps=defaultdict(list)
    for v in rows(RESULTS/"steps.csv"):
        steps[key(v)].append(v)
    assert len(paths)==len(steps)==6975
    for k,rec in paths.items():
        track=steps[k]
        assert [int(v["t"]) for v in track]==list(range(16))
        good=[float(v["gap"])<=TOL for v in track]
        assert all(ok==(int(v["unmet"])==0) for ok,v in zip(good,track))
        assert "".join(str(int(v)) for v in good)==rec["states"]
        assert int(rec["ok"])==good[15]
        first=good.index(True) if any(good) else -1
        assert int(rec["first"])==first and int(rec["held"])==(all(good[first:]) if first>=0 else False)
        assert abs(float(rec["move"])-sum(float(v["move"]) for v in track))<1e-9
        assert abs(float(rec["area"])-sum(float(v["gap"]) for v in track[1:]))<1e-7
        assert int(rec["best_t"])==min((i for i in range(16) if good[i]),
                                   key=lambda i:float(track[i]["objective"]),default=-1)
        for t,col in ((1,"win1"),(15,"win")):
            assert int(rec[col])==(good[t] and float(track[t]["power"])<float(track[0]["power"])*(1.-1e-8))
    pair_counts=defaultdict(list)
    for k,r in paths.items():
        split,arm,seed,idx,side=k
        if side!="D" or split not in ("id_24","ood_42"):
            continue
        n=paths[(split,arm,seed,idx,"N")]
        pair_counts[arm].append([int(r[name])*int(n[name]) for name in ("win1","win","ok")])
    for a,records in pair_counts.items():
        group=(doc["unit_pairs"]["main"] if a=="unit" else doc["scores"]["main/pair/"+a+"/all"])
        assert [sum(v) for v in zip(*records)]==[group[k] for k in ("own1","own15","both15")]
    actual=read(ROOT/"events.json")
    assert len(actual["rows"])==sum(actual["counts"])==188
    assert len(synthetic["setup"]["event_id_24"]["events"])==47
    assert len(synthetic["setup"]["event_ood_42"]["events"])==32
    real=[v for k,v in paths.items() if k[0]=="real"]
    write("real.csv",real)
    write("real_steps.csv",[v for k,seq in steps.items() if k[0]=="real" for v in seq])
    flat=[]
    for label,r in sorted(doc["scores"].items()):
        part,side,arm,s=label.split("/")
        if side!="pair":
            flat.append(dict(split=part,side=side,arm=arm,seed=s,**r))
    write("scores.csv",flat)
    data=dict(synthetic=sha(ROOT/"synthetic.json"),real=sha(ROOT/"anatomy.json"),
              table=sha(RESULTS/"results.json"),post=sha(ANALYSIS/"post.json"),
              mixed=sha(ANALYSIS/"mixed.json"),updates=batches,paths=len(paths),steps=len(steps)*16,
              paired=len(list(rows(RESULTS/"pairs.csv"))),script=sha(Path(__file__)))
    print(data)
    with (OUT/"check.json").open("x") as f:
        json.dump(data,f,indent=1)


if __name__=="__main__":
    main()
