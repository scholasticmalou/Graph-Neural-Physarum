"""Audit reusable C4 baselines using paid, verified deliveries; never refit or rescore a model."""
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


OUT=Path("archive/genfp_baseline_coverage_20261217")
U16=Path("archive/genfp_external_admission_20261216")
U17=Path("archive/genfp_external_transfer_20261216")
U18=Path("archive/genfp_external_matrix_20261216")
WIRELESS=Path("archive/genfp_c4_wireless_external_20261217")
PINS={
    U16/"water_full.csv.gz":"c85ccd0183c0dc488be5e5a2000c4e24468eff3bd95f4df06122038ae251c7c7",
    U16/"micro_full.csv.gz":"3db10caec9025bd6cfc0c70701e8c3a2709e8955d4fd8f88e44d5e9097f889da",
    U16/"matched.csv.gz":"37f7c771196e9af547cbf936440f7b7eecb8691906ff43390e3e20932570a6bf",
    U17/"paired.csv.gz":"458426b64095152a11bc5888a1722865c7a3654b8c930703dfe86964a47b4866",
    U17/"lattice/lattice.csv":"f88088abd1d1d285bc0e37c2544e0372bd6e330874dee64d04caa4407ab53b1c",
    U18/"paired.csv.gz":"9f9aac92162e866c0b2959663f66dded1b3ce46ca0e8d5455543757d2396cb7f",
    U18/"matrix.csv":"72fb594d19b82cd723054ce1386085fb39e8a2500cdf22338c78679beeca72bb",
    U18/"fs_micro.csv":"1b582d10622623d5e11078eac2eef25529b90a0359823b0dbeef1c92658d806d",
    Path("archive/genfp_linear_metrics_20261216/designs.csv.gz"):
        "ae0d927fb612758c0c6c760e256512be2b9d84fc5ddc4f30bd0a01ad5939f2e1",
    Path("archive/genfp_linear_stress_20261216/delivery.csv"):
        "f74cd956e710800c0751cbf90e24b1c055461bf7cf7133a670ed693799805662",
}
SERVICE=Path("archive/genfp_service_stress_20261216")
for domain in ("heat","micro","water"):
    for group in ("synthetic","stress"):
        src=SERVICE/f"{domain}_{group}"
        PINS[src/"delivery.csv"]=json.loads((src/"complete.json").read_bytes())["files"]["delivery.csv"]


def digest(f):
    return sha256(f.read_bytes()).hexdigest()


def rows(f):
    with (gzip.open(f,"rt") if f.suffix==".gz" else f.open()) as stream:
        yield from csv.DictReader(stream)


def save(name,data):
    with (OUT/name).open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=data[0].keys())
        w.writeheader()
        w.writerows(data)


def selected(f,cut="full"):
    for v in rows(f):
        if (v.get("selection",v.get("rule"))=="best" and v.get("cut",v.get("budget"))==cut
                and v.get("phase")!="val"):
            yield v


def state(r,prefix=""):
    ok=r[prefix+"ok"]=="True"
    win=r[prefix+"win"]=="True"
    cost=float(r[prefix+"cost"]) if ok else None
    assert not win or ok
    assert not ok or np.isfinite(cost)
    return ok,win,cost


def identical(a,b):
    return a[:2]==b[:2] and (not a[0] or np.isclose(a[2],b[2],rtol=1e-8,atol=1e-9))


def initially_ok(r):
    values=[r[k] for k in ("initial","initial_ok","feasible0") if k in r]
    assert values and all(v in ("0","1","True","False") for v in values)
    flags={v in ("1","True") for v in values}
    assert len(flags)==1
    return flags.pop()


def transport():
    book={}
    def add(r,m,seed,value,source):
        cap=31 if r["task"] in ("T-radiation","W-unequal") else 16
        phase=r.get("phase","public")
        initial=initially_ok(r)
        key=phase,r["task"],r["case"],m,str(seed)
        if key in book:
            old=book[key]
            assert seed=="-" and old["graph"]==r["graph"] and old["initial"]==initial
            assert identical((old["ok"],old["success"],old["cost"]),value)
            return
        book[key]=dict(phase=phase,task=r["task"],graph=r["graph"],case=r["case"],
                       method=m,seed=seed,cap=cap,initial=initial,ok=value[0],
                       success=value[1],cost=value[2],source=source)

    # Use U15's cost coordinates, in particular the normalized endpoint scores.
    for f in PINS:
        if not (f.name=="designs.csv.gz" or f.parent.name.endswith("_synthetic")):
            continue
        for v in selected(f,"16" if f.name=="designs.csv.gz" else "full"):
            v["win"]=v.get("success",v.get("win"))
            m=v["method"]
            add(v,"shared-v1" if m.startswith("shared") else m,
                m[-1] if m.startswith("shared") else "-",state(v),"U15")

    def check(v,method,seed,point):
        key=v.get("phase","public"),v["task"],v["case"],method,seed
        d=book[key]
        assert d["graph"]==v["graph"] and d["initial"]==initially_ok(v)
        assert identical((d["ok"],d["success"],d["cost"]),point),key

    for v in selected(U16/"matched.csv.gz"):
        for m in ("MD","BT"):
            check(v,m,"-",state(v,m+"_"))
        for seed in "01":
            check(v,"shared-v1",seed,state(v,"shared"+seed+"_"))
        add(v,"elastic-SQP","-",state(v),"U16")
    for v in selected(U16/"water_full.csv.gz"):
        if v["phase"]=="fresh":
            for m in ("MD","BT"):
                add(v,m,"-",state(v,m+"_"),"U16")
            add(v,"shared-v1",v["seed"],state(v,"shared_"),"U16")
        add(v,"FSNet",v["seed"],state(v),"U16")
    for v in selected(U17/"paired.csv.gz"):
        m="one-shot" if v["task"] in ("L-power","L-function-plain") else "FSNet"
        add(v,m,v["seed"],state(v),"U17")
    for v in selected(U18/"paired.csv.gz"):
        seed=v["seed"]
        check(v,"shared-v1",seed,state(v,"shared_"))
        if v["task"].startswith("M-"):
            add(v,"FSNet",seed,state(v,"fs_"),"U18")
        else:
            check(v,"FSNet",seed,state(v,"fs_"))
        add(v,"PDL",seed,state(v,"pdl_"),"U18")
        assert max(int(v["fs_calls"]),int(v["pdl_calls"]))<=int(v["shared_total"])
    assert len({k[:3] for k in book})==1799
    return list(book.values())


def summarize(ledger):
    groups=defaultdict(list)
    for d in ledger:
        groups[d["phase"],d["task"],d["method"]].append(d)
    table=[]
    for (phase,task,method),items in sorted(groups.items()):
        seeds=sorted({d["seed"] for d in items})
        cases={d["case"] for d in groups[phase,task,"shared-v1"]}
        assert len(items)==len(cases)*len(seeds)
        assert cases=={d["case"] for d in items}
        for seed in (["both"]+seeds if len(seeds)==2 else seeds):
            x=[d for d in items if seed=="both" or d["seed"]==seed]
            assert cases=={d["case"] for d in x}
            table.append(dict(phase=phase,task=task,method=method,seed=seed,cap=x[0]["cap"],
                 configs=len(cases),graphs=len({d["graph"] for d in x}),readings=len(x),
                 feasible=sum(d["ok"] for d in x),success=sum(d["success"] for d in x),
                 deficit=sum(not d["initial"] for d in x),
                 recover=sum(d["ok"] and not d["initial"] for d in x),source=items[0]["source"]))
    lookup={(r["phase"],r["task"],r["method"]):r for r in table if r["seed"] in ("both","-")}
    names={"GenFP":"shared-v1","predictor":"one-shot","SQP":"elastic-SQP"}
    checked=0
    for r in selected(U18/"matrix.csv"):
        v=lookup[r["phase"],r["task"],names.get(r["method"],r["method"])]
        for k in ("configs","readings","success","feasible","deficit","recover"):
            assert v[k]==int(r[k]),(v,r,k)
        checked+=1
    assert checked==len(lookup)==66
    save("transport.csv",table)
    for method in ("shared-v1","FSNet","PDL","MD","BT","elastic-SQP"):
        by=defaultdict(dict)
        for task in ("M-D","M-N"):
            for d in groups["public",task,method]:
                row=by[d["graph"],d["seed"]]
                assert task not in row
                row[task]=d["success"]
        assert all(len(a)==2 for a in by.values())
        yield dict(method=method,n=len(by),joint=sum(all(a.values()) for a in by.values()))


def references():
    # Separate extended horizons and mismatch controls from the common-cap comparison.
    ext=[]
    for name,cut in (("micro_full.csv.gz","8"),("water_full.csv.gz","native")):
        groups=defaultdict(list)
        for r in selected(U16/name,cut):
            groups[r["phase"],r["task"]].append(r)
        for (phase,task),g in sorted(groups.items()):
            ext.append(dict(method=g[0]["label"],phase=phase,task=task,setting=cut,
                            n=len(g),ok=sum(state(d)[0] for d in g),win=sum(state(d)[1] for d in g)))
    event=[d for d in rows(U18/"fs_micro.csv") if d["task"]=="M-event"]
    assert len(event)==446 and sum(v["16_best"]=="True" for v in event)==361
    native=sum(d["native_best"]=="True" for d in event)
    ext.append(dict(method="FSNet",phase="public",task="M-event",setting="native",
                    n=len(event),ok=native,win=native))
    save("separate.csv",ext)
    lattice=defaultdict(dict)
    for r in rows(U17/"lattice/lattice.csv"):
        if int(r["start"])>0:
            lattice[r["label"],r["start"]][r["solver"]]=float(r["best_ratio"])
    assert len(lattice)==72
    wins=sum(v["GenFP"+s]<v["BM"] for v in lattice.values() for s in "01")
    assert all(v["GenFP"+s]!=v["BM"] for v in lattice.values() for s in "01")
    return dict(pairs=len(lattice)*2,shared_wins=wins)


def compare(ledger):
    """Compare costs on joint deliveries only, averaging within base graph first."""
    data=defaultdict(dict)
    for d in ledger:
        k=d["phase"],d["task"],d["method"]
        data[k][d["case"],d["seed"]]=d
    output=[]
    for (phase,task,method),other in sorted(data.items()):
        if method=="shared-v1":
            continue
        diffs=defaultdict(list)
        yes=no=0
        additive=task.startswith("L-function") or task=="T-radiation"
        for (case,seed),x in data[phase,task,"shared-v1"].items():
            y=other.get((case,seed)) or other[case,"-"]
            assert (x["graph"],x["initial"],x["cap"])==(y["graph"],y["initial"],y["cap"])
            if x["ok"] and y["ok"]:
                a,b=x["cost"],y["cost"]
                if not additive:
                    assert a>0 and b>0
                diffs[x["graph"]].append(a-b if additive else np.log(a/b))
            yes+=x["ok"] and not y["ok"]
            no+=y["ok"] and not x["ok"]
        delta=None
        if diffs:
            delta=np.mean([np.mean(x) for x in diffs.values()])
            if not additive:
                delta=100*np.expm1(delta)
        output.append(dict(phase=phase,task=task,against=method,
                           common=sum(map(len,diffs.values())),graphs=len(diffs),
                           shared_only=yes,other_only=no,shared_minus_other=delta,
                           unit="K" if task=="T-radiation" else "J_score" if additive else "percent"))
    return output


def stress():
    output=[]
    for f in PINS:
        if f.name!="delivery.csv" or f.parent.name.endswith("synthetic"):
            continue
        groups=defaultdict(list)
        for d in selected(f,"16" if "linear" in str(f) else "full"):
            groups[d["task"],d["method"]].append(d)
        for (task,method),g in sorted(groups.items()):
            output.append(dict(panel=f.parent.name,task=task,method=method,n=len(g),
                sources=len({r.get("cluster",r["graph"]) for r in g}),
                eligible=sum(d["ok"]=="True" for d in g),
                success=sum(d.get("win",d.get("success"))=="True" for d in g)))
    save("development.csv",output)


def lp_audit():
    record=json.loads((OUT/"lp_gate.json").read_text())
    assert digest(Path(__file__).with_name("lp_admission.py"))==record["script"]
    assert digest(Path("experiments/protocols/GENFP_BASELINE_COVERAGE_2026-12-17.md"))==record["protocol"]
    for f,value in record["files"].items():
        assert digest(OUT/f)==value
    grouped=defaultdict(list)
    with np.load(OUT/"lp_solutions.npz") as file:
        for r in rows(OUT/"lp_cases.csv"):
            case=r["case"]
            pack=r["task"]=="packing"
            a,x,y=[file[case+"/"+s] for s in ("A","x","dual")]
            assert sha256(a.tobytes()).hexdigest()==r["matrix"]
            assert abs(x.sum()-y.sum())<=1e-7
            z=file[case+"/z"+r["cut"]]
            for mat,p,t in ((a,x,pack),(a.T,y,not pack),(a,z,pack)):
                assert p.min()>=-1e-7 and ((mat@p-1)*(1 if t else -1)).max()<=1e-7
            np.testing.assert_allclose(abs(z.sum()/x.sum()-1),float(r["relative_gap"]),atol=1e-12)
            grouped[r["task"],int(r["cut"])].append(float(r["relative_gap"]))
    table=[]
    for (task,cut),g in sorted(grouped.items()):
        assert len(g)==100
        table.append(dict(task=task,cut=cut,n=len(g),mean_gap_pct=100*np.mean(g),
            within1=sum(x<=.01 for x in g),within5=sum(x<=.05 for x in g),within10=sum(x<=.1 for x in g)))
    save("lp_summary.csv",table)


def main():
    for path,pin in PINS.items():
        assert digest(path)==pin,path
    wireless=json.loads((WIRELESS/"manifest.json").read_text())
    for name,value in wireless["files"].items():
        assert digest(WIRELESS/name)==value,name
    data=transport()
    save("ledger.csv",data)
    save("dn.csv",list(summarize(data)))
    save("common_cost.csv",compare(data))
    bm=references()
    stress()
    lp_audit()
    report=dict(script=digest(Path(__file__)),rows=len(data),bm=bm,wireless=digest(WIRELESS/"manifest.json"),
                sources={str(p.as_posix()):v for p,v in PINS.items()},
                artifacts={f.name:digest(f) for f in sorted(OUT.iterdir()) if f.name!="coverage.json"})
    (OUT/"coverage.json").write_text(json.dumps(report,indent=2))
    print(len(data),"transport rows audited;",bm,";",len(wireless["files"]),"C4-W files")


if __name__=="__main__":
    main()
