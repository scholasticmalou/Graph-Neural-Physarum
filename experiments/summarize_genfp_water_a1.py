"""Validate A1 frozen delivery and export separate endpoint / path tables."""

from collections import Counter
import csv
import json
from pathlib import Path
from statistics import fmean, median


OUT=Path("out")
PREFIX="GENFP_WATER_A1_2026-12-12"


def csv_file(name,rows):
    with Path(PREFIX+name+".csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    aggregate={}
    curves,finals=[],[]
    for name in ("balerma","modena","pescara","zhijiang","hanoi"):
        case=json.loads((OUT/f"{name}.json").read_text())
        assert case["adapter"]["lambda_fail"]==0 and case["tol_m"]==1e-4
        assert Counter(r["method"] for r in case["runs"])==dict(probe=2,zero=2,np=2,fsnet=2,unit=1,fixed=1)
        groups={}
        for r in case["runs"]:
            path=r["path"]
            method=r["method"]
            assert not r["calls"]["n1_calls"] and not r["offline_gga"]["n1_calls"]
            assert r["offline_gga"]["nominal_calls"]==len(path)
            if method!="fsnet":
                assert r["last_step"]==15
            else:
                assert 0<=r["last_step"]<=50
            if method in ("np","fsnet") or (method in ("unit","fixed") and name in ("balerma","modena")):
                assert r["matches_archived_material"]
            last=path[-1]
            tag={"city":name,"method":method,"seed":r["seed"]}
            for i,s in enumerate(path):
                assert i==s["t"] and s["service"]==(s["nom_max_deficit"]<=case["tol_m"])
                assert abs(sum(s["material"])-1.)<1e-10
                curves.append({**tag,**{k:v for k,v in s.items() if k!="material"}})
            viable=[s for s in path if s["service"]]
            best=min(viable,key=lambda s:s["total"]) if viable else None
            low=min(path,key=lambda s:s["nom_max_deficit"])
            finals.append(dict(**tag,delivery_step=last["t"],served=last["service"],
                         objective=last["total"],diss_kw=last["nom_diss_kw"],deficit_m=last["nom_max_deficit"],
                         first_service=r["first_service"],best_step=r["best_service"],
                         best_objective=best["total"] if best else None,
                         best_diss_kw=best["nom_diss_kw"] if best else None,
                         least_deficit_m=low["nom_max_deficit"],least_step=low["t"],rebound_pct=r["rebound_pct"]))
            groups.setdefault(method,[]).append(finals[-1])
        aggregate[name]={"heads":case["heads"],"edges":case["edges"],"nodes":case["nodes"],"methods":{}}
        for method,rows in groups.items():
            served=[r for r in rows if r["served"]]
            aggregate[name]["methods"][method]={"served":len(served),"runs":len(rows),
                "mean_served":fmean(r["objective"] for r in served) if served else None,
                "details":rows}
    for hardware in ("cpu","cuda"):
        stats=json.loads((OUT/f"timing_{hardware}.json").read_text())
        for steps in (1,15):
            vals=[s for r in stats["results"] if r["steps"]==steps for s in r["ms"]]
            assert len(vals)==10
            stats[f"pooled_median_ms_{steps}"]=median(vals)
        aggregate[hardware]=stats
    assert len(finals)==50
    csv_file("_TRAJECTORIES",curves)
    csv_file("_ENDPOINTS",finals)
    Path(PREFIX+".json").write_text(json.dumps(aggregate,indent=2,allow_nan=False)+"\n")
    print(len(curves),"states,",len(finals),"deliveries")
    for tag,d in aggregate.items():
        if "methods" in d:
            print(tag,[(m,r["served"],r["mean_served"]) for m,r in d["methods"].items()])
        else:
            print(tag,d["pooled_median_ms_1"],d["pooled_median_ms_15"])


if __name__=="__main__":
    main()
