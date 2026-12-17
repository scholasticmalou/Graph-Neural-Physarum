"""Verify serialized water designs and compute delivery-first paired tables (lambda_fail=0)."""
from collections import defaultdict
from pathlib import Path
from statistics import median, fmean
import math
import numpy as np
import torch
from evaluate_genfp_water_a1 import real
from formal_water_score import lock, CITIES, METHODS, PANEL, TOL, comp, t, metric, batch_fingerprint, sha256_file
from formal_summary import save

NAME="GENFP_FORMAL_WATER_2026-12-14"
SPLITS=("normal_id","normal_ood","id","ood","city")
OUT=Path("eval")


def verify():
    cohort=defaultdict(dict)
    raw={}
    audit={}
    for s in (0,1):
        data=t.read(OUT/f"raw{s}.json")
        assert data["weights"]==t.read(f"fs{s}/done.json")["weights"]
        for r in data["rows"]:
            raw[r["task"],r["key"],r["head"],s]=r
        for m in METHODS:
            _,digest=lock(m,s)
            for panel in SPLITS:
                stem=OUT/f"{m}{s}_{panel}"
                payload=t.read(stem.with_suffix(".json"))
                assert payload["method"]==m and payload["seed"]==s and payload["weights"]==digest
                assert payload["code"]==sha256_file(t.ROOT/"formal_water_score.py") and payload["panel"]==PANEL
                assert payload["designs"]==sha256_file(stem.with_suffix(".pt"))
                audit[str(stem)]=dict(result=sha256_file(stem.with_suffix(".json")),material=payload["designs"],
                                       weights=digest)
                ys=torch.load(stem.with_suffix(".pt"),weights_only=True)
                for r,y in zip(payload["records"],ys,strict=True):
                    k=r["task"],r["key"],r["head"],s
                    assert m not in cohort[k]
                    cohort[k][m]=(dict(r,method=m,seed=s,weight=digest),y)
    assert len(cohort)==490 and len(raw)==480
    records=[]
    def check(k,g,x,adapter):
        group=cohort[k]
        assert set(group)==set(METHODS)
        fp=batch_fingerprint(g)
        from src.determinism import sha256_tensors
        init=sha256_tensors({"start":x})
        start=metric(g,adapter,x)
        for method,(r,y) in group.items():
            assert (r["graph"],r["init"])==(fp,init)
            assert abs(r["start"]-start["gap"])<1e-8 and abs(r["start_J"]-start["J"])<1e-7
            if r["failure"] is None:
                assert r["material"]<=1e-8
                true=metric(g,adapter,y)
                assert true["ok"]==r["ok"]==(r["gap"]<=TOL)
                for col in ['J','kW','gap','penalty']:
                    assert math.isclose(r[col],true[col],rel_tol=1e-11,abs_tol=1e-8)
            else:
                assert r["ok"] is False
            if method=="fs" and k[0]!="city":
                pre=raw[k]
                assert pre["graph"]==fp
                r.update(raw_ok=pre["ok"],raw_J=pre["J"],raw_kW=pre["kW"],raw_gap=pre["gap"])
            records.append(r)
    for panel in SPLITS[:-1]:
        keys=t.read("test/seal.json")[panel]["keys"]
        for j in range(0,len(keys),8):
            for head in (0,1):
                for task,(_,g,_,x,_) in comp.inputs(panel,head,j,True,folder=Path('test')).items():
                    for i in range(8):
                        sl=slice(i,i+1)
                        for seed in (0,1):
                            check((task,keys[j+i],head,seed),g.slice(sl),x[sl],t.ADAPTER)
    for city in CITIES:
        g,ad,_=real(city,"cpu")
        for seed in (0,1):
            check(("city",city,-1,seed),g,t.uniform_native_shares(ad.coordinates(g)),ad)
    assert len(records)==1470
    return cohort,records,audit


def paired(sets):
    rng=np.random.default_rng(20261214)
    out=[]
    pairs=[]
    for label,groups in sets:
        for method in ("pi","fs"):
            slots=defaultdict(list)
            sizes=defaultdict(list)
            won=joint=lost=only_a=only_b=neither=0
            for g in groups:
                a,b=g["plain"][0],g[method][0]
                sizes[a["key"]].append(int(a["ok"])-int(b["ok"]))
                only_a+=a["ok"] and not b["ok"]
                only_b+=b["ok"] and not a["ok"]
                neither+=not a["ok"] and not b["ok"]
                if a["ok"] and b["ok"]:
                    joint+=1
                    won+=int(a["J"]<b["J"])
                    lost+=int(a["J"]>b["J"])
                    slots[a["key"]].append([math.log(a[z]/b[z]) for z in ("J","kW")])
                if label in ("nominal","tight","wide","city"):
                    pairs.append(dict(task=label,key=a["key"],head=a["head"],seed=a["seed"],other=method,
                         common=a["ok"] and b["ok"],plain_ok=a["ok"],other_ok=b["ok"],
                         J_plain=a["J"],J_other=b["J"],kw_plain=a["kW"],kw_other=b["kW"],
                         gap_plain=a["gap"],gap_other=b["gap"],calls_plain=a["calls"],calls_other=b["calls"]))
            assert len(groups)==joint+only_a+only_b+neither
            changes=np.array([fmean(v) for v in sizes.values()])
            ci_service=100*np.percentile(rng.choice(changes,(5000,len(changes)),replace=True).mean(1),[2.5,97.5])
            row=dict(group=label,other=method,n=len(groups),joint=joint,only_plain=only_a,only_other=only_b,
                     neither=neither,wins_J=won,losses_J=lost,paired_graphs=len(slots),delta_pp=100*changes.mean(),
                     service_low=ci_service[0],service_high=ci_service[1])
            if slots:
                means=np.stack([np.mean(v,0) for v in slots.values()])
                effect=100*np.expm1(means.mean(0))
                ci=100*np.expm1(np.percentile(rng.choice(means[:,0],(5000,len(means)),replace=True).mean(1),[2.5,97.5]))
                row.update(geo_J=effect[0],geo_kW=effect[1],low=ci[0],high=ci[1])
            out.append(row)
    save(NAME,"PAIRS",pairs)
    save(NAME,"CONTRAST",out)


def main():
    torch.set_num_threads(1)
    t.enable_strict_determinism(0)
    cohort,records,audit=verify()
    save(NAME,"ROWS",records)
    sets=[]
    for task in ("nominal","tight","wide","city"):
        g=[v for k,v in cohort.items() if k[0]==task]
        sets.append((task,g))
        for seed in (0,1):
            sets.append((task+"_s"+str(seed),[one for one in g if one['plain'][0]['seed']==seed]))
        if task!="city":
            for split in ('id','ood'):
                z=[one for one in g if one["plain"][0]["size"]==split]
                sets.append((f"{task}_{split}",z))
                for h in (0,1):
                    sets.append((f"{task}_{split}_h{h}",[one for one in z if one["plain"][0]["head"]==h]))
    cells=[]
    for label,groups in sets:
        for method in METHODS:
            rows=[g[method][0] for g in groups]
            ok=[r for r in rows if r['ok']]
            called=[r['calls'] for r in rows]
            row=dict(group=label,method=method,n=len(rows),graphs=len({r['key'] for r in rows}),ok=len(ok),
                     fail_eval=sum(bool(r["failure"]) for r in rows),median_calls=median(called),max_calls=max(called),
                     sum_calls=sum(called),empty_calls=sum(r['empty'] for r in rows),
                     median_ms=1000*median(r['seconds'] for r in rows),max_gap=max(r['gap'] for r in rows if r['gap'] is not None),
                     mean_J_ok=fmean(r['J'] for r in ok) if ok else None,mean_kW_ok=fmean(r['kW'] for r in ok) if ok else None)
            if method=="fs" and "raw_ok" in rows[0]:
                row.update(before=sum(r["raw_ok"] for r in rows),
                           rescues=sum(r["ok"] and not r["raw_ok"] for r in rows),
                           regressions=sum(not r["ok"] and r["raw_ok"] for r in rows))
            cells.append(row)
    save(NAME,"SUMMARY",cells)
    paired(sets)
    t._write_json(Path(NAME+".json"),dict(archived=audit,tol=TOL,panel=PANEL,n=len(records),
        training={k:t.read(Path(k)/"done.json") for k in ("fs0","fs1","pi0","pi1")},
        sha256={f.name:sha256_file(f) for f in Path(".").glob(NAME+"_*.csv")}))
    print(NAME,len(records))


if __name__=="__main__":
    main()
