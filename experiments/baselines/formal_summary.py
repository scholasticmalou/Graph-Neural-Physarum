"""Pair by input, not by table position. A repeated seed does not add a topology."""
import csv
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as et

import numpy as np

BASE = "GENFP_FORMAL_LINEAR_A_2026-12-14"
METHODS = ("np","pi","fs")
GROUPS = dict(id=48,ood50=24,ood100=24,sndlib=26,ieee=5,tokyo=1)


def read(f):
    return json.loads(Path(f).read_text(encoding='utf-8'))


def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def save(name,suffix,rows):
    with open(name+"_"+suffix+".csv","w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--uncapped", action="store_true")
    free = parser.parse_args().uncapped
    name = BASE + ("_FREE" if free else "")
    fs = read('fs_native.json')
    assert all(fs[t+'_gate'] for t in ('qp','qcqp','socp'))
    case = et.parse('pi_native.xml').getroot().find('testsuite')
    assert (case.get('tests'),case.get('errors'),case.get('skipped'),case.get('failures'))==('12','0','0','0')
    assert len(read('parity.json'))==2
    archive, bykey, runs = None, {}, []
    for s in range(5):
        order = set()
        for method in METHODS:
            root=Path('linear_free' if free and method!='np' else 'linear')/(method+str(s))
            d=read(root/'frozen.json')
            if archive is None:
                archive = d["archive"]
            assert d["archive"]==archive
            i=d["model"]
            assert (i["method"],i["seed"]) == (method,s)
            assert i.get("uncapped",False)==(free and method!="np")
            assert len(d["rows"])==128
            order.add((i["order_sha256"],i["training_sha256"],i["selection_sha256"],i["references_sha256"]))
            runs.append({k:v for k,v in i.items() if k not in ("sparse_indices","task")}|dict(
                result_sha=sha(root/"frozen.json"),design_sha=sha(root/"designs.pt")))
            if method!='np':
                history=read(root/"history.json")
                assert len(history)==36 and history[-1]["steps"]==i["steps"]
                assert all(r["steps"]==24*r["epoch"]-sum(len(a['skipped']) for a in history[:r['epoch']+1])
                           for r in history)
                assert i["epoch"]==min(history,key=lambda r:(-r["ok"],r["val_J"]))["epoch"]
                assert sha(root/"best.pt")==i["ckpt"]
            for r in d["rows"]:
                if r["group"]=="synthetic":
                    label=r["key"]
                else:
                    label=r["group"]
                assert r["seed"]==s and r["method"]==method and label in GROUPS
                ok=r['positive'] and r['residual']<=1e-6
                assert r['feasible']==(ok and r['J'] is not None)
                if r["J"] is not None:
                    assert abs(r['J']-.5*(r['nominal']+r['fault']))<=1e-12*max(1,r['J'])
                if method=="np":
                    assert r['strict'] and abs(r["J"]/r["archived_J"]-1)<1e-6
                r.update(split=label,material=ok,scored=r['J'] is not None,training_checkpoint=i["ckpt"])
                k=(label,r['key'],r['idx'],s)
                group=bykey.setdefault(k,{})
                assert method not in group
                group[method]=r
        assert len(order)==1
    assert len(bykey)==640
    for k,grp in bykey.items():
        assert len(grp)==3 and len({(r['pool'],r['inputs'],r['ref'],r['archived_J']) for r in grp.values()})==1
    allrows = [r for g in bykey.values() for r in g.values()]
    save(name,"ROWS",allrows)
    save(name,"MODELS",runs)
    save(name,"FAILURES",[r for r in allrows if not r['feasible']])
    summaries,pairs,contrasts=[],[],[]
    rng=np.random.default_rng(20261214)
    for label,n in GROUPS.items():
        groups=[g for k,g in bykey.items() if k[0]==label]
        assert len(groups)==5*n and len({g["np"]["inputs"] for g in groups})==n
        for method in METHODS:
            rows=[g[method] for g in groups]
            assert all(len({r["seed"] for r in rows if r["inputs"]==fp})==5 for fp in {r['inputs'] for r in rows})
            valid=[r for r in rows if r["feasible"]]
            delta=np.array([100*(r['J']/r['ref']-1) for r in valid])
            summaries.append(dict(split=label,method=method,graphs=n,rows=len(rows),feasible=len(valid),
                 strict=sum(r['strict'] for r in rows),material_fail=sum(not r['material'] for r in rows),
                 score_fail=sum(not r['scored'] for r in rows),mean_pct=delta.mean(),median_pct=np.median(delta),
                 p95_pct=np.percentile(delta,95),max_pct=np.max(delta),cost_mean=np.mean([r['J'] for r in valid]),
                 ms_median=np.median([r["seconds"]*1000 for r in rows]),score_ms_median=np.median([r["scoring_seconds"]*1000 for r in rows]),
                 gradient_calls_median=np.median([r['repair_grad'] for r in rows]),
                 admm_median=np.median([r['admm'] for r in rows]),max_resid=max(r["residual"] for r in rows)))
            if method=='np':
                continue
            take=[]
            for g in groups:
                a,b=g['np'],g[method]
                take.append(dict(split=label,key=a["key"],idx=a["idx"],seed=a["seed"],method=method,
                      inputs=a["inputs"],common=b['feasible'],np_J=a["J"],other_J=b["J"],
                      log_ratio=np.log(a["J"]/b["J"]) if b['feasible'] else None,
                      won=int(a["J"]<b["J"]) if b["feasible"] else None))
            pairs.extend(take)
            common=[r for r in take if r["common"]]
            fp=sorted(set(r["inputs"] for r in common))
            # Equal graph weight: average within a graph before resampling graph IDs.
            y=np.array([np.mean([r["log_ratio"] for r in common if r["inputs"]==x]) for x in fp])
            z=np.array([r["log_ratio"] for r in common])
            ci=[None,None]
            if len(fp)>1:
                ci=(100*np.expm1(np.percentile(rng.choice(y,(10000,len(y)),replace=True).mean(1),[2.5,97.5]))).tolist()
            seed_delta={f"seed{s}":100*np.expm1(np.mean([r["log_ratio"] for r in common if r["seed"]==s])) for s in range(5)}
            contrasts.append(dict(split=label,other=method,N=len(take),common=len(common),graphs=len(fp),
                 wins=sum(r['won'] for r in common),equal=sum(r['np_J']==r['other_J'] for r in common),
                 mean_pct=100*np.expm1(z).mean(),med_pct=100*np.median(np.expm1(z)),
                 graph_geo_pct=100*np.expm1(y.mean()),low=ci[0],high=ci[1],**seed_delta))
    save(name,"SUMMARY",summaries)
    save(name,"PAIRS",pairs)
    save(name,"CONTRAST",contrasts)
    report=dict(archive=archive,splits=GROUPS,seeds=list(range(5)),methods=METHODS, rows=len(allrows),
        max_replay_rel=max(abs(r["J"]/r["archived_J"]-1) for r in allrows if r["method"]=="np"),
        formal="Suite A only, test splits reused, CPU fp64, no wall-time cap",
        uncapped=free,
        sha256={f.name:sha(f) for f in [*[q for q in Path('.').glob(name+"_*.csv") if ('_FREE_' in q.name)==free], *Path(".").glob("formal*.py"),
            Path("pi_native.xml"),Path("parity.json"),Path("fs_native.json")]})
    Path(name+".json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(name,report['rows'],report['max_replay_rel'])


if __name__=='__main__':
    main()
