"""External-only release. Route by task and metric; never replace a native result with a diagnostic."""
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from experiments.baselines import native_lattice as bm
from experiments.baselines.consolidate_coverage import U17, OUT as PREV, WIRELESS, rows
from experiments.baselines.lp_admission import digest

ROOT=Path("archive/genfp_external_release_20261217")
AUDIT=Path("archive/genfp_external_matrix_20261217")
PROTO=Path("experiments/protocols/GENFP_EXTERNAL_RELEASE_2026-12-17.md")
SRC=Path(__file__).parent
GD="https://papers.neurips.cc/paper_files/paper/2024/file/442553041ab2d860c013b870d5e8f167-Paper-Conference.pdf"
CDU="https://arxiv.org/pdf/2601.17274v3#page=13"
FS="https://proceedings.neurips.cc/paper_files/paper/2025/file/3874e2be479a9d4e94d4514046c1f934-Paper-Conference.pdf#page=23"
PDL="https://arxiv.org/pdf/2208.09046#page=6"
PI="https://arxiv.org/pdf/2508.10480#page=20"


def read(f):
    return json.loads(f.read_text(encoding="utf-8"))


def published():
    def entry(method,task,metric,value,ref,location,detail):
        return dict(method=method,task=task,metric=metric,value=value,scope="published_only",
                    source=ref,location=location,protocol=detail)
    for r in rows(PREV/"published_lp.csv"):
        k=int(r["table"])
        yield entry(r["method"],f"{r['task']} {r['train_scale']} to {r['author_scale']}",
                    "relative gap (%)",r["reported_relative_gap_pct"],GD+f"#page={8+k}",
                    f"Table {k}",f"n=100; after paper restoration; absolute gap {r['reported_absolute_gap']}")
    for name,time in [("CDU",.97),("WMMSE-ADMM cold",5.81),("WMMSE-ADMM warm",6.80)]:
        yield entry(name,"wireless","time to both thresholds (ms)",time,CDU,"Table III",
                    "128 networks; mean violation <= 0.06 and mean rate >= 2.98; not delivery count")
    yield entry("CDU","wireless","final mean violation",.06,CDU,"VI.C","100 pairs; 1500 m random layout")
    for r in rows(AUDIT/"original_tasks.csv"):
        if r["method"]=="FSNet":
            yield entry("FSNet","convex "+r["task"],"gap (%)",r["published_gap_pct"],FS,"Table B.1",
                        "paper metric, not transport; archived rerun gap is separate")
    for task,gap in [("convex QP",.176),("nonconvex QP",.324)]:
        yield entry("PDL",task,"gap (%)",gap,PDL,"Table 1","100 variables; 50 equalities and 50 inequalities; 833 tests")
    for metric,value in [("RS",.0035),("CV","0.00000")]:
        yield entry("PiNet GPU","small nonconvex",metric,value,PI,"Table 1","test mean at printed precision; not wireless")


def reconcile_replay():
    audit=read(AUDIT/"audit.json")
    expected=set(audit["batches"].values())
    assert len(expected)==len(audit["batches"])
    fits=defaultdict(list)
    for r in rows(AUDIT/"training_audit.csv"):
        fits[r["run"]].append(r["weights"])
    expected_counts=defaultdict(int)
    for r in rows(AUDIT/"transport_cases.csv"):
        expected_counts[r["run"],r["phase"]]+=1
    grouped={}
    for f in sorted((ROOT/"replay").glob("*/*/*.json")):
        cell,phase=f.parent.parent.name,f.parent.name
        v=read(f)
        stamp=v["stamp"]
        expected.remove(stamp["source"])
        assert stamp["script"]==digest(SRC/"replay_external_weights.py")
        assert stamp["weights"]==fits[cell] and len(fits[cell])==2
        t=grouped.setdefault((cell,phase),dict(run=cell,phase=phase,weights=len(fits[cell]),
            batches=0,n=0,points=0,nonidentical=0,x_error=0.,cost_error=0.,gap_error=0.))
        t["batches"]+=1
        for key in ("n","points","nonidentical"):
            t[key]+=v[key]
        for key in ("x","cost","gap"):
            t[key+"_error"]=max(v["errors"][key],t[key+"_error"])
    assert not expected and set(fits)=={k[0] for k in grouped}
    assert {k:v["n"] for k,v in grouped.items()}==expected_counts
    assert sum(t["n"] for t in grouped.values())==7594
    assert not any(t["nonidentical"] for t in grouped.values())
    return list(grouped.values())


def lattice():
    base=U17/"lattice"
    stamp=read(base/"checks.json")
    assert digest(base/"lattice.csv")==stamp["ledger"] and digest(base/"states.npz")==stamp["states"]
    cases=[r for r in rows(base/"lattice.csv") if r["solver"]=="BM"]
    assert len(cases)==81
    out=[]
    with np.load(base/"states.npz") as records:
        for r in cases:
            radius,g,i=int(r["radius"]),float(r["gamma"]),int(r["start"])
            e,a,j,bound=bm.lattice(radius)
            raw=np.vstack([np.ones(len(e)),np.exp(.25*np.random.default_rng(17162000+radius).normal(size=(8,len(e))))])
            k=raw[i]/np.mean(raw[i]**g)**(1/g)
            key=f"{r['label']}/BM/{i}"
            ks=records[key+"/k"]
            costs=records[key+"/J"]
            assert len(costs)==int(r["steps"])+1
            replay=[]
            for step in range(201):
                if step<16:
                    np.testing.assert_allclose(k,ks[step],rtol=1e-7,atol=1e-9)
                value,q,_=bm.equilibrate(a,j,k)
                replay.append(value)
                if step>=15 and abs(replay[-2]-value)<=1.e-10*replay[-2]:
                    break
                k=bm.bm_update(q,g)
            np.testing.assert_allclose(replay[:16],costs[:16],rtol=1e-8,atol=1e-10)
            np.testing.assert_allclose(replay[-1],costs[-1],rtol=1e-7,atol=1e-9)
            out.append(dict(radius=radius,gamma=g,start=i,points=len(replay),
                            best16=min(replay[:16]),end=replay[-1],old_end=costs[-1]))
    return out


def wireless():
    v=read(ROOT/"projection.json")
    assert v["script"]==digest(SRC/"replay_pinet_author.py") and v["outputs"]==digest(ROOT/"projected.npz")
    assert {(r["seed"],r["iterations"]) for r in v["results"]}=={(i,k) for i in (0,1) for k in (100,400)}
    assert len(v["results"])==4
    with np.load(ROOT/"projected.npz") as new,np.load(WIRELESS/"projection.npz") as old:
        for r in v["results"]:
            key=f"{r['iterations']}_{r['seed']}"
            assert digest(WIRELESS/f"projection_{r['seed']}.pt")==r["weight"]
            assert r["changed"]==0 and r["cases"]==231
            np.testing.assert_allclose(new[key],old[key],atol=1e-10,rtol=1e-9)
    a=read(ROOT/"wmmse.json")
    assert a["signature"]["script"]==digest(SRC/"replay_wmmse_author.py")
    assert a["signature"]["power"]==digest(WIRELESS/"admm.npz")
    assert (a["graphs"],a["bcd"],a["admm"],a["bisection"],a["max_error"])==(512,50,30,40,0.)
    ids=set()
    for f in (ROOT/"author_wmmse").glob("*.json"):
        record=read(f)
        assert record["signature"]==a["signature"] and record["max_error"]==0.
        subset=set(range(record["first"],record["first"]+record["n"]))
        assert ids.isdisjoint(subset)
        ids.update(subset)
    assert ids==set(range(512))
    return v["results"]


def select_external(matrix):
    """Preserve the original scopes. Adapted scores may only compare the declared configuration."""
    keep={"measured","task_adaptation","solver_stop","projection_control","solver_replay"}
    for r in matrix:
        if r["evidence"] not in keep or r["role"] in ("internal","ablation"):
            continue
        if r["domain"]=="LP" and r["role"]!="reference":
            continue
        if r["evidence"]=="solver_replay":
            r=dict(r,method="PiNet author projection on frozen project predictor",
                   notes="author layer only; hard feasibility on 231 cases; not author predictor")
        if r["method"]=="WMMSE-ADMM":
            category="author_solver"
        elif r["evidence"] in ("solver_stop","task_adaptation"):
            category="graph_adaptations"
        elif r["evidence"]=="solver_replay":
            category="author_layer"
        else:
            category="controls"
        yield dict(category=category,**r)


def main():
    assert __debug__
    index=read(AUDIT/"index.json")
    assert index["table"]==digest(AUDIT/"matrix.csv")
    for f,h in index["inputs"].items():
        assert digest(f)==h,f
    for name,h in read(AUDIT/"audit.json")["files"].items():
        assert digest(AUDIT/name)==h
    assert read(PREV/"coverage.json")["artifacts"]["published_lp.csv"]==digest(PREV/"published_lp.csv")
    tables={"native_reports":list(published()),"weights":reconcile_replay(),
            "bm":lattice(),"pinet_layer":wireless(),"project_panels":list(select_external(rows(AUDIT/"matrix.csv")))}
    for category in ("author_solver","graph_adaptations","author_layer","controls"):
        tables[category]=[r for r in tables["project_panels"] if r["category"]==category]
    hashes={}
    for name,body in tables.items():
        f=ROOT/(name+".csv")
        with f.open("w",newline="",encoding="utf-8") as stream:
            w=csv.DictWriter(stream,fieldnames=body[0].keys())
            w.writeheader()
            w.writerows(body)
        hashes[f.name]=digest(f)
        print(name,len(body))
    inputs=[PROTO,Path(__file__),AUDIT/"index.json",ROOT/"projection.json",ROOT/"projected.npz",ROOT/"wmmse.json",
            SRC/"replay_external_fresh.py",SRC/"replay_external_weights.py",SRC/"replay_pinet_author.py",
            SRC/"replay_wmmse_author.py",U17/"lattice/checks.json",Path(bm.__file__)]
    inputs.extend(sorted((ROOT/"replay").glob("*/*/*.json")))
    inputs.extend(sorted((ROOT/"author_wmmse").glob("*.json")))
    (ROOT/"release.json").write_text(json.dumps(dict(inputs={f.as_posix():digest(f) for f in inputs},
        files=hashes,strict_original_wireless_delivery=None),indent=2))


if __name__=="__main__":
    main()
