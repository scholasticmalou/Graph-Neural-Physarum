"""Posthoc U16 admission bills and synthetic SQP vs frozen U15 deliveries, matched by case."""
from pathlib import Path
import json
import math

import numpy as np

from experiments.baselines.report_linear import read,group
from experiments.baselines.score_linear import write_csv
from experiments.unification.budget_delivery import select
from src.determinism import sha256_file as sha

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"archive/genfp_external_admission_20261216"
SERVICE = ROOT/"archive/genfp_service_stress_20261216"
LINEAR = ROOT/"archive/genfp_linear_metrics_20261216"


def get(path):
    return json.loads(path.read_bytes())


def gates():
    base = OUT/"gate1"
    seal = get(base/"status.json")
    assert seal["passed"]==35 and sha(OUT/"native_extended.json")==seal["native"]
    for key,h in seal["scripts"].items():
        assert sha(ROOT/key)==h
    for f,h in seal["files"].items():
        assert sha(base/f)==h
        row = get(base/f)
        v = row["result"]
        common = {k:v[k] for k in ("params","train_calls","test_calls","train_s","test_s")}
        if row["method"]=="FSNet":
            entries = [v["before"],v["after"]]
        elif row["method"]=="PDL":
            entries = [v["out"]]
        else:
            entries = v["out"]
        yield dict(method=row["method"],case=row["row"]["case"],task=row["row"]["task"],
                   feasible0=row["row"]["feasible0"],**common,first_tv=entries[0]["tv"],
                   last_tv=entries[-1]["tv"],gap_first=entries[0]["gap"],gap_last=entries[-1]["gap"],
                   last_ok=entries[-1]["ok"],grad_calls=v.get("test_grad_calls"))


def previous():
    archive = get(LINEAR/"audit.json")
    path = LINEAR/"designs.csv.gz"
    assert sha(path)==archive["files"][path.name]
    for r in read(path):
        if r["task"]=="L-function-guard":
            yield dict(r,cut=r["budget"],win=r["success"],held=str(int(r["losses"])==0))
    for domain in ("water","micro","heat"):
        folder = SERVICE/(domain+"_synthetic")
        path = folder/"delivery.csv"
        assert sha(path)==get(folder/"complete.json")["files"][path.name]
        yield from read(path)


def verify():
    root = OUT/"sq_all"
    seal = get(root/"complete.json")
    assert seal["pin"]["code"]==sha(Path(__file__).with_name("elastic_sqp.py"))
    assert seal["pin"]["run"]==sha(Path(__file__).with_name("run_elastic.py"))
    assert seal["pin"]["protocol"]==sha(ROOT/"experiments/protocols/GENFP_U16_ELASTIC_2026-12-16.md")
    assert seal["pin"]==get(OUT/"sq_gate.json")["pin"]
    for f,h in seal["files"].items():
        assert sha(root/f)==h
    records = {}
    for p in sorted(root.glob("part*.json")):
        part = get(p)
        assert part["pin"]==seal["pin"] and part["raw"]==sha(p.with_suffix(".npz"))
        with np.load(p.with_suffix(".npz"),allow_pickle=False) as raw:
            for r in part["records"]:
                name = r["case"]
                assert name not in records
                records[name] = r
                x,cost,ok,win,take = [raw[name+"/"+k] for k in ("x","cost","ok","win","take")]
                assert len(x)==r["n"] and np.max(abs(x.sum(1)-1.))<1.e-9
                assert np.isfinite(x).all() and x.min()>=0 and np.isfinite(cost).all()
                assert r["columns"]==int(r["objects"])*(len(x)-1)
                last,best,first,lost = select(cost[:,None],ok[:,None],take[:,None])
                prev = x[0]
                for i in range(1,len(x)):
                    assert .5*abs(x[i]-prev).sum()<=.1000001
                    if take[i]:
                        prev = x[i]
                for cut,s in r["scores"].items():
                    i = len(x)-1 if cut=="full" else int(cut)-1
                    assert int(first[i,0])==s["first"] and int(lost[i,0])==s["losses"]
                    for idx,key in ((last,"last"),(best,"best")):
                        j = int(idx[i,0])
                        assert j==s[key]["at"] and s[key]["win"]==bool(j>=0 and win[j])
                        if j>=0:
                            assert s[key]["cost"]==cost[j]
    assert len(records)==1223
    return records


def compare(sqp):
    history = {(r["case"],r["cut"],r["selection"],r["method"]):r for r in previous()}
    output = []
    for name,r in sqp.items():
        for cut,selection in ((c,v) for c in r["scores"] for v in ("last","best")):
            data = r["scores"][cut]
            own = data[selection]
            key = "16" if cut=="full" and r["kind"]=="paired" else cut
            base = dict(case=name,task=r["task"],graph=r["graph"],weight=r["weight"],nodes=r["nodes"],
                        initial_ok=int(r["feasible0"]),cut=cut,selection=selection,ok=own["ok"],win=own["win"],
                        held=data["held"],losses=data["losses"],rejected=data["rejected"],first=data["first"],
                        failures=data["failures"],cost=own["cost"],at=own["at"],gap=own["gap"])
            for method in ("shared0","shared1","MD","BT"):
                old = history[name,key,selection,method]
                assert old["graph"]==r["graph"] and old["task"]==r["task"]
                if r["kind"]!="paired":
                    assert np.isclose(float(old["cost0"]),r["initial"],atol=1.e-9,rtol=1.e-8)
                for field in ("ok","win","held"):
                    base[method+"_"+field] = old[field]=="True"
                base[method+"_cost"] = float(old["cost"]) if old["cost"] else None
            output.append(base)
    return output


def summary(rows):
    for (task,cut,rule),block in group(rows,"task","cut","selection").items():
        if task=="L-function-guard":
            panels = group(block,"weight")
        else:
            panels = {("",):block}
        for (w,),sub in panels.items():
            power = not w and task!="T-radiation"
            valid = {}
            for r in sub:
                for method in ("shared0","shared1"):
                    if r["ok"] and r[method+"_ok"]:
                        a,b = r[method+"_cost"],r["cost"]
                        diff = math.log(a/b) if power else a-b
                        valid.setdefault(r["graph"],[]).append(diff)
            mean = np.mean([np.mean(values) for values in valid.values()]) if valid else None
            gap = 100*math.expm1(mean) if power and mean is not None else mean
            def count(field):
                return sum(r[field] for r in sub)
            result = dict(task=task,cut=cut,selection=rule,weight=w,n=len(sub),
                          common=sum(map(len,valid.values())),delta_nn_vs_sqp=gap,
                          unit="%" if power else "K" if not w else "J",initial=count("initial_ok"),
                          rejected=count("rejected"),qp_failure=count("failures"))
            for k in ("win","ok","held"):
                result[k] = count(k)
                for m in ("MD","BT"):
                    result[m+"_"+k] = count(m+"_"+k)
                result["nn_"+k] = count("shared0_"+k)+count("shared1_"+k)
            yield result


if __name__=="__main__":
    write_csv(OUT/"admission.csv",list(gates()))
    result = verify()
    data = compare(result)
    write_csv(OUT/"matched.csv.gz",data)
    write_csv(OUT/"summary.csv",list(summary(data)))
    write_csv(OUT/"sqp_costs.csv",[{k:v for k,v in r.items() if k!="scores"} for r in result.values()])
    print("PASS",len(result),len(data))
