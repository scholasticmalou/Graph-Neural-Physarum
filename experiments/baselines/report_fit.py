"""Frozen training/evaluation ledgers for CDU and FSNet. Never select a best training run."""
from collections import defaultdict
from pathlib import Path
import json
import math
import numpy as np

from experiments.baselines.report_external import OUT, SERVICE
from experiments.baselines.report_linear import group, read, resamples
from experiments.baselines.score_linear import write_csv
from src.determinism import sha256_file as sha


def load(f):
    return json.loads(f.read_bytes())


def verified(kind,phase):
    folder = OUT/"assess"/(kind+"_"+phase)
    seal = load(folder/"complete.json")
    assert seal["pin"]["phase"]==phase
    assert seal["pin"]["data"]==sha(OUT/"split/manifest.json")
    assert seal["pin"]["scorer"]==sha(Path(__file__).with_name("eval_external.py"))
    for k,h in seal["pin"]["sources"].items():
        assert sha(Path(__file__).with_name(k))==h
    for seed,h in seal["pin"]["weights"].items():
        base = OUT/"fit"/(kind+seed)
        info = load(base/"complete.json")
        assert info["weights"]==sha(base/"end.pt")==h
        assert info["epochs"]==24 and info["history"]==sha(base/"history.json")
        rows = load(base/"history.json")
        assert [d["epoch"] for d in rows]==list(range(1,25))
        assert all(sum(v["n"] for v in d["updates"])==128 for d in rows)
    for f,h in seal["files"].items():
        assert sha(folder/f)==h
    records = []
    for f in sorted(folder.glob("run*.json")):
        part = load(f)
        assert part["pin"]==seal["pin"] and part["sha"]==sha(f.with_suffix(".npz"))
        with np.load(f.with_suffix(".npz")) as raw:
            for r in part["results"]:
                name = r["row"]["case"]+"/"+r["method"]+"/"
                x, c, valid, win, take = [raw[name+k] for k in ("x","cost","ok","win","accepted")]
                assert len(c)==r["bill"]["loaded"]==len(x)
                assert np.isfinite(c).all() and np.max(abs(x.sum(-1)-1.))<1.e-9
                for b in r["scores"].values():
                    stop = b["attempts"]
                    eligible = np.flatnonzero(valid[:stop])
                    best = int(eligible[c[eligible].argmin()]) if len(eligible) else -1
                    last = int(np.flatnonzero(take[:stop])[-1])
                    for key,t in (("best",best),("last",last)):
                        v = b[key]
                        assert t==v["at"] and v["win"]==bool(t>=0 and win[t])
                        assert v["cost"]==(c[t] if t>=0 else None)
        records.extend(part["results"])
    assert len(records)==seal["n"]
    return records


def history(kind):
    rows = read(SERVICE/(kind+"_synthetic/delivery.csv"))
    digest = load(SERVICE/(kind+"_synthetic/complete.json"))["files"]["delivery.csv"]
    assert digest==sha(SERVICE/(kind+"_synthetic/delivery.csv"))
    return {(r["case"],r["method"],r["cut"],r["selection"]):r for r in rows}


def flatten(kind,phase,records,old):
    tables = {(v["row"]["case"],v["method"]):v for v in records}
    label = "CDU" if kind=="micro" else "FSNet"
    for r in records:
        if not r["method"].startswith(label):
            continue
        meta = r["row"]
        name = meta["case"]
        seed = int(r["method"][-1])
        for cut,z in r["scores"].items():
            for rule in ("best","last"):
                v = z[rule]
                out = dict(kind=kind,phase=phase,case=name,graph=meta["graph"],task=meta["task"],
                           seed=seed,label=label,cut=cut,selection=rule,initial=r["ok0"],cost0=r["cost0"],
                           attempted=z["attempts"],nominal=r["bill"]["loaded"],losses=z["losses"],held=z["held"],
                           first=z["first"],at=v["at"],ok=v["ok"],win=v["win"],gap=v["gap"],cost=v["cost"])
                if phase!="val" and cut!="native":
                    for method in ("shared","MD","BT"):
                        m = "shared"+str(seed) if method=="shared" else method
                        if phase=="public":
                            prior = old[name,m,cut,rule]
                            assert int(prior["initial_ok"]=="True")==int(r["ok0"])
                            assert abs(float(prior["cost0"])-r["cost0"])<1.e-7*max(1.,abs(r["cost0"]))
                            for key in ("ok","win","held"):
                                out[method+"_"+key] = prior[key]=="True"
                            out[method+"_cost"] = float(prior["cost"]) if prior["cost"] else None
                        else:
                            b = tables[name,m]
                            assert b["ok0"]==r["ok0"] and b["cost0"]==r["cost0"]
                            other = b["scores"][cut]
                            for key in ("ok","win","cost"):
                                out[method+"_"+key] = other[rule][key]
                            out[method+"_held"] = other["held"]
                yield out


def paired(part):
    data = defaultdict(list)
    eligible = 0
    for r in part:
        a = data[r["graph"]]
        if r["ok"] and r["shared_ok"]:
            a.append(math.log(r["shared_cost"]/r["cost"]))
            eligible += 1
    out = dict(common=eligible,common_graphs=sum(bool(a) for a in data.values()))
    if eligible:
        values = np.array([np.mean(a) if a else np.nan for k,a in sorted(data.items())])
        draw = resamples((1,)*len(values))
        den = draw@np.isfinite(values).astype(float)
        num = draw@np.nan_to_num(values)
        out["nn_pct"] = 100*math.expm1(np.nanmean(values))
        out["lo"],out["hi"] = 100*np.expm1(np.quantile(num[den>0]/den[den>0],[.025,.975]))
    return out


def summary(all_rows):
    for (phase,cut,rule,kind),block in group(all_rows,"phase","cut","selection","kind").items():
        scopes = {"all":block}
        scopes.update({k:sub for (k,),sub in group(block,"task").items()})
        if kind=="water":
            scopes["start_ok"] = [r for r in block if r["initial"]]
            scopes["start_bad"] = [r for r in block if not r["initial"]]
        for k,rows in scopes.items():
            if not rows:
                continue
            for seed in ("both",0,1):
                g = [r for r in rows if seed=="both" or r["seed"]==seed]
                stat = dict(kind=kind,phase=phase,cut=cut,selection=rule,task=k,seed=seed,
                            n=len(g),graphs=len({r["graph"] for r in g}),initial=sum(r["initial"] for r in g),
                            stopped=sum(r["attempted"]<int(cut) for r in g) if cut.isdigit() else None,
                            starts=sum(r["at"]==0 for r in g),calls=np.mean([r["attempted"] for r in g]))
                for key in ("ok","win","held"):
                    stat[key] = sum(r[key] for r in g)
                if "shared_win" in g[0]:
                    for method in ("shared","MD","BT"):
                        for key in ("ok","win","held"):
                            stat[method+"_"+key] = sum(r[method+"_"+key] for r in g)
                    if seed=="both" and (kind=="water" or k!="all"):
                        stat.update(paired(g))
                yield stat


def fixed_panel(data):
    # Hold the intersection fixed across prefixes; the all-cases table remains primary.
    for phase in ("public","fresh"):
        series = [r for r in data if r["phase"]==phase and r["selection"]=="best" and r["cut"]!="native"]
        panels = group(series,"task")
        if series and series[0]["kind"]=="water":
            panels["all",] = series
        for (task,),rows in panels.items():
            shared = [r for cohort in group(rows,"case","seed").values()
                      if all(t["ok"] and t["shared_ok"] for t in cohort) for r in cohort]
            for (cut,),g in group(shared,"cut").items():
                yield dict(phase=phase,task=task,cut=cut,wins=sum(r["shared_cost"]<r["cost"] for r in g),
                           **paired(g))


def main(kind):
    old = history(kind)
    data,costs = [],[]
    for phase in ("val","public","fresh") if kind=="water" else ("val","public"):
        records = verified(kind,phase)
        for r in records:
            costs.append(dict(phase=phase,method=r["method"],case=r["row"]["case"],**r["bill"]))
        data.extend(flatten(kind,phase,records,old))
    write_csv(OUT/(kind+"_full.csv.gz"),data)
    write_csv(OUT/(kind+"_table.csv"),list(summary(data)))
    write_csv(OUT/(kind+"_costs.csv"),costs)
    write_csv(OUT/(kind+"_fixed.csv"),list(fixed_panel(data)))
    print(kind,len(data),len(costs))


if __name__=="__main__":
    import sys
    for k in sys.argv[1:] or ["water","micro"]:
        main(k)
