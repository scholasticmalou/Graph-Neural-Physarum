"""Verify U17 paid trials, match the U15 ledger and decompose the native lattice result."""
from pathlib import Path
import json
import math
import numpy as np

from experiments.baselines.report_external import SERVICE, LINEAR
from experiments.baselines.linear_metrics import tradeoff, EPS
from experiments.baselines.report_linear import read,group,resamples
from experiments.baselines.score_linear import write_csv
from experiments.baselines.native_lattice import lattice,equilibrate
from src.determinism import sha256_file as sha

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"archive/genfp_external_transfer_20261216"


def get(name):
    return json.loads(name.read_bytes())


def baseline():
    heat = SERVICE/"heat_synthetic"
    assert sha(heat/"delivery.csv")==get(heat/"complete.json")["files"]["delivery.csv"]
    for v in read(heat/"delivery.csv"):
        yield v
    assert sha(LINEAR/"designs.csv.gz")==get(LINEAR/"audit.json")["files"]["designs.csv.gz"]
    for r in read(LINEAR/"designs.csv.gz"):
        yield dict(r,cut=r["budget"],win=r["success"],cost0=r["p0"] if r["kind"]=="elec" else 0.)


def verify(kind,part):
    path = OUT/"assessment"/(kind+"_"+part)
    record = get(path/"complete.json")
    seal = record["pin"]
    assert seal["data"]==sha(OUT/"panels/seal.json")
    assert seal["protocol"]==sha(ROOT/"experiments/protocols/GENFP_U17_FAIR_2026-12-16.md")
    assert seal["evaluator"]==sha(Path(__file__).with_name("transfer_eval.py"))
    for name,h in seal["scripts"].items():
        assert sha(Path(__file__).with_name(name))==h
    for i,weight in enumerate(seal["weights"]):
        d = OUT/"fit"/(kind+str(i))
        log = get(d/"complete.json")
        assert weight==sha(d/"end.pt")==log["weights"] and log["params"]==8097
        assert log["epochs"]==len(get(d/"history.json"))==(8 if kind=="heat" else 16)
        assert sha(d/"history.json")==log["history"]
    for name,h in record["files"].items():
        assert sha(path/name)==h
    found = set()
    for f in sorted(path.glob("batch*.json")):
        trial = get(f)
        assert trial["pin"]==dict(seal,partition=part) and trial["sha"]==sha(f.with_suffix(".npz"))
        with np.load(f.with_suffix(".npz")) as raw:
            for r in trial["rows"]:
                key = r["row"]["case"]+"/"+str(r["seed"])+"/"
                assert key not in found
                found.add(key)
                x,c,ok,win,take = [raw[key+s] for s in ("x","cost","ok","win","accepted")]
                assert len(x)==len(c)==r["bill"]["loaded"] and np.min(x)>=0.
                assert np.max(abs(x.sum(1)-1))<=1.e-10
                for k,v in r["scores"].items():
                    t = v["attempts"]
                    assert t<=len(x)
                    ids = np.flatnonzero(ok[:t])
                    first = int(ids[c[ids].argmin()]) if len(ids) else -1
                    for rule,at in (("last",np.flatnonzero(take[:t])[-1]),("best",first)):
                        point = v[rule]
                        assert point["at"]==at and point["win"]==bool(at>=0 and win[at])
                        if at>=0:
                            assert c[at]==point["cost"]
                yield r
    assert len(found)==record["rows"]


def flatten(r,history):
    meta = r["row"]
    heat = meta["kind"]=="heat"
    label = meta["label"] if meta["kind"]=="elec" else meta["weight"] or meta["label"].split("_")[-1]
    for cut,b in r["scores"].items():
        for rule in ("best","last"):
            y = b[rule]
            row = dict(case=meta["case"],graph=meta["graph"],task=meta["task"],nodes=meta["nodes"],
                       stratum=label,seed=r["seed"],cut=cut,rule=rule,initial=r["initial"],
                       at=y["at"],ok=y["ok"],win=y["win"],cost=y["cost"],held=b["held"],
                       attempts=b["attempts"],native=r["bill"]["loaded"])
            if heat:
                physical = "cost"
            elif meta["kind"]=="paired" and label=="0.0":
                physical = "u"
            elif meta["kind"]=="elec" or label=="1.0":
                physical = "p"
            else:
                physical = "cost"
            row["unit"] = "%" if physical=="p" else "K" if heat else "source" if physical=="u" else "J"
            row["physical"] = y[physical if meta["kind"]=="paired" else "cost"]
            if cut!="native":
                for method in ("shared","MD","BT"):
                    name = "shared"+str(r["seed"]) if method=="shared" else method
                    h = history[row["case"],"16" if not heat and cut=="full" else cut,rule,name]
                    assert h["task"]==meta["task"]
                    assert np.isclose(float(h["cost0"]),r["cost0"],atol=1.e-9,rtol=1.e-8)
                    row[method+"_ok"] = h["ok"]=="True"
                    row[method+"_win"] = h["win"]=="True"
                    row[method+"_cost"] = float(h[physical]) if h[physical] else None
            yield row


def summarize(data):
    keys = ("task","stratum","rule","cut")
    for key,g in group(data,*keys).items():
        for seed in ("both",0,1):
            a = g if seed=="both" else [r for r in g if r["seed"]==seed]
            r = dict(zip(keys,key),seed=seed,n=len(a),graphs=len({v["graph"] for v in a}),
                     starts=sum(v["at"]==0 for v in a),initial=sum(v["initial"] for v in a),
                     attempts=np.mean([v["attempts"] for v in a]),unit=a[0]["unit"])
            for field in ("ok","win","held"):
                r[field] = sum(v[field] for v in a)
            if key[3]!="native":
                r.update({m+"_win":sum(t[m+"_win"] for t in a) for m in ("shared","MD","BT")})
                for method in ("shared","MD","BT"):
                    pairs = {}
                    for t in a:
                        score = pairs.setdefault((t["nodes"],t["graph"]),[])
                        if t["ok"] and t[method+"_ok"]:
                            x,y = t[method+"_cost"],t["physical"]
                            score.append(math.log(x/y) if r["unit"]=="%" else x-y)
                    r[method+"_common"] = sum(map(len,pairs.values()))
                    if r[method+"_common"]:
                        ids = sorted(pairs)
                        values = np.array([np.mean(pairs[k]) if pairs[k] else np.nan for k in ids])
                        convert = (lambda v:100*np.expm1(v)) if r["unit"]=="%" else (lambda v:v)
                        r[method+"_delta"] = convert(np.nanmean(values))
                        if method=="shared" and seed=="both":
                            draw = resamples(tuple(n for n,_ in ids))
                            num,den = draw@np.nan_to_num(values),draw@np.isfinite(values).astype(float)
                            r["lo"],r["hi"] = convert(np.quantile(num[den>0]/den[den>0],[.025,.975]))
            yield r


def add_specialization(r, history, out):
    # Re-use the U15 crossing metric with the two physical components of ONE design.
    meta = r["row"]
    base = dict(task=meta["task"], graph=meta["graph"], seed=r["seed"], weight=float(meta["weight"]))
    for b in ("2","4","6","8","11","16"):
        for rule in ("best","last"):
            y = r["scores"][b][rule]
            h = history[meta["case"],b,rule,"shared"+str(r["seed"])]
            common = dict(**base,budget=b,selection=rule,p0=float(h["p0"]),u0=float(h["u0"]))
            out.append(dict(**common,method="external",ok=y["ok"],success=y["win"],
                            p=y["p"],u=y["u"],cost=y["cost"]))
            out.append(dict(**common,method="shared",ok=h["ok"]=="True",success=h["win"]=="True",
                            p=float(h["p"]),u=float(h["u"]),cost=float(h["cost"])))


def cross_score(rows):
    keys = ("task","graph","seed","method","budget","selection")
    for key,g in group(rows,*keys).items():
        pair = tradeoff(g)
        mix = [r["vs_ends"] for r in g if "vs_ends" in r]
        yield dict(zip(keys,key),**pair,mix=len(mix),beats=sum(a < -EPS for a in mix))


def heat_cohorts(rows):
    for (cut,rule,w),g in group((r for r in rows if r["unit"]=="K" and r["cut"]!="native"),
                                "cut","rule","stratum").items():
        for initial in (True,False):
            a = [r for r in g if r["initial"]==initial]
            joint = [r for r in a if r["ok"] and r["shared_ok"]]
            delta = [r["shared_cost"]-r["physical"] for r in joint]
            yield dict(cut=cut,rule=rule,watts=w,initial=initial,n=len(a),joint=len(joint),
                       shared_only=sum(r["shared_ok"] and not r["ok"] for r in a),
                       external_only=sum(r["ok"] and not r["shared_ok"] for r in a),
                       cooler=sum(v<0 for v in delta),delta_K=np.mean(delta) if delta else None)


def recovery_cases(rows):
    missed = (r for r in rows if r["unit"]=="K" and not r["initial"] and
              r["rule"]=="best" and r["cut"]=="full")
    for (case,),g in group(missed,"case").items():
        assert sorted(t["seed"] for t in g)==[0,1]
        g.sort(key=lambda t:t["seed"])
        yield dict(case=case,graph=g[0]["graph"],nodes=g[0]["nodes"],watts=g[0]["stratum"],
                   external=sum(t["ok"] for t in g),shared=sum(t["shared_ok"] for t in g),
                   **{f"{k}{t['seed']}":t[k] for k in ("at","ok","shared_ok","cost","shared_cost") for t in g})


def decompose():
    path = OUT/"lattice"
    proof = get(path/"checks.json")
    assert sha(path/"states.npz")==proof["states"] and sha(path/"lattice.csv")==proof["ledger"]
    assert sha(Path(__file__).with_name("native_lattice.py"))==proof["script"]
    rows = read(path/"lattice.csv")
    assert len(rows)==243
    with np.load(path/"states.npz") as raw:
        for r in rows:
            gamma = float(r["gamma"])
            key = "/".join(r[k] for k in ("label","solver","start"))
            edges,A,j,exact = lattice(int(r["radius"]))
            k = raw[key+"/k"][int(r["best_at"])]
            cost,q,_ = equilibrate(A,j,k)
            assert np.isclose(cost,float(r["best"]),atol=1.e-10,rtol=1.e-9)
            lower = (abs(q)**(2*gamma/(1+gamma))).sum()**(1+1/gamma)/len(edges)**(1/gamma)
            assert lower<=cost+1.e-8
            r["alloc_factor"] = cost/lower
            r["fixed_flow_gain_pct"] = 100*(1.-lower/cost)
            if gamma==1.:
                r["flow_factor"] = lower/exact
                r["optimal_ratio"] = cost/exact
                assert lower>=exact-1.e-8 and np.isclose(r["alloc_factor"]*r["flow_factor"],r["optimal_ratio"])
            yield r


if __name__=="__main__":
    for name,p in get(OUT/"panels/seal.json")["panels"].items():
        assert sha(OUT/"panels"/(name+".pt"))==p["sha256"]
    history = {(r["case"],r["cut"],r["selection"],r["method"]):r for r in baseline()}
    rows,costs,endpoints = [],[],[]
    for kind in ("power","function","heat"):
        for phase in ("valid","public"):
            for rec in verify(kind,phase):
                if phase=="public":
                    rows.extend(flatten(rec,history))
                    if kind=="function":
                        add_specialization(rec,history,endpoints)
                costs.append(dict(kind=kind,phase=phase,case=rec["row"]["case"],seed=rec["seed"],
                                  win=rec["scores"]["native"]["last"]["win"],**rec["bill"]))
    assert len(rows)==960*2*8*2
    write_csv(OUT/"paired.csv.gz",rows)
    write_csv(OUT/"costs.csv",costs)
    write_csv(OUT/"summary.csv",list(summarize(rows)))
    write_csv(OUT/"decomposition.csv",list(decompose()))
    write_csv(OUT/"specialization.csv",list(cross_score(endpoints)))
    write_csv(OUT/"heat_cohorts.csv",list(heat_cohorts(rows)))
    cases = list(recovery_cases(rows))
    assert len(cases)==129
    write_csv(OUT/"heat_recovery.csv",cases)
    print("verified",len(rows),len(costs))
