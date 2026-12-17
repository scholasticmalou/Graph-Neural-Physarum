"""U18 independent ledger checks and matched scorecards. No trained model is run here."""
from pathlib import Path
import math
import numpy as np

from experiments.baselines.matrix_fit import read, sha, EPOCHS, CELLS
from experiments.baselines.eval_external import cuts
from experiments.baselines.report_linear import read as csv_read, group
from experiments.baselines.score_linear import write_csv
from experiments.baselines.report_external import previous, OUT as U16
from experiments.baselines.report_transfer import OUT as U17

SOURCE = Path(__file__).parent
BASE = SOURCE.parents[1]/"archive/genfp_external_matrix_20261216"
ORIGINAL = BASE/"matrix"
FIX = BASE/"pdl_fixed/matrix"
SPEC = SOURCE.parent/"protocols/GENFP_U18_MATRIX_2026-12-16.md"
FORMAL = tuple(k for k in CELLS if not k.startswith("cdu"))


def pin_check(p,old):
    assert p["protocol"]==sha(SPEC)
    assert p["u16"]==sha(U16/"split/manifest.json") and p["u17"]==sha(U17/"panels/seal.json")
    for name,h in p["scripts"].items():
        folder = BASE/"original" if old and name=="matrix_fit" else SOURCE
        assert sha(folder/(name+".py"))==h


def fit_check(folder,cell,seed):
    path = folder/"fit"/(cell+str(seed))
    rec = read(path/"complete.json")
    pin_check(rec["pin"],folder==ORIGINAL)
    assert rec["seed"]==seed and rec["cell"]==cell and rec["epochs"]==EPOCHS[cell.split("_")[1]]
    assert rec["weights"]==sha(path/"end.pt") and rec["history"]==sha(path/"history.json")
    history = read(path/"history.json")
    updates = [t for e in history for t in e["updates"]]
    dual = [t for t in updates if t["phase"]=="dual"]
    exposed = sum(t["n"] for t in updates if t["phase"]=="primal")
    assert exposed==rec["train"]["primal"]==128*rec["epochs"]
    assert sum(t["calls"] for t in updates)==rec["train"]["update_calls"]
    assert rec["params"]==8097
    return dict(cell=cell,seed=seed,version="invalid" if dual and folder==ORIGINAL else "active",
                epochs=rec["epochs"],**rec["train"],seconds=rec["seconds"],weights=rec["weights"],
                positive_target_batches=sum(t["target_max"]>0 for t in dual),
                dead=sum(t["target_max"]>0 and t["inactive"] for t in dual),dual_batches=len(dual),
                positive_used=sum(t.get("old_positive",0) for t in dual),
                object_draws=sum(t.get("objects",0) for t in dual),
                repair_grad=sum(t.get("steps",0) for t in updates),
                max_calls_per_batch=max(t["calls"]//t["n"] for t in updates))


def verify(folder,cell):
    path = folder/"assessment"/cell
    complete = read(path/"complete.json")
    assert complete["pin"]==read(folder/"gate"/(cell+".json"))["pin"]
    assert complete["evaluator"]==sha(SOURCE/"matrix_eval.py")
    for k,h in complete["helpers"].items():
        assert sha(SOURCE/(k+".py"))==h
    for k,h in complete["files"].items():
        assert sha(path/k)==h
    assert complete["weights"]==[sha(folder/"fit"/(cell+str(s))/"end.pt") for s in (0,1)]
    for phase,total in complete["counts"].items():
        keys = set()
        for file in sorted(path.glob(phase+"*.json")):
            part = read(file)
            assert part["sha"]==sha(file.with_suffix(".npz"))
            assert part["lock"]["pin"]==complete["pin"] and part["lock"]["weights"]==complete["weights"]
            assert part["lock"]["phase"]==phase and part["lock"]["cell"]==cell
            with np.load(file.with_suffix(".npz")) as raw:
                for r in part["rows"]:
                    row,s = r["row"],r["seed"]
                    key = row["case"]+"/"+str(s)+"/"
                    assert key not in keys
                    keys.add(key)
                    data = {k:raw[key+k] for k in ("x","cost","gap","count","ok","win","accepted")}
                    x = data["x"]
                    assert len(x)==r["bill"]["loaded"]==r["bill"]["rescore"]
                    assert np.isfinite(x).all() and x.min()>=0 and np.max(abs(x.sum(1)-1))<1.e-9
                    assert data["ok"][0]==r["initial"] and data["cost"][0]==r["cost0"]
                    if cell.startswith("pdl"):
                        assert len(x)==2 and r["bill"]["gradient"]==0
                    else:
                        assert data["accepted"].sum()==1+r["bill"]["gradient"]
                    long = row["task"] in ("T-radiation","W-unequal") if phase!="valid" else cell=="pdl_heat"
                    recalc = cuts(data,"all","FSNet",long)
                    assert recalc==r["scores"]
                    if cell=="pdl_function":
                        p,u = raw[key+"parts"].T
                        w = float(row["weight"] if phase=="public" else row["case"].split("_")[-1])
                        np.testing.assert_allclose(w*np.log(p/p[0])+(1-w)*(u-u[0])/10,data["cost"],atol=1.e-10)
                    yield phase,r
        assert len(keys)==total


def bools(row,fields,prefix=""):
    return {k:row[prefix+k]=="True" for k in fields}


def references():
    for r in previous():
        if r["method"] in ("shared0","shared1"):
            cut = r["cut"]
            if r["task"].startswith("L-") and cut=="16":
                yield dict(r,cut="full")
            yield r


def lookup():
    files = {U16/"water_full.csv.gz":"c85ccd0183c0dc488be5e5a2000c4e24468eff3bd95f4df06122038ae251c7c7",
             U16/"micro_full.csv.gz":"3db10caec9025bd6cfc0c70701e8c3a2709e8955d4fd8f88e44d5e9097f889da",
             U16/"matched.csv.gz":"37f7c771196e9af547cbf936440f7b7eecb8691906ff43390e3e20932570a6bf",
             U17/"paired.csv.gz":"458426b64095152a11bc5888a1722865c7a3654b8c930703dfe86964a47b4866"}
    assert all(sha(f)==value for f,value in files.items())
    h = {(r["case"],int(r["method"][-1]),r["cut"],r["selection"]):r for r in references()}
    previous_fs = {}
    for r in csv_read(U16/"water_full.csv.gz"):
        if r["phase"]=="val" or r["cut"]=="native":
            continue
        key = (r["case"],int(r["seed"]),r["cut"],r["selection"])
        if r["phase"]=="fresh":
            h[key] = dict(task=r["task"],graph=r["graph"],cost0=r["cost0"],cost=r["shared_cost"],
                          ok=r["shared_ok"],win=r["shared_win"])
        previous_fs[key] = dict(**bools(r,("ok","win")),cost=r["cost"],attempts=int(r["attempted"]))
    for r in csv_read(U17/"paired.csv.gz"):
        if r["task"] in ("T-radiation","L-function-guard") and r["cut"]!="native":
            key = (r["case"],int(r["seed"]),r["cut"],r["rule"])
            previous_fs[key] = dict(**bools(r,("ok","win")),cost=r["cost"],attempts=int(r["attempts"]))
    return h,previous_fs


def triples(data):
    h,previous_fs = lookup()
    tasks = {}
    for (cell,phase,k,s),record in data.items():
        if phase=="valid" or cell=="fs_micro":
            continue
        row = record["row"]
        fs = data.get(("fs_micro",phase,k,s)) if cell=="pdl_micro" else None
        if fs:
            assert fs["initial"]==record["initial"] and abs(fs["cost0"]-record["cost0"])<1.e-9
        for cut in ("2","8","16","full"):
            for rule in ("best","last"):
                point = (k,s,cut,rule)
                old = h[point]
                assert old["graph"]==row["graph"] and old["task"]==row["task"]
                if cell!="pdl_function":
                    assert np.isclose(float(old["cost0"]),record["cost0"],rtol=1.e-8,atol=1.e-9)
                base = dict(phase=phase,case=k,graph=row["graph"],seed=s,task=row["task"],cut=cut,
                            rule=rule,initial=record["initial"],weight=row.get("weight",""))
                ref = dict(**bools(old,("ok","win")),cost=old["cost"])
                solver = fs["scores"][cut][rule] if fs else previous_fs[point]
                base["fs_calls"] = fs["scores"][cut]["attempts"] if fs else solver["attempts"]
                base["pdl_calls"] = record["scores"][cut]["attempts"]
                base["shared_loaded"] = 16 if cut=="full" else int(cut)
                extra = row["task"] in ("T-radiation","W-unequal")
                base["shared_total"] = base["shared_loaded"]+(min(15,base["shared_loaded"]) if extra else 0)
                assert base["shared_total"]==int(old.get("complete",base["shared_total"]))
                assert base["fs_calls"]<=(base["shared_total"] if cut=="full" else int(cut))
                assert base["pdl_calls"]==2
                direct = record["scores"][cut][rule]
                for label,r in zip(("shared","fs","pdl"),(ref,solver,direct)):
                    for name in ("ok","win","cost"):
                        base[label+"_"+name] = r[name]
                    assert not r["win"] or r["ok"]
                assert (phase,point) not in tasks
                tasks[phase,point] = base
                yield base
    assert len(tasks)==(1223+128)*2*8


def summarize(rows):
    for key,g in group(rows,"phase","task","cut","rule","weight").items():
        phase,task,cut,rule,weight = key
        for seed in ("both",0,1):
            sub = g if seed=="both" else [r for r in g if r["seed"]==seed]
            info = dict(phase=phase,task=task,cut=cut,rule=rule,weight=weight,seed=seed,n=len(sub),
                        graphs=len({r["graph"] for r in sub}),deficit=sum(not r["initial"] for r in sub))
            for m in ("shared","pdl","fs"):
                info[m+"_win"] = sum(r[m+"_win"] for r in sub)
                info[m+"_ok"] = sum(r[m+"_ok"] for r in sub)
                info[m+"_recover"] = sum(r[m+"_ok"] and not r["initial"] for r in sub)
            for m in ("pdl","fs"):
                paired = [r for r in sub if r["shared_ok"] and r[m+"_ok"]]
                info[m+"_common"] = len(paired)
                info[m+"_shared_lower"] = sum(float(r["shared_cost"])<float(r[m+"_cost"]) for r in paired)
                def delta(r):
                    a,b = float(r["shared_cost"]),float(r[m+"_cost"])
                    return a-b if weight or task=="T-radiation" else math.log(a/b)
                if paired:
                    v = np.mean([np.mean([delta(r) for r in block]) for block in group(paired,"graph").values()])
                    info[m+"_delta"] = v if weight or task=="T-radiation" else 100*np.expm1(v)
            yield info


def scale_audit():
    scale = read(ORIGINAL/"scales.json")
    assert scale["code"]==sha(SOURCE/"matrix_scales.py")
    for key,g in group(scale["rows"],"domain","setting").items():
        base = dict(domain=key[0],setting=key[1],n=len(g),violated=sum(t["excess"]>0 for t in g))
        for k in ("signed","averaged","active_only"):
            base[k+"_ratio"] = np.median([t[k]["ratio"] for t in g])
            base[k+"_reversed"] = sum(t[k]["reverses"] for t in g)
            base[k+"_opposed"] = sum(t[k]["opposes"] for t in g)
        yield base


def run():
    resume = read(ORIGINAL/"resumed.json")
    check = read(ORIGINAL/"precision_check.json")
    assert check["code"]==resume["code"]==read(ORIGINAL/"precision_eval.json")["code"]
    assert check["precision"]["matched"]>=32 and resume["epoch"]==10
    for name,code in resume["code"].items():
        assert sha((BASE/"original" if name=="matrix_fit" else SOURCE)/(name+".py"))==code
    trial = read(ORIGINAL/"fit/fs_micro0/history.json")[10]["updates"]
    for i,r in enumerate(check["rows"]):
        assert all(trial[i][f]==r[f] for f in ("loss","grad","calls","steps"))
    for cell in CELLS:
        record = read(ORIGINAL/"gate"/(cell+".json"))
        assert record["cell"]==cell and record["rows"]
        pin_check(record["pin"],True)
    write_csv(BASE/"scales.csv",list(scale_audit()))
    data,logs,costs = {},[],[]
    for cell in FORMAL:
        folder = ORIGINAL if cell.startswith("fs") else FIX
        if folder==FIX:
            logs.extend(fit_check(ORIGINAL,cell,s) for s in (0,1))
        logs.extend(fit_check(folder,cell,s) for s in (0,1))
        for phase,r in verify(folder,cell):
            name = r["row"]["case"]
            data[cell,phase,name,r["seed"]] = r
            costs.append(dict(cell=cell,phase=phase,case=name,task=r["row"]["task"],seed=r["seed"],
                              **r["bill"],initial=r["initial"],win=r["scores"]["native"]["last"]["win"],
                              ok=r["scores"]["native"]["last"]["ok"]))
    assert not any(t["dead"] for t in logs if t["version"]=="active")
    write_csv(BASE/"training.csv",logs)
    write_csv(BASE/"costs.csv",costs)
    native = []
    for (cell,phase,key,s),r in data.items():
        if cell!="fs_micro" or phase!="public":
            continue
        row = dict(case=key,seed=s,task=r["row"]["task"],graph=r["row"]["graph"],**r["bill"])
        for cut in ("2","8","16","native"):
            b = r["scores"][cut]
            row.update({cut+"_last":b["last"]["win"],cut+"_best":b["best"]["win"],
                        cut+"_calls":b["attempts"],cut+"_first":b["first"],cut+"_held":b["held"]})
        native.append(row)
    assert len(native)==1294
    write_csv(BASE/"fs_micro.csv",native)
    pairs = list(triples(data))
    write_csv(BASE/"paired.csv.gz",pairs)
    write_csv(BASE/"summary.csv",list(summarize(pairs)))
    print("verified",len(data),len(pairs))


if __name__=="__main__":
    run()
