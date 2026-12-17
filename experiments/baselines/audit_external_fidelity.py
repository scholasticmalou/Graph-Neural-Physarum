"""Rebuild external-method evidence from the archived development trajectories only."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.baselines.consolidate_coverage import U16, U17, U18, OUT as OLD, WIRELESS, rows
from experiments.baselines.lp_admission import digest
from experiments.coordination.wireless_external import PINS, score

OUT = Path("archive/genfp_external_matrix_20261217")
PROTOCOL = Path("experiments/protocols/GENFP_EXTERNAL_FIDELITY_2026-12-17.md")
C3 = Path("archive/genfp_c3_dist_20261217/held")
NATIVE = Path("results/GENFP_BASELINE_NATIVE_2026-12-14.json")
PANELS = (U16/"split/manifest.json",U17/"panels/seal.json")
SPEC = [Path(f"experiments/protocols/GENFP_U{x}_2026-12-16.md")
        for x in ("16_FIT", "17_FAIR", "18_MATRIX")]
# Folder names identify training runs, not claims about the original papers.
TRAIN = {
    "micro": (U16, 24), "water": (U16, 24),
    "function": (U17, 16), "power": (U17, 16), "heat": (U17, 8),
    "fs_micro": (U18/"matrix", 24),
    **{"pdl_"+k: (U18/"pdl_fixed/matrix", n) for k,n in
       (("function",16), ("water",24), ("micro",24), ("heat",8))}
}


def read(f):
    return json.loads(f.read_text(encoding="utf-8"))


def save(name, records):
    with (OUT/name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=records[0].keys())
        w.writeheader()
        w.writerows(records)


def training():
    for f,key in zip(PANELS,("groups","panels"),strict=True):
        seen=defaultdict(set)
        for name,s in read(f)[key].items():
            ids=set(s["ids"])
            known=seen[name.split("_")[0]]
            assert len(ids)==s["graphs"] and ids.isdisjoint(known),name
            known.update(ids)
            assert digest(f.parent/(name+".pt"))==s.get("hash",s.get("sha256")),name
    active = {(r["cell"],int(r["seed"])):r for r in rows(U18/"training.csv") if r["version"]=="active"}
    assert len(active)==10
    for cell,(root,n) in TRAIN.items():
        for seed in (0,1):
            folder = root/"fit"/f"{cell}{seed}"
            d = read(folder/"complete.json")
            assert d.get("cell",d.get("kind"))==cell and d["seed"]==seed and d["epochs"]==n
            proto = SPEC[0 if root==U16 else 1 if root==U17 else 2]
            assert d["pin"].get("spec",d["pin"].get("protocol"))==digest(proto)
            if root in (U16,U17):
                assert d["pin"]["data"]==digest(PANELS[int(root==U17)])
            else:
                assert all(d["pin"][k]==digest(f) for k,f in zip(("u16","u17"),PANELS))
            assert d["weights"]==digest(folder/"end.pt") and d["history"]==digest(folder/"history.json")
            history = read(folder/"history.json")
            assert sum(h.get("width",1) for h in history)==n
            updates = [u for h in history for u in h["updates"]]
            assert all(np.isfinite(u["grad"]) and np.isfinite(u["loss"]) for u in updates)
            primal = [u for u in updates if u.get("phase","primal")=="primal"]
            dual = [u for u in updates if u.get("phase")=="dual"]
            calls = sum(u["calls"] for u in updates)
            checks = sum(h.get("check_calls",0) for h in history)
            positive = sum(u.get("old_positive",0) for u in dual)
            if "train" in d:
                v = active[cell,seed]
                assert d["weights"]==v["weights"] and int(v["dead"])==0
                assert positive==int(v["positive_used"])
                assert calls==d["train"]["update_calls"] and checks==d["train"]["check_calls"]
            else:
                assert not checks and d["calls"]==calls
            if cell.startswith("pdl_"):
                assert len(history)==4 and dual
            yield dict(run=cell, seed=seed, epochs=n, params_primary_or_combined=d["params"],
                       outer=len(history) if dual else None, primal_updates=len(primal),
                       dual_updates=5*len(primal) if cell=="micro" else len(dual),
                       primary_examples=sum(u["n"] for u in primal),
                       positive_old=positive if dual else None, update_calls=calls, check_calls=checks,
                       history=d["history"], weights=d["weights"], protocol=proto.as_posix(),
                       folder=folder.as_posix())


def selectors(cost, ok, accepted, limit):
    """Independent prefix reconstruction; no infeasible or unpaid trial can be selected."""
    n = min(len(cost),limit)
    assert n>0 and len(cost)==len(accepted)==len(ok) and accepted[0]
    assert np.isfinite(cost).all()
    def best(mask):
        ids = np.flatnonzero(mask[:n])
        return int(ids[np.argmin(cost[ids])]) if len(ids) else -1
    return dict(last=int(np.flatnonzero(accepted[:n])[-1]), best=best(ok),
                accepted_best=best(ok & accepted))


def batches(cell,root):
    if root==U16:
        for phase in (("public","fresh") if cell=="water" else ("public",)):
            for f in sorted((root/"assess"/f"{cell}_{phase}").glob("run*.json")):
                yield phase,f
    elif root==U17:
        for f in sorted((root/"assessment"/f"{cell}_public").glob("batch*.json")):
            yield "public",f
    else:
        for phase in ("public","fresh"):
            for f in sorted((root/"assessment"/cell).glob(phase+"*.json")):
                yield phase,f


def method_name(cell,task):
    if cell=="micro":
        return "CDU-U16"
    if cell.startswith("pdl_"):
        return "PDL"
    if task in ("L-power","L-function-plain"):
        return "one-shot"
    return "FSNet"


def trajectory(row, raw, cell, phase, ledger):
    task,case = row["row"]["task"],row["row"]["case"]
    method = method_name(cell,task)
    seed = str(row["seed"]) if "seed" in row else row["method"][-1]
    prefix = case+"/"+row.get("method",seed)+"/"
    cost,ok,win,accepted = [raw[prefix+k] for k in ("cost","ok","win","accepted")]
    x = raw[prefix+"x"]
    assert len(x)==len(cost) and np.isfinite(x).all()
    assert len(cost)==row["bill"]["loaded"] and not (win & ~ok).any()
    assert ok[0]==row.get("initial",row.get("ok0"))
    cap = 8 if cell=="micro" else 31 if task in ("W-unequal","T-radiation") else 16
    record = dict(phase=phase,task=task,method=method,case=case,seed=seed,
                  graph=row["row"]["graph"],run=cell,cap=cap,initial=int(ok[0]),
                  repair_gradients=row["bill"]["gradient"])
    for setting,limit in [("cap",cap),("run",len(cost))]:
        kind = "8" if cell=="micro" else "full" if setting=="cap" else "native"
        s = row["scores"][kind]
        count = min(limit,len(cost))
        assert count==s["attempts"]
        record[setting+"_calls"] = count
        indices=selectors(cost,ok,accepted,limit)
        for mode,j in indices.items():
            valid,success = j>=0 and bool(ok[j]), j>=0 and bool(win[j])
            if mode!="accepted_best":
                prev = s[mode]
                assert (j,valid,success)==(prev["at"],prev["ok"],prev["win"])
                if j>=0:
                    np.testing.assert_allclose(cost[j],prev["cost"],rtol=1e-10,atol=1e-10)
            key = setting+"_"+mode
            record[key+"_ok"] = int(valid)
            record[key+"_win"] = int(success)
            if mode=="best":
                # The line search can evaluate an endpoint twice, with and without gradients.
                # A later confirmation is diagnostic only; it never changes the paid prefix.
                kind_of_best = "none"
                if valid:
                    match=np.all(x.reshape(len(x),-1)==x[j].reshape(1,-1),axis=1)&accepted
                    kind_of_best=("accepted" if accepted[j] else "repeated_in_cap" if match[:count].any()
                                  else "confirmed_later" if match.any() else "trial_only")
                record[setting+"_best_status"]=kind_of_best
                if setting=="cap" and cell!="micro":
                    prior = ledger.pop((phase,task,case,method,seed))
                    assert prior["graph"]==record["graph"] and prior["initial"]==str(bool(ok[0]))
                    assert prior["ok"]==str(valid) and prior["success"]==str(success)
                    if valid:
                        assert np.isclose(cost[j],float(prior["cost"]),atol=1e-9,rtol=1e-8)
    return record


def transport_audit(fits, pins):
    ledger = {(r["phase"],r["task"],r["case"],r["method"],r["seed"]):r
              for r in rows(OLD/"ledger.csv") if r["method"] in ("FSNet","one-shot","PDL")}
    assert len(ledger)==6300
    results = []
    for cell,(root,_) in TRAIN.items():
        expected = [v["weights"] for v in fits if v["run"]==cell]
        for phase,f in batches(cell,root):
            data = read(f)
            lock = data.get("lock",data.get("pin"))
            weights = lock["weights"]
            if isinstance(weights,dict):
                weights = [weights[str(i)] for i in (0,1)]
            assert weights==expected,(cell,f)
            assert data["sha"]==digest(f.with_suffix(".npz"))
            pins[f.as_posix()]=digest(f)
            with np.load(f.with_suffix(".npz")) as z:
                for r in data.get("rows",data.get("results")):
                    if root==U16 and not r["method"].startswith(("FSNet","CDU")):
                        continue
                    results.append(trajectory(r,z,cell,phase,ledger))
    assert not ledger and len(results)==7594
    assert len({(r["phase"],r["task"],r["case"],r["method"],r["seed"]) for r in results})==len(results)
    return results


def summarize(records):
    groups = defaultdict(list)
    for r in records:
        for seed in (r["seed"],"both"):
            groups[r["phase"],r["task"],r["method"],seed].append(r)
    out=[]
    for (panel,task,method,seed),g in sorted(groups.items()):
        assert len(g)==len({r["case"] for r in g})*(2 if seed=="both" else 1)
        a=dict(phase=panel,task=task,method=method,seed=seed,run=g[0]["run"],n=len(g),
               deficit=sum(1-r["initial"] for r in g),cap=g[0]["cap"],
               over_cap=sum(r["run_calls"]>r["cap"] for r in g),
               run_gradients_mean=np.mean([r["repair_gradients"] for r in g]))
        for setting in ("cap","run"):
            counts=[r[setting+"_calls"] for r in g]
            a[setting+"_calls_mean"]=np.mean(counts)
            a[setting+"_calls_max"]=max(counts)
            for status in ("repeated_in_cap","confirmed_later","trial_only"):
                a[setting+"_"+status]=sum(r[setting+"_best_status"]==status for r in g)
            for mode in ("best","accepted_best","last"):
                k=setting+"_"+mode
                a[k+"_ok"]=sum(r[k+"_ok"] for r in g)
                a[k+"_win"]=sum(r[k+"_win"] for r in g)
                a[k+"_recover"]=sum(r[k+"_ok"] for r in g if not r["initial"])
        out.append(a)
    return out


def rate_stats(scores, mask):
    good = np.isfinite(scores).all(axis=-1) & (scores[:,:,2]<=1e-8)
    best = np.where(good,scores[:,:,0],-np.inf).max(axis=1)
    assert not np.isfinite(best[~mask]).any()
    last = scores[:,-1]
    finite = np.isfinite(last).all(1)
    # Never report means on only the few split iterates that happened to stay in box.
    return dict(eligible=int(mask.sum()), valid_box=int(finite[mask].sum()),
                last=int(good[mask,-1].sum()), best=int(np.isfinite(best[mask]).sum()),
                rate3=int((best[mask]>=3.).sum()), rate325=int((best[mask]>=3.25).sum()),
                all_rate=last[:,0].mean() if finite.all() else None,
                all_deficit=last[:,1].mean() if finite.all() else None,
                possible_rate=last[mask,0].mean() if finite[mask].all() else None,
                possible_deficit=last[mask,1].mean() if finite[mask].all() else None)


def radio_audit():
    from experiments.coordination.verify_wireless_external import audit
    audit()
    assert digest(C3/"draws.npz")==PINS["fresh"]
    assert digest(C3/"fresh/done.json")==read(WIRELESS/"reused.json")["origin"]
    pins=read(C3/"fresh/done.json")["files"]
    with np.load(C3/"draws.npz") as f:
        h,mask,start=f["h"].astype(float),f["feasible"].astype(bool),f["stage"]==0
        np.testing.assert_array_equal(f["ids"][start],np.arange(len(h)))
    assert len(h)==512 and mask.sum()==231
    summaries={(r["method"],int(r["budget"])):r for r in rows(WIRELESS/"returns.csv")}
    paths={}
    for seed in (0,1):
        weight=Path("distributed")/f"credit_{seed}"/"last.pt"
        hist=read(C3.parent/weight.with_name("history.json"))
        assert hist["sha"]==read(C3/"lock.json")["hashes"][weight.as_posix()]==digest(C3.parent/weight)
        assert len(hist["rows"])==24 and sum(r["updates"] for r in hist["rows"])==504
        assert len(read(WIRELESS/f"projection_{seed}.json")["epochs"])==24
        for kind in ("relay","credit"):
            f=C3/"fresh"/f"{kind}_{seed}.npz"
            assert digest(f)==pins[f.name]
            with np.load(f) as values:
                paths[kind+str(seed)]=score(h,values["power"][start])
    with np.load(WIRELESS/"admm.npz") as f:
        cold=np.full((len(h),1,100),.25)
        paths["admm"]=score(h,np.concatenate([cold,f["power"]],axis=1))
    with np.load(WIRELESS/"projection.npz") as f:
        np.testing.assert_array_equal(f["ids"],np.flatnonzero(mask))
        for k in f.files:
            if k=="ids" or k.startswith("kkt"):
                continue
            p=f[k]
            valid=(p.min(1)>=-1.e-10)&(p.max(1)<=1+1.e-10)
            track=np.full((len(h),1,3),np.nan)
            track[np.flatnonzero(mask)[valid]]=score(h[mask][valid],p[valid,None].clip(0.,1.))
            paths[k]=track
    out=[]
    with np.load(WIRELESS/"evaluation.npz") as f:
        np.testing.assert_array_equal(f["possible"],mask)
        assert set(paths)==set(f.files)-{"possible"}
        for k,v in paths.items():
            np.testing.assert_allclose(v,f[k],atol=1e-10,rtol=1e-10,equal_nan=True)
            for cut in ((7,16,51) if k=="admm" else (7,16) if v.shape[1]>1 else (1,)):
                r=rate_stats(v[:,:cut],mask)
                prev=summaries[k,cut]
                assert (r["best"],r["last"],r["rate3"],r["rate325"])==tuple(
                    int(prev[j]) for j in ("found","last","at_q3","at_q3_25"))
                out.append(dict(arm=k,paid=cut,repair="as_run",**r))
    with np.load(WIRELESS/"repair_audit.npz") as f:
        for prev in rows(WIRELESS/"repair.csv"):
            k=prev["arm"]
            end=score(h[mask],f[k][:,None])
            # Match the registered 15+1 budget, not 16+1.
            v=np.concatenate([paths[k][mask,:15],end],axis=1)
            r=rate_stats(v,np.ones(len(end),bool))
            assert (r["best"],r["last"],r["rate3"],r["rate325"])==tuple(
                int(prev[j]) for j in ("retained","after_ok","over3","over325"))
            r.update(all_rate=None,all_deficit=None)
            out.append(dict(arm=k,paid=16,repair="15+QP",**r))
    return out


def original_tasks():
    d=read(NATIVE)
    for name,s in d["fsnet_convex_summary"].items():
        cases=[v for v in d["fsnet"][name] if v["batch"]==512]
        assert sorted(v["seed"] for v in cases)==[2025,2027,2029]
        assert all(v["n"]==2000 for v in cases)
        gap=np.mean([v["mean"][0] for v in cases])*100
        assert np.isclose(gap,s["gap_percent"]) and s["execution_verified"]
        yield dict(method="FSNet",task=name.upper(),seeds=3,epochs=100,per_seed=2000,
                   published_gap_pct=s["table_B1_percent"],rerun_gap_pct=gap,source=NATIVE.as_posix())
    pi=d["pi_native"]
    assert sorted(v["seed"] for v in pi)==list(range(5)) and all(v["n"]==1024 for v in pi)
    yield dict(method="PiNet",task="dc3_simple_1",seeds=5,epochs=50,per_seed=1024,
               published_gap_pct=None,rerun_gap_pct=np.mean([v["gap_percent"] for v in pi]),
               source=NATIVE.as_posix())


def main():
    from experiments.baselines.verify_lp_external import run
    base=read(OLD/"coverage.json")
    assert digest(OLD/"ledger.csv")==base["artifacts"]["ledger.csv"]
    assert digest(WIRELESS/"manifest.json")==base["wireless"]
    for path,expected in base["sources"].items():
        assert digest(path)==expected,path
    fits=list(training())
    pins={}
    raw=transport_audit(fits,pins)
    print("transport:",len(fits),"fits,",len(raw),"trajectories",flush=True)
    radio=radio_audit()
    assert len(run())==8
    print("wireless:",len(radio),"readouts; LP: 8 checks")
    tables={"training_audit.csv":fits,"transport_cases.csv":raw,"solver_stops.csv":summarize(raw),
            "wireless_scopes.csv":radio,"original_tasks.csv":list(original_tasks())}
    OUT.mkdir(parents=True,exist_ok=True)
    for name,records in tables.items():
        save(name,records)
    sources=[PROTOCOL,NATIVE,*SPEC,*PANELS,U18/"training.csv",OLD/"coverage.json",WIRELESS/"manifest.json",
             C3/"draws.npz",C3/"fresh/done.json",C3/"lock.json"]
    log=dict(script=digest(__file__),inputs={f.as_posix():digest(f) for f in sources},
             batches=pins,files={k:digest(OUT/k) for k in tables})
    (OUT/"audit.json").write_text(json.dumps(log,indent=2))


if __name__=="__main__":
    main()
