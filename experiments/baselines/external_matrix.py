"""Index measured baselines, native reports and unscored interfaces without pooling tasks."""
from collections import Counter
import csv
import json
from pathlib import Path

from experiments.baselines.lp_admission import ROOT as PREVIOUS, digest
from experiments.baselines.lp_panels import CONFIG, LOCK, OUT as LP
from experiments.baselines import audit_external_fidelity as fidelity
from experiments.baselines.consolidate_coverage import U18, rows as csv_rows
from experiments.coordination.wireless_external import OUT as RADIO, PINS

OUT=Path("archive/genfp_external_matrix_20261217")
CDU=Path("archive/genfp_cdu_interface_20261217/gate.json")
FIELDS=("domain","task","panel","method","role","seed","evidence","budget","postprocess",
        "instances","readings","feasible","criterion","achieved","deficit","recovered",
        "gap_feasible_pct","reported_gap_pct","source","training_epochs","train_run",
        "last_feasible","last_achieved","last_recovered","calls_mean","calls_max",
        "all_512_last_rate","all_512_last_deficit","primary_updates","dual_updates","notes")


def table(path,hashes):
    assert digest(path)==hashes[path.name],path
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def transport(hashes,verified):
    stops={(x["phase"],x["task"],x["method"]):x for x in table(OUT/"solver_stops.csv",verified)
           if x["seed"]=="both"}
    fits={}
    for x in table(OUT/"training_audit.csv",verified):
        info=dict(training_epochs=x["epochs"],primary_updates=x["primal_updates"],dual_updates=x["dual_updates"])
        assert fits.setdefault(x["run"],info)==info
    ends={(x["phase"],x["task"],x["method"]):x for x in csv_rows(U18/"matrix.csv")
          if x["cut"]=="full" and x["rule"]=="last"}
    assert len(ends)==66
    for r in table(PREVIOUS/"transport.csv",hashes):
        if r["seed"] not in ("-","both"):
            continue
        domain=dict(L="linear",M="micro",W="water",T="thermal")[r["task"][0]]
        name=r["method"]
        role={"shared-v1":"internal","FSNet":"adaptation","PDL":"adaptation",
              "one-shot":"internal"}.get(name,"numerical")
        label={"FSNet":"FSNet graph adaptation","PDL":"PDL graph adaptation",
               "one-shot":"one-shot graph predictor"}.get(name,name)
        old_name={"shared-v1":"GenFP","one-shot":"predictor","elastic-SQP":"SQP"}.get(name,name)
        last=ends.pop((r["phase"],r["task"],old_name))
        assert last["readings"]==r["readings"]
        rec=dict(domain=domain,task=r["task"],panel=r["phase"],method=label,
                 role=role,seed=r["seed"],evidence="measured",budget=r["cap"]+" equilibrium cap",
                 instances=r["configs"],readings=r["readings"],feasible=r["feasible"],
                 criterion="restore if deficient; improve if initially feasible",achieved=r["success"],
                 last_feasible=last["feasible"],last_achieved=last["success"],last_recovered=last["recover"],
                 deficit=r["deficit"],recovered=r["recover"],source=(PREVIOUS/"transport.csv").as_posix())
        if name=="shared-v1":
            rec.update(evidence="internal",notes="archived shared v1; frozen across comparison")
        x=stops.pop((r["phase"],r["task"],name),None)
        if role=="adaptation" or name=="one-shot":
            assert x and x["cap"]==r["cap"] and x["n"]==r["readings"]
            for key,field in (("ok","feasible"),("win","achieved"),("recover","recovered")):
                assert x["cap_best_"+key]==rec[field] and x["cap_last_"+key]==rec["last_"+field]
            rec.update(evidence="task_adaptation" if name!="one-shot" else "internal",
                       **fits[x["run"]],train_run=x["run"],calls_mean=x["cap_calls_mean"],
                       calls_max=x["cap_calls_max"],notes="fixed last epoch; project graph model, not paper scores",
                       postprocess="author L-BFGS" if name=="FSNet" else "none")
            if name=="PDL" and r["task"]=="L-function-guard":
                rec["notes"]="4 outer rounds; seed 0: no positive old multiplier used"
        yield rec
        if name=="FSNet":
            yield dict(rec,budget="solver stop (50 L-BFGS iterations max)",evidence="solver_stop",
                       feasible=x["run_best_ok"],achieved=x["run_best_win"],recovered=x["run_best_recover"],
                       last_feasible=x["run_last_ok"],last_achieved=x["run_last_win"],
                       last_recovered=x["run_last_recover"],calls_mean=x["run_calls_mean"],
                       calls_max=x["run_calls_max"],source=(OUT/"solver_stops.csv").as_posix(),
                       notes="same graph-adapted weights; not cap-matched or paper-native")
    assert not ends and len(stops)==4
    for (phase,task,name),x in stops.items():
        assert name=="CDU-U16" and x["cap"]=="8"
        yield dict(domain="micro",task=task,panel=phase,method="CDU micro adaptation",role="adaptation",
                   seed="both",evidence="scale_diagnostic",budget="8 equilibria (initial + 7 candidates)",
                   **fits[x["run"]],train_run=x["run"],instances=int(x["n"])//2,
                   readings=x["n"],feasible=x["cap_best_ok"],achieved=x["cap_best_win"],
                   last_feasible=x["cap_last_ok"],last_achieved=x["cap_last_win"],
                   deficit=x["deficit"],recovered=x["cap_best_recover"],last_recovered=x["cap_last_recover"],
                   calls_mean=x["cap_calls_mean"],calls_max=x["cap_calls_max"],
                   criterion="restore if deficient; improve if initially feasible",
                   notes="U16 branch scale imbalance; not wireless CDU",source=(OUT/"solver_stops.csv").as_posix())


def wireless(verified):
    names={"admm":("WMMSE-ADMM","numerical","measured"),"credit":("D2","internal","internal"),
           "relay":("D3","internal","internal"),"raw":("projection predictor","ablation","internal"),
           "qp":("graph predictor + exact QP","project_control","projection_control"),
           "constant":("constant + QP","numerical","measured"),
           "100":("split replay","diagnostic","solver_replay"),
           "400":("split replay","diagnostic","solver_replay")}
    source=OUT/"wireless_scopes.csv"
    for r in table(source,verified):
        name=r["arm"]
        key=name if name in names else name[:-1].rstrip("_")
        method,role,scope=names[key]
        post="none"
        if r["repair"]=="15+QP":
            post,scope="15 points + one QP verification","posthoc_repair"
        elif key in ("qp","constant"):
            post="quadprog"
        elif key.isdigit():
            post=key+" splitting iterations"
        trained=key in ("100","400","qp","raw")
        yield dict(domain="wireless",task="rate-QoS",panel="feasible-231-of-512",method=method,
                   role=role,seed="-" if name==key else name[-1],evidence=scope,
                   budget=r["paid"]+" rate points",postprocess=post,instances=231,
                   readings=r["eligible"],feasible=r["best"],last_feasible=r["last"],
                   criterion="delivered rate >= 3",achieved=r["rate3"],source=source.as_posix(),
                   all_512_last_rate=r["all_rate"],all_512_last_deficit=r["all_deficit"],
                   training_epochs=24 if trained or key in ("credit","relay") else None,
                   train_run="projection" if trained else "credit" if key in ("credit","relay") else None,
                   primary_updates=120 if trained else 504 if key in ("credit","relay") else None,
                   notes="473 feasible train; not author PiNet" if trained else
                         "BCD with 30 ADMM and 40 bisection steps; cold" if key=="admm" else "")
    gate=json.loads(CDU.read_text())
    assert gate["trial"] and gate["split"]=="train" and gate["channels"]==PINS["train"]
    assert gate["steps"]==7 and gate["reload_match"] and gate["costs"][0]["max_rate_error"]<1e-4
    for script,field in [("replay","script"),("preflight","adapter")]:
        assert gate[field]==digest(f"experiments/coordination/wireless_cdu_{script}.py")
    yield dict(domain="wireless",task="rate-QoS",panel="train interface",method="CDU",
               role="native",evidence="interface_only",budget="7 rate points",source=str(CDU))


def linear_programs(old,new):
    for r in table(PREVIOUS/"published_lp.csv",old):
        yield dict(domain="LP",task="packing" if r["task"]=="Packing" else "covering",
                   panel="author "+r["train_scale"]+" to "+r["author_scale"],method=r["method"],
                   role="native" if r["method"]=="GD-Net" else "paper_comparator",
                   evidence="published_only",instances=r["n"],training_epochs=10000,
                   postprocess="paper restoration",
                   reported_gap_pct=r["reported_relative_gap_pct"],source=str(PREVIOUS/"published_lp.csv"))
    for task in ("packing","covering"):
        yield dict(domain="LP",task=task,panel="independent-S",method="HiGHS",role="reference",
                   evidence="measured",seed="-",budget="primal + dual",instances=100,readings=100,
                   feasible=100,criterion="primal-dual check",achieved=100,source=str(PREVIOUS/"lp_cases.csv"))
    for folder,hashes in [(PREVIOUS,old),(LP,new)]:
        for r in table(folder/"lp_summary.csv",hashes):
            learned=folder==LP
            if learned and r["seed"]!="both":
                continue
            name={"gd":"GD-Net","gcn":"GCN (connected)"}.get(r.get("method"))
            if not learned:
                name="uniform" if r["cut"]=="1" else "fixed-price"
            yield dict(domain="LP",task=r["task"],panel="independent-S",method=name,
                       role="adaptation" if learned else "numerical",seed=r.get("seed","-"),
                       evidence="short_run_only" if learned else "measured",
                       training_epochs=CONFIG["epochs"] if learned else None,
                       primary_updates=CONFIG["epochs"]*((CONFIG["train"]+CONFIG["batch"]-1)//CONFIG["batch"]) if learned else None,
                       budget="4 layers" if learned else r["cut"]+" directions",
                       postprocess=r.get("mode","common"),instances=100,readings=r["n"],
                       feasible=r.get("feasible",r["n"]),criterion="feasible gap <= 10%",
                       achieved=r["within10"],gap_feasible_pct=r["mean_gap_pct"],
                       source=str(folder/"lp_summary.csv"))


def collect():
    old=json.loads((PREVIOUS/"coverage.json").read_text())
    air=json.loads((RADIO/"manifest.json").read_text())
    new=json.loads((LP/"evaluation.json").read_text())
    assert new["stamp"][LOCK.name]==digest(LOCK)
    assert old["wireless"]==digest(RADIO/"manifest.json")
    audit=json.loads((OUT/"audit.json").read_text())
    assert audit["script"]==digest(fidelity.__file__)
    for path,expected in audit["inputs"].items():
        assert digest(path)==expected,path
    for folder,files in ((OUT,audit["files"]),(RADIO,air["files"]),(PREVIOUS,old["artifacts"]),(LP,new["files"])):
        for name,expected in files.items():
            assert digest(folder/name)==expected,name
    assert old["sources"][(U18/"matrix.csv").as_posix()]==digest(U18/"matrix.csv")
    rows=[*transport(old["artifacts"],audit["files"]),*wireless(audit["files"]),
          *linear_programs(old["artifacts"],new["files"])]
    keys=set()
    for r in rows:
        key=tuple(r.get(k) for k in FIELDS[:9])
        assert key not in keys,key
        keys.add(key)
        if r["evidence"] not in ("published_only","interface_only"):
            assert 0<=int(r["achieved"])<=int(r["feasible"])<=int(r["readings"])
            assert int(r["readings"])==int(r["instances"])*(2 if r["seed"]=="both" else 1)
        else:
            assert "achieved" not in r and "feasible" not in r
    return rows


if __name__=="__main__":
    rows=collect()
    OUT.mkdir(exist_ok=True)
    target=OUT/"matrix.csv"
    with target.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    totals=Counter(r["evidence"] for r in rows)
    inputs=[PREVIOUS/"coverage.json",RADIO/"manifest.json",LP/"evaluation.json",CDU,LOCK,OUT/"audit.json"]
    related=[PREVIOUS/name for name in ("dn.csv","common_cost.csv","development.csv")]
    pins=json.loads(inputs[0].read_text())["artifacts"]
    assert all(digest(path)==pins[path.name] for path in related)
    (OUT/"index.json").write_text(json.dumps(dict(counts=totals,table=digest(target),script=digest(__file__),
        joint_and_stress={path.as_posix():pins[path.name] for path in related},
        inputs={str(p):digest(p) for p in inputs}),indent=2))
    print(totals,Counter(r["domain"] for r in rows))
