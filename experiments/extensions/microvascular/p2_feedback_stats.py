"""Join X24+ compact rollouts with X22 and reproduce the original clustered gates."""
import csv
from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
import p2_x20_stats as ref
from p2_x20_stats import ROOT, read, sha, T, PANELS, SIDES

HERE = Path(__file__).resolve().parent
OLD = ROOT/"results/GENFP_MICRO_JOINT_READOUT_2026-12-16_PATHS.csv"
ORIG = "5710a9e05e3b8fe12f97c76dc7329eac7c47566c7bb945a8ef9aa2e5f1f85bc2"
ARCHIVE = ROOT/"archive/micro_feedback_transfer_20261216"
STEM = "GENFP_MICRO_FEEDBACK_TRANSFER_2026-12-16"
INTEGERS = "j T1 T15 ok ok1 ok5 held ever first exit failed n unmet rq_ok".split()
REAL = "gap area total net p0 power relative rq_power alpha planned".split()


def baseline():
    assert sha(OLD) == ORIG
    index = {}
    with OLD.open(encoding="utf8",newline="") as fp:
        for r in csv.DictReader(fp):
            for k in INTEGERS:
                r[k] = int(r[k]) if r[k] else None
            for k in REAL:
                r[k] = float(r[k]) if r[k] else None
            if r["arm"] == "joint":
                index[r["seed"],r["batch"],r["side"],r["j"]] = r
            T["PATHS"].append(r)
    assert len(index)==894
    return index


def verify_gate(home):
    gate = read(home/"gate.json")
    assert gate["lock"]["parent"]=="abd2ba6ff81f184a75bbc1d14f8285af8734bf9f2853e6a68fb8a8c65ffa1324"
    for lab,c in gate["checks"].items():
        assert lab in ("0","1") and c["delta"]<1e-6
        for kind in ("cpu","cuda"):
            assert c[kind]["kcl"] < 1e-8 and c[kind]["local_kcl"] > 1e-8
    for name,part in [("model","transfer"),("gate","gate")]:
        fname = f"p2_feedback_{part}.py"
        assert sha(HERE/fname)==gate["lock"][name]==sha(home/fname)
    assert sha(home/(STEM+".md"))==gate["lock"]["spec"]==sha(ROOT/f"experiments/protocols/{STEM}.md")
    return dict(source=gate["lock"],gate=sha(home/"gate.json"),eval=sha(HERE/"p2_feedback_eval.py"))


def packet_summary(arm,seed,block,info,data,index):
    batch,side = block.rsplit("_",1)
    panel = batch if batch.isdigit() else "legacy"
    meta = dict(arm=arm,panel=panel,batch=batch,side=side,seed=seed)
    n = info["n"]
    calls = info["calls"]
    assert calls["equilibria"]==calls["all_systems"]==n*16 and info["writes"]==15
    assert calls["peak_mass"]<1e-8 and data["wrong"].max()<1e-8 and data["mass"].max()<3.e-12
    ok,p = data["ok"], data["power_t"]
    assert p.shape==(16,n) and (p>0).all()
    assert np.array_equal(ok,data["gap_t"]<=1e-6) and np.array_equal(ok,data["margin"]>=0.)
    np.testing.assert_allclose(data["moves"],data["planned"]*data["alpha"],rtol=0,atol=2e-12)
    lower = (data["margin"][1:]-.02)/.02
    debit, reward = .02*np.logaddexp(0.,-lower), np.exp(-np.logaddexp(0.,-lower))
    later = 1-reward
    discount = 1-(later[::-1].cumsum(0)[::-1]-later)/15
    L = (debit+1-reward*discount/(1+p[1:]/p[:1])).mean(0)
    np.testing.assert_allclose(data["loss"],L,rtol=1e-11,atol=1e-11)
    hist = info["history"]
    labels = [(hist[e["graph_idx"]],e["occluded_edge"]) for e in info["events"]] if side=="event" else [(k,"") for k in hist]
    assert len(labels)==n
    T["COST"].append(dict(**meta,n=n,seconds=info["seconds"],peak=calls["peak_mass"],
                          equilibria=calls["equilibria"],fixes=len(info["fixes"]),
                          **{k:info["response"].get(k,0) for k in ["law","factor","forward","transpose"]}))
    for i,(graph,event) in enumerate(labels):
        prev = index[seed,batch,side,i]
        assert prev["graph"]==graph and prev["occluded"]==str(event)
        assert np.isclose(prev["p0"],p[0,i],rtol=1.e-10) and ok[0,i]==bool(int(prev["states"][0]))
        states = "".join(str(int(x)) for x in ok[:,i])
        pair = ok[:,i] & (p[:,i]/p[0,i]<1-1.e-8)
        row = dict(**meta,j=i,graph=graph,occluded=str(event),states=states,p0=p[0,i],power=p[-1,i],
                   relative=p[-1,i]/p[0,i],T1=int(pair[1]),T15=int(pair[-1]),ok=int(ok[-1,i]),
                   ok1=int(ok[1,i]),ok5=int(ok[5,i]),held=int("1" in states and "10" not in states),
                   ever=int("1" in states),first=(states+"1").index("1"),exit=states.find("10")+1,
                   failed=states[1:].count("0"),gap=data["gap_t"][-1,i],area=data["gap_t"][1:,i].sum(),
                   n=data["targets"][i],unmet=data["unmet_t"][-1,i],total=100*data["moves"][:,i].sum(),
                   net=100*data["net"][i],rq_ok=prev["rq_ok"],rq_power=prev["rq_power"],
                   alpha=data["alpha"][:,i].mean(),planned=100*data["planned"][:,i].sum())
        if arm=="ref":
            assert all(row[k]==prev[k] for k in (*INTEGERS,"states"))
            for k in REAL:
                if row[k] is not None:
                    np.testing.assert_allclose(row[k],prev[k],rtol=1e-10,atol=1.e-11)
        else:
            T["PATHS"].append(row)
    # The alarm refers to the executed displacement; on the brake arm it is the local memory.
    before = ok[:-1]
    alert = data["actual_pred"]<0
    truth = ~ok[1:]
    for name,tm in [("all",slice(None)),("T1",slice(0,1)),("T2_5",slice(1,5)),("T6_15",slice(5,15))]:
        use = before[tm]
        loss,bad = truth[tm],alert[tm]
        T["RESPONSE"].append(dict(**meta,period=name,n=use.size,at_risk=use.sum(),exit=(use&loss).sum(),
            hit=(use&loss&bad).sum(),fp=(use&~loss&bad).sum(),served=(~loss).sum(),
            delay=(~use&~loss).sum(),brakes=(data["alpha"][tm]<data["original_alpha"][tm]).sum(),
            TV=100*data["moves"][tm].mean(),plan=100*data["planned"][tm].mean(),
            alpha=data["alpha"][tm].mean(),theta=data["theta"][tm].mean(),
            err=np.abs(data["actual_pred"][tm]-data["margin"][1:][tm]).mean(),
            raw_bad=(data["pred"][tm]<0).sum()))

def append_run(home,lock,index):
    manifest = read(home/"release/complete.json")
    assert manifest["lock"]==lock
    arms = tuple(manifest["arms"])
    assert len(manifest["jobs"])==8*len(arms)
    doc = read(ARCHIVE/"gate.json")
    for key,h in manifest["jobs"].items():
        file = home/f"release/{key}.json"
        assert sha(file)==h
        meta = read(file)
        arm,seed = meta["policy"],str(meta["seed"])
        assert meta["lock"]==lock and arm in arms and key.startswith(arm+seed+"_")
        if home==ARCHIVE:
            assert meta["weight"]==doc["checks"][seed]["cpu"]["weight"]
        assert meta["hash"]==sha(file.with_suffix(".npz"))
        with np.load(file.with_suffix(".npz")) as raw:
            for block,info in meta["fields"].items():
                d = {k.split("/")[1]:raw[k] for k in raw if k.startswith(block+"/")}
                packet_summary(arm,seed,block,info,d,index)
    for name in arms:
        assert sum(r["n"] for r in T["COST"] if r["arm"]==name)==894
    return [a for a in arms if a!="ref"]


def paired(new,comparisons):
    graphs = [sorted({r["graph"] for r in T["PATHS"] if r["panel"]==p}) for p in PANELS]
    all_graphs = sum(graphs,[])
    assert len(set(all_graphs))==len(all_graphs)==112
    order = {g:i for i,g in enumerate(all_graphs)}
    rng = np.random.default_rng(1214)
    draws = np.column_stack([rng.multinomial(n,[1/n]*n,5000) for n in map(len,graphs)])
    def interval(vals):
        vals = vals[np.isfinite(vals)]
        if not len(vals):
            return dict(low=None,high=None)
        a,b = np.quantile(vals,[.025,.975])
        return dict(low=a,high=b)
    for side in ("pair","event","N","D"):
        ids = defaultdict(dict)
        for r in T["PAIR" if side=="pair" else "PATHS"]:
            if side!="pair" and r["side"]!=side:
                continue
            key = (r["seed"],r["batch"],r["j"])
            ids[r["arm"]][key] = r
        for arm in new:
            for base in comparisons:
                if base==arm:
                    continue
                assert set(ids[arm])==set(ids[base])
                pairs = [(r,ids[base][k]) for k,r in ids[arm].items()]
                assert all(l["graph"]==r["graph"] for l,r in pairs)
                idx = [order[l["graph"]] for l,_ in pairs]
                n = len(idx)
                weights = draws@np.bincount(idx,minlength=112)
                def total(values):
                    return draws@np.bincount(idx,weights=values,minlength=112)
                for metric in (("T1","T15") if side=="pair" else ("ok","T15","held")):
                    diff = np.array([l[metric]-r[metric] for l,r in pairs])
                    T["DELTA"].append(dict(arm=arm,ref=base,side=side,metric=metric,n=n,
                        plus=(diff>0).sum(),minus=(diff<0).sum(),value=100*diff.mean(),
                        **interval(100*total(diff)/weights)))
                if side=="pair":
                    continue
                valid = np.array([l["ok"] and r["ok"] for l,r in pairs],dtype=float)
                delta = np.log([l["power"]/r["power"] for l,r in pairs])
                den = total(valid)
                keep = den>0
                # A resampled graph cluster can have an empty common feasible set.
                selected = total(valid*delta)[keep]/den[keep]
                T["DELTA"].append(dict(arm=arm,ref=base,side=side,metric="common_power",n=valid.sum(),
                    plus=((delta<0)&(valid>0)).sum(),minus=((delta>0)&(valid>0)).sum(),
                    value=100*np.expm1(delta@valid/valid.sum()) if valid.any() else None,
                    **interval(100*np.expm1(selected))))
                if not keep.all():
                    T["SUPPORT"].append(dict(arm=arm,ref=base,side=side,n=int(valid.sum()),
                                             available=int(keep.sum()),draws=len(keep)))
                if side=="event":
                    eligible = [(l,r) for l,r in pairs if max(l["first"],r["first"])<=10]
                    def held5(z):
                        return int(not z["exit"] or z["exit"]>z["first"]+5)
                    T["WINDOW"].append(dict(arm=arm,ref=base,both_5=len(eligible),
                        held5=sum(held5(a) for a,b in eligible),ref_held5=sum(held5(b) for a,b in eligible),
                        arm_last=sum(a["first"]==15 for a,b in pairs),ref_last=sum(b["first"]==15 for a,b in pairs)))


def analyze(new,comp,stem,dest):
    ref.NEW = tuple(["direct","joint",*new])
    ref.ARMS = tuple([*ref.ARMS,"joint",*new])
    ref.STEM = stem
    ref.analyze()
    with redirect_stdout(StringIO()):
        ref.verify()
    paired(new,comp)
    for a in ("ratio10","anchor","direct","joint",*new):
        for seed in ("all","0","1"):
            z = [v for v in T["VERDICT"] if v["arm"]==a and v["seed"]==seed]
            assert len(z)==4
            row = dict(arm=a,seed=seed,**{k:sum(v[k] for v in z) for k in
                            ("n","T1","T15","D","N","events","rescue1","rescue5","ever","end","held","win")})
            T["SUMMARY"].append(row)
            if seed=="all":
                print(a,*list(row.values())[2:])
    for row in T["GATES"]:
        if row["arm"] in new:
            print(row["arm"],row["combined"],row["legacy_first"],row["legacy_last"],
                  row["legacy_end"],row["legacy_held"],row["large_last"],row["large_both"],
                  row["large_end"],row["large_held"],round(row["rq"],2))
    for rows in T.values():
        assert rows
    ref.export(dest)


if __name__=="__main__":
    index = baseline()
    lock = verify_gate(ARCHIVE)
    new = append_run(ARCHIVE,lock,index)
    analyze(new,["joint","anchor","brake","local","both"],STEM,ARCHIVE/"report")
