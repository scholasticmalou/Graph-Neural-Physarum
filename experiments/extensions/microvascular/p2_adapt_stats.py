"""Check training isolation and compare X25 with the complete X24 matrix."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np
from p2_feedback_stats import (ROOT,HERE,ARCHIVE,verify_gate,baseline,append_run,
                               analyze,read,sha,T)

HOME = ROOT/"archive/micro_feedback_adapt_20261216"
STEM = "GENFP_MICRO_FEEDBACK_ADAPT_2026-12-16"
X22 = ROOT/"archive/micro_joint_20261216"


def verify_fit():
    gate = read(HOME/"gate.json")
    proof = read(HOME/"fit/sealed.json")
    program = dict(parent=sha(ARCHIVE/"release/complete.json"),
                   model=sha(HERE/"p2_adapt.py"),protocol=sha(HOME/(STEM+".md")),
                   gate=sha(HERE/"p2_adapt_gate.py"))
    for f in ("p2_adapt.py","p2_adapt_gate.py","p2_adapt_fit.py"):
        assert sha(HERE/f)==sha(HOME/f)
    assert gate["lock"]==program and sha(ROOT/f"experiments/protocols/{STEM}.md")==program["protocol"]
    stamp = dict(gate=sha(HOME/"gate.json"),model=program,trainer=sha(HERE/"p2_adapt_fit.py"))
    assert proof["lock"]==stamp and len(proof["jobs"])==8
    for name,h in proof["jobs"].items():
        folder = HOME/"fit"/name
        assert sha(folder/"done.json")==h
        result = read(folder/"done.json")
        lock = result["source"]
        arm,seed = lock["arm"],lock["seed"]
        tag = gate["checks"][str(seed)]["cpu"][arm]
        assert lock["start"]==tag["parent"] and lock["parts"]==tag["groups"] and lock["lock"]==stamp
        assert lock["fixed"]==tag["frozen"] and all(v!=result["parts"][k] for k,v in lock["parts"].items())
        assert set(result["parts"])==({"quota","step","base","coord"} if arm.endswith("_live") else {"quota","step"})
        assert sha(folder/"history.json")==result["history"] and sha(folder/"e24.pt")==result["hash"]
        history = read(folder/"history.json")
        old = read(X22/f"fit/joint{seed}/history.json")
        assert len(history)==len(old)==192
        guards = [(item["step"],f) for item in history for f in item["fixes"] if f["n"]>8]
        receipt = folder/"refinement.json"
        if guards:
            repair = read(receipt)
            assert repair["repair"]==sha(HERE/"p2_balance_precision.py")==sha(HOME/"p2_balance_precision.py")
            assert repair["worker"]==sha(HERE/"p2_adapt_recover.py")==sha(HOME/"p2_adapt_recover.py")
            assert repair["training"]==stamp["trainer"]
            for h,((step,raw),fix) in enumerate(zip(guards,repair["corrections"],strict=True)):
                assert raw["index"]==fix["i"] and raw["before"]==fix["initial"] and raw["after"]==fix["corrected"]
                assert fix["corrected"]<1e-8 and fix["flow_vs_60digits"]<1e-8
                failed=(step-repair["stopped_at"])*128+(raw["t"]+1)*8 if h==0 else 0
                T["PRECISION"].append(dict(arm=arm,seed=seed,step=step,t=raw["t"],
                                           failed=failed,replay=failed,**fix))
        else:
            assert not receipt.exists()
        for r,p in zip(history,old,strict=True):
            assert all(p[k]==r[k] for k in ("lr","step","ids","damaged","event"))
            assert r["cost"]["equilibria"]==r["cost"]["all_systems"]==128
            active = 120 if arm.startswith("global") else 0
            for k,n in {"factor":1,"forward":3,"transpose":1}.items():
                assert r["response"].get(k,0)==n*active
            np.testing.assert_allclose(r["move"],np.array(r["alpha"])*r["planned"],rtol=0,atol=2e-12)
            assert np.isfinite(r["losses"]).all() and np.isfinite(r["power"]).all()
        for epoch in range(24):
            b = history[8*epoch:8*epoch+8]
            summary = dict(arm=arm,seed=seed,epoch=epoch+1,seconds=sum(d["seconds"] for d in b),
                           lr=b[0]["lr"],loss=np.mean([d["losses"] for d in b]),
                           theta=np.mean([d["theta"] for d in b]),alpha=np.mean([d["alpha"] for d in b]),
                           mean_TV=100*np.mean([d["move"] for d in b]),
                           last=sum(np.sum(np.array(d["slack"][-1])>=0) for d in b))
            for k in tag["groups"]:
                for metric,fn in [("peak",max),("clips",sum),("norm",np.mean)]:
                    summary[k+"_"+metric] = fn([d["gradients"][k][metric] for d in b])
            T["LEARN"].append(summary)
        for part in ("small","D","N","event"):
            stat = HOME/f"release/{name}_{part}.json"
            assert read(stat)["weight"]==result["state"]
            if arm.endswith("_heads"):
                with np.load(ARCHIVE/f"release/ref{seed}_{part}.npz") as ref, np.load(stat.with_suffix(".npz")) as test:
                    for k in ref:
                        if k.endswith(("/initial_s","/initial_f")):
                            np.testing.assert_array_equal(test[k],ref[k])
    return dict(lock=stamp,seal=sha(HOME/"fit/sealed.json"))


def collect():
    idx = baseline()
    before = append_run(ARCHIVE,verify_gate(ARCHIVE),idx)
    after = append_run(HOME,verify_fit(),idx)
    return idx,before,after


if __name__=="__main__":
    idx,before,after = collect()
    analyze(before+after,["joint","anchor","brake","both",*after],STEM,HOME/"report")
