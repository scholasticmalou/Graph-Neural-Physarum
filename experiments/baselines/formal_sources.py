"""Native reproduction ledger. Source archives remain on the lab machine, not in the repository."""
import importlib.metadata as md
import json
import sys
from pathlib import Path
import hashlib
import xml.etree.ElementTree as et
import numpy as np
from statistics import mean
import tarfile

NAME="GENFP_BASELINE_NATIVE_2026-12-14"
LOCK={"fsnet_author":"826457df85302da8c7553977ce74a4ee18d1b362",
      "gwtf_author":"6960299389007f472c8996737d9f6e32612d5856",
      "pinet":"f258b3d5e1b2f3732eea2d198627693b5c2ca22b"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    env={d.name:d.version for d in md.distributions() if d.name.lower() in
         ('torch','torch-geometric','jax','jaxlib','flax','optax','numpy','scipy','pandas','pytest','networkx')}
    isolated={p:{d.name:d.version for d in md.distributions(path=[p])}
              for p in ["deps","fsdeps","gwdeps","gwsource","pimat"]}
    # torch_scatter was rebuilt from source; it supersedes the binary in gwdeps.
    files={}
    for k in LOCK:
        folder=Path(k)
        arc=Path(k+".tgz")
        with tarfile.open(arc) as t:
            source={}
            for f in t:
                if f.isfile():
                    s=hashlib.sha256(t.extractfile(f).read()).hexdigest()
                    assert s==sha(folder/f.name),f.name
                    source[f.name]=s
        if k=="gwtf_author":
            source["train_test.py"]=sha(folder/"train_test.py")
        files[k]=dict(commit=LOCK[k],archive=sha(arc),sha256=source)
    cases=et.parse("pi_native.xml").getroot().find("testsuite")
    assert len(cases.findall("testcase"))==12 and all(int(cases.get(k))==0 for k in ("skipped","errors","failures"))
    fs=json.loads(Path("fs_native.json").read_text())
    totals={}
    for key in ("qp","qcqp","socp"):
        assert fs[key+"_gate"]
        group=[r for r in fs[key] if r["batch"]==512]
        assert {r["seed"] for r in group}=={2025,2027,2029}
        pct=100*mean(r["mean"][0] for r in group)
        table={"qp":.015,"qcqp":.035,"socp":.159}[key]
        totals[key]=dict(means=np.mean([r["mean"] for r in group],0).tolist(),
                         gap_percent=pct, table_B1_percent=table, difference_pp=pct-table,
                         table_B1_parity=False, execution_verified=True,
                         sd=np.std([r["mean"] for r in group],0,ddof=1).tolist(),
                         max_error=max(r["error"] for r in fs[key]),
                         wall_mean_sec=mean(r["wall"] for r in group))
    gw=json.loads(Path("gwtf.json").read_text())
    change=np.array(gw["after_m"])-np.array(gw["before_m"])
    assert np.all(change>=0) and np.isclose(change.sum(),gw["AC_m"]) and gw["epochs"]==100
    pi_runs=[]
    for s in range(5):
        folder=Path("pinet" if s==0 else f"pi_run_{s}")/"src/benchmarks"
        for file in ("QP/run_qp.py","QP/load_qp.py","model.py","configs/benchmark_small_autotune.yaml"):
            assert sha(folder/file)==sha(Path("pinet/src/benchmarks")/file)
        file,=(folder/"QP/results/dc3_simple_1/benchmark_small_autotune").glob("*/results.npz")
        with np.load(file,allow_pickle=False) as z:
            assert int(z['n_epochs'])==50 and int(z['n_iter_test'])==50
            ref=z["opt_obj_test"]
            pred=z["obj_fun_test"]
            assert ref.shape==pred.shape==(1024,1) and np.all(ref!=0)
            rs=np.mean((pred-ref)/np.abs(ref))
            pi_runs.append(dict(seed=s,sha=sha(file),n=len(ref),file=str(file),gap_percent=100*float(rs),
                seconds=float(z["training_time"]),mean_obj=float(pred.mean()),reference=float(ref.mean()),
                eq=float(z["eq_viol_test"].mean()),ineq=float(z["ineq_viol_test"].mean()),
                worst_ineq=float(z["ineq_viol_test"].max())))
    doc=dict(root=str(Path.cwd()),python=sys.version,environment=env,overlays=isolated,
             sources=files,fsnet=fs,fsnet_convex_summary=totals,pi_native=pi_runs,
             pi_tests={t.get('name'):t.get("time") for t in cases.findall("testcase")},
             pi_seconds=cases.get("time"),pi_match=json.loads(Path("parity.json").read_text()),gwtf=gw)
    Path(NAME+".json").write_text(json.dumps(doc,indent=2,allow_nan=False))
    print(totals)


if __name__=="__main__":
    main()
