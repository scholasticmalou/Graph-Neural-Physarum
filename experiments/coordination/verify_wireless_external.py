"""Read-only C4-W result check. Does not load upstream source, private data or models."""
import json
from pathlib import Path

import numpy as np

from experiments.coordination.wireless_external import OUT,PROTOCOL,sha
from experiments.coordination.wireless_compare import load,returns,TOL


def read(name):
    return json.loads((OUT/(name+".json")).read_text())


def summary(x):
    samples=np.random.default_rng(741).choice(x,(5000,len(x))).mean(1)
    return dict(mean=x.mean(),interval=np.percentile(samples,[2.5,97.5]).tolist(),
                median=np.median(x),wins=int((x>1e-10).sum()),n=len(x))


def audit():
    here=Path(__file__).parent
    m=read("manifest")
    assert m["script"]==sha(here/"wireless_compare.py")
    for name,value in m["files"].items():
        assert sha(OUT/name)==value,name
    for file,src in (("reused","external"),("admm","admm"),("projection","pinet"),
                     ("repair_audit","repair_audit")):
        note=read(file)
        assert note["protocol"]==sha(PROTOCOL)
        assert note["common"]==sha(here/"wireless_external.py")
        assert note["script"]==sha(here/f"wireless_{src}.py")
    assert read("cpu")["script"]==sha(here/"wireless_external_timing.py")
    with np.load(OUT/"evaluation.npz") as f:
        panel=dict(f)
    ok=panel["possible"]
    assert ok.sum()==231 and len(ok)==512
    baseline=load("admm")
    raw=load("reused")
    for tag in ("credit0","credit1","relay0","relay1"):
        np.testing.assert_array_equal(raw[tag],panel[tag])
    np.testing.assert_array_equal(baseline["values"],panel["admm"])
    controls=load("repair_audit")
    result=dict(zip(read("repair_audit")["order"],controls["rates"],strict=True))
    assert all(np.isfinite(v).all() and len(v)==231 for v in result.values())
    difference={}
    for i,n in enumerate((201,196)):
        w=read(f"projection_{i}")
        assert w["weights"]==sha(OUT/f"projection_{i}.pt") and len(w["epochs"])==24
        assert w["protocol"]==sha(PROTOCOL.with_name("GENFP_C4_WIRELESS_PROJECTION_2026-12-17.md"))
        scores=panel[f"relay{i}"][ok]
        value,_=returns(scores,16)
        assert np.isfinite(value).sum()==n
        qp=returns(panel[f"qp_{i}"][ok],1)[0]
        np.testing.assert_allclose(result[f"qp{i}"],qp)
        common=np.isfinite(value)
        delta=result[f"relay{i}"]-result["admm"]
        weak=scores[:,14,2]>TOL
        difference[i]=dict(raw_on_common=summary(value[common]-qp[common]),
                           before_ok=summary(delta[~weak]),before_miss=summary(delta[weak]))
    mid=lambda arm:(result[arm+"0"]+result[arm+"1"])/2
    return dict(checked=len(m["files"]),per_seed=difference,
                d3_vs_admm_repaired=summary(mid("relay")-result["admm"]),
                d3_vs_d2_repaired=summary(mid("relay")-mid("credit")),
                d3_repaired_vs_qp=summary(mid("relay")-mid("qp")))


if __name__=="__main__":
    print(json.dumps(audit(),indent=2))
