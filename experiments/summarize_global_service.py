"""Keep the Pair definitions exactly, report joint, post-recovery and signal audits."""
import json
from pathlib import Path
from statistics import fmean,median
import numpy as np

import summarize_condition as main
import summarize_condition_pairs as pairs
import audit_condition_release as release
import audit_global_gradients as grad
from summarize_competition import read,digest


def summarize():
    arms=("pair","global")
    main.summarize(arms=arms,comparisons=(("global","pair"),),filename="metrics.json")
    pairs.summarize((*main.ALL[:4],*arms))
    release.summary(False,arms=arms)
    grad.summarize()
    d=read(Path("metrics.json"))
    ref=read(Path("paired/GENFP_CONDITION_2026-12-12.json"))
    for k,v in d["groups"].items():
        assert v["pair"]==ref["groups"][k]["pair"]
    joint=read(Path("pairs.json"))
    assert joint["wide/head1"]["pair"]["joint"]==20
    ratios={}
    far={}
    for s in (0,1):
        history=read(Path(f"out/global{s}/history.json"))
        for r in history:
            for head in ("all",0,1):
                data=np.array([u["ratio"] for u in r["updates"] if head=="all" or u["head"]==head])
                ratios[f"{s}/{r['epoch']}/{head}"]=dict(mean=data.mean((0,2)).tolist(),
                                      median=np.median(data,axis=(0,2)).tolist(),task=r["task"])
        for h in (0,1):
            for name in ("global","pair","silent"):
                rows=read(Path(f"remote/{name}{s}_{h}.json"))
                assert len(rows)==20
                values=[r["log_ratio"] for r in rows if r]
                if name!="global":
                    assert max(values)==0
                far[f"{name}{s}/{h}"]=dict(total=len(rows),eligible=len(values),
                    changed=sum(v>1e-9 for v in values),median_log=median(values),
                    median_ratio_pct=100*float(np.expm1(median(values))),
                    median_edge_sd=median(r["rms"] for r in rows if r),maximum=max(values))
    d.update(joint=joint,release=read(Path("release/summary.json")),context=ratios,remote=far,
             gradients=read(Path("cosines.json")),lock=digest(Path("locked.json")))
    dest=Path("GENFP_GLOBAL_SERVICE_2026-12-12.json")
    dest.write_text(json.dumps(d,allow_nan=False))
    print("verified",digest(dest))


if __name__=="__main__":
    summarize()
