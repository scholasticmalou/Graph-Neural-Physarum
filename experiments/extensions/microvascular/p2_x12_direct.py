"""Aggregate N300 fixed-state diagnostics. These quantities are not causal changes to T15."""
from pathlib import Path
import csv
import hashlib
import json
import sys
import numpy as np

folder=Path(__file__).resolve().parents[3]/"archive/micro_dual_path_20261215"
dest=Path(sys.argv[1])
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
summary=json.loads((folder/"channel/check.json").read_bytes())
assert summary["code"]==sha(Path(__file__).with_name("p2_x12_channels.py"))
assert summary["release"]==sha(folder/"release/complete.json")
rows=[]
for tag,sig in summary["jobs"].items():
    f=folder/"channel"/(tag+".npz")
    assert sha(f)==sig
    with np.load(f) as packet, np.load(folder/"release"/(tag+".npz")) as data:
        for side in ("D","N","event"):
            key="300_"+side+"/"
            get=lambda k:packet[side+"/"+k]
            r=get("dist")
            active=get("active")
            assert get("replay").max()<1.e-11
            np.testing.assert_allclose(r,data[key+"dist"],rtol=1.e-8,atol=1.e-11)
            assert np.array_equal(active,data[key+"on"]>0)
            good=data[key+"ok"]
            for name,mask in (("all",np.ones_like(active)),("active",active),("quiet",~active),
                              ("failed",~good[:-1]),("drop",good[:-1]&~good[1:])):
                if not mask.any():
                    continue
                z={k:get(k)[mask].sum() for k in ("message","explicit","residual","dist")}
                z["near"]=data[key+"near"][mask].sum()
                z["max_error"]=get("replay").max()
                rows.append(dict(arm=tag[:-1],seed=tag[-1],panel=side,phase=name,
                                 n=mask.sum(),cases=r.shape[1],**z))
dest.mkdir(exist_ok=False)
p=dest/"GENFP_MICRO_DUAL_PATH_2026-12-15_DIRECT.csv"
with p.open("x",encoding="utf8",newline="") as fp:
    w=csv.DictWriter(fp,fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
print(len(rows),sha(p))
