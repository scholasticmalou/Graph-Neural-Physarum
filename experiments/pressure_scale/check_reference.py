"""Roundtrip the P1d measurements before using the new accounting code."""
import sys
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[2]
ref = root/"archive/sec_y_loop_20261214"
sys.argv[1:] = list(map(str, (ref,ref,root/"experiments/sec_y_loop",ref)))
import score

p0 = root/"archive/absolute_service_20261214"
manifest = score.read(ref/"runs.json")
rows = []
for name, digest in manifest["files"].items():
    path=ref/"runs"/name
    i, task, s, arm=path.stem.split("_")
    if arm not in score.ARMS:
        continue
    assert score.sha(path)==digest
    with np.load(path) as z:
        packet=dict(z)
    score.checked(packet,arm)
    header=score.read(p0/"eval"/(i+".json"))
    rec,=[v for v in header["rows"] if v["task"]==task and v["arm"]==arm[:-1] and v["seed"]==int(s)]
    for j,key in enumerate(header["keys"]):
        meta=dict(key=key,tag=header["tag"],head=header["head"],size=header["split"].split("_")[-1],
                  panel=int(i),offset=j,seed=int(s),task=task)
        row,_=score.base.trajectory(meta,arm,packet,j)
        w=rec["w1"][j]
        row.update(w1=w["diss"],w1_ok=int(w["ok"]))
        rows.append(row)
assert len(rows)==9600
result=score.score(rows)
wide=result["groups"]["wide"]["slices"]["all"]
assert [wide[k]["ok"] for k in score.ARMS]==[706,786,716,790]
assert all(result["groups"][task]["paired"][k]["only_right"]==0
           for k in score.ARMS for task in ("nominal","tight","wide"))
assert not result["gate"]["transfer"]
print("PASS", {k:v["ok"] for k,v in wide.items()},result["nominal"]["sec0/ood1/p0"])
