"""Read only: recover the executed-action preview from the saved next error."""
import csv
import json
import hashlib
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent
release=root/"release"
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert digest(release/"complete.json")=="367017e4a5ff294f10d84f6f52e8d32d51892192d41141f95ade82a4dba84a6a"
index=json.loads((release/"complete.json").read_bytes())
rows=[]
for arm in ("state","constant"):
    for seed in (0,1):
        k=arm+str(seed)
        proof=release/(k+".json")
        assert digest(proof)==index["jobs"][k]
        with np.load(release/(k+".npz")) as compact:
            assert digest(release/(k+".npz"))==json.loads(proof.read_bytes())["compact"]
            for tag,meta in json.loads(proof.read_bytes())["fields"].items():
                batch,side=tag.rsplit("_",1)
                path=root/"fields"/k/(tag+".npz")
                assert digest(path)==meta["raw"]
                with np.load(path) as z:
                    target=z["tgt"]
                    scale=z["qmin"].clip(.1)
                    actual=(np.abs(z["Q"])-z["qmin"]+1.e-6)/scale
                    actual[:,~target]=np.inf
                    observed=actual.min(2)
                    ok=z["ok"]
                    np.testing.assert_array_equal(observed>=0,ok)
                    # On actions 1..14, the error at the next decision stores
                    # m_real - m_preview for that same tube at the actual dose.
                    estimate=actual[1:15]-z["error"][1:]
                    forecast=estimate.min(2)
                    full=compact[tag+"/pred"][:14]
                    pre,post=ok[:14],ok[1:15]
                    at_risk=pre&~post
                    first=(at_risk.cumsum(0)==1)&at_risk
                    for case,mask in [("first",first),("exits",at_risk),("holds",pre&post),
                                      ("restored",~pre&post),("failed",~pre&~post)]:
                        i,j=np.where(mask)
                        victim=actual[1:15][mask].argmin(1)
                        err=estimate[i,j,victim]-observed[1:15][mask]
                        rows.append(dict(arm=arm,seed=seed,panel=batch if batch.isdigit() else "legacy",
                            batch=batch,side=side,case=case,n=len(i),full_bad=int((full[mask]<0).sum()),
                            actual_bad=int((forecast[mask]<0).sum()),above_band=int((forecast[mask]>.02).sum()),
                            abs_diff=np.abs(err).sum(),bias=err.sum(),min_witness=int((forecast[mask]<-1.e-10).sum())))
file=root/"GENFP_MICRO_EXECUTION_2026-12-15_CALIBRATION.csv"
with file.open("w",encoding="utf8",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
print("CALIBRATION",len(rows),digest(file))
