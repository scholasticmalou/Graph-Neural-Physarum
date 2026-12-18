"""One-sided H=1 expressibility certificates; never called by the policy."""
from pathlib import Path
import json
import numpy as np
from scipy.optimize import linprog

from experiments.coordination.wireless_external import score


def main():
    out = Path("archive/genfp_c5_sync_20261218")
    batch = np.load("archive/genfp_c3_dist_20261217/held/draws.npz")
    ok = batch["feasible"]
    h = batch["h"][ok]
    rows = []
    for seed in (0,1):
        p = np.load(out/f"B_net_{seed}_1.npy")[batch["stage"]==0][ok]
        failed = score(h,p)[:,:,2].min(1)>1e-8
        for j in np.flatnonzero(failed):
            x = p[j,-2]
            u = (2**1.5-1)/h[j].diagonal()[:50]
            f = u[:,None]*h[j,:50]
            np.fill_diagonal(f,0)
            k = np.eye(50,100)-f
            m = k@x-u
            row = dict(seed=seed,case=int(np.flatnonzero(ok)[j]))
            for mode in ("old","sufficient","necessary"):
                cap = np.r_[m.clip(0),x[50:]]
                upper = cap if mode=="old" else np.r_[(m+f@cap).clip(0),x[50:]]
                mat,b = k,m
                if mode=="sufficient":
                    # No self release for deficient users. Others draw only on U.
                    upper[:50][m<0] = 0
                    mat = np.vstack([k,np.c_[np.eye(50),-f[:,50:]][m>=0]])
                    b = np.r_[m,m[m>=0]]
                res = linprog(np.ones(100),mat,b,bounds=np.c_[np.zeros(100),upper],
                              options={"primal_feasibility_tolerance":1e-9})
                if not res.success:
                    assert res.status==2
                passed = bool(res.success and res.fun<=10+1e-9)
                row[mode] = passed
                if passed and mode=="sufficient":
                    r = res.x
                    a = np.zeros(50)
                    # Direct witness replay is separate from LP feasibility.
                    for _ in range(120):
                        avail = (m+f@np.r_[a*cap[:50],r[50:]]).clip(0)
                        a = np.divide(r[:50],avail,out=np.zeros(50),where=avail>0).clip(0,1)
                    raw = np.r_[a*(m+f@np.r_[a*cap[:50],r[50:]]).clip(0),r[50:]]
                    y = x-raw*(10/max(10.,raw.sum()))
                    row["replayed"] = bool(score(h[j:j+1],y[None,None])[0,0,2]<=1e-8)
            rows.append(row)
    print(len(rows),{key:sum(r.get(key,False) for r in rows)
                     for key in ("old","sufficient","replayed","necessary")})
    (out/"last.json").write_text(json.dumps(rows,indent=2))


if __name__=="__main__":
    main()
