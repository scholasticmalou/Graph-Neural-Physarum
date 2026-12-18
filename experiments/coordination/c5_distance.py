"""Offline remaining distance, and a separate one-step pure service LP control."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix


def solve(c,a,b,x):
    res = linprog(c,a,b,bounds=np.stack((np.zeros_like(x),x),1),method="highs-ds",
                  options={"primal_feasibility_tolerance":1e-9,"dual_feasibility_tolerance":1e-9})
    if not res.success:
        raise ValueError(res.message)
    return res.x


def work(idx):
    h = gains[idx]
    u = (2**1.5-1)/h.diagonal()[:50]
    k = -u[:,None]*h[:50]
    np.fill_diagonal(k,1.)
    one = np.ones(100)
    out = []
    if possible[idx]:
        a = csr_matrix(-k)
        floor = np.linalg.solve(k[:, :50],u)
        assert floor.min()>0 and floor.max()<=1+1e-8
        for data in arms:
            row = []
            for x in data[idx]:
                if (x[:50]-floor).min() < -1e-9:
                    row.append(np.inf)
                elif (k@x-u).min()>=-1e-10:
                    row.append(0.)
                else:
                    y = solve(-one,a,-u,x)
                    assert (k@y-u).min()>-1e-7
                    row.append(max(float((x-y).sum()),0.))
            out.append(row)
    # One LP per step. No feasibility label, oracle or distance in this policy.
    mat = csr_matrix(np.vstack((np.c_[k,np.zeros((50,50))],
        np.c_[k,-np.eye(50)],np.r_[one,np.zeros(50)])))
    x = one
    seq = [x]
    for _ in range(15):
        m = k@x-u
        cost = np.r_[np.zeros(100),np.ones(50)]
        upper = np.r_[x,np.maximum(0,-m)]
        q = solve(cost,mat,np.r_[m.clip(0),m,10],upper)[:100]
        x = x-q
        seq.append(x)
    return out,seq


if __name__=="__main__":
    import multiprocessing as mp
    root = Path(sys.argv[1])
    batch = np.load("held/draws.npz")
    gains,possible = batch["h"],batch["feasible"]
    assert np.array_equal(batch["ids"][batch["stage"]==0],np.arange(512))
    keys = sorted(p.stem for p in root.glob("*_net_*.npy"))
    assert len(keys)==12
    arms = [np.load(root/(key+".npy"))[batch["stage"]==0] for key in keys]
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=6,mp_context=mp.get_context("fork")) as pool:
        records = list(pool.map(work,range(len(gains)),chunksize=3))
    np.save(root/"LP.npy",np.array([r[1] for r in records]))
    d = np.array([r[0] for r in records if r[0]])
    np.savez(root/"distance.npz",keys=keys,d=d)
    print(d.shape,time.monotonic()-start)
