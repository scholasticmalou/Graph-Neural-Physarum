"""Validation diagnosis: how well does an outgoing load statistic rank useful releases?"""
import argparse
from pathlib import Path
import numpy as np
from .decision_audit import GAMMA
from .report_c3 import save


def probe(path, out):
    with np.load(path) as f:
        x = f["p"]
        i = f["ids"]
        h = f["h"][i]
        stage = f["stage"]
        valid = f["feasible"][i]
    idx = np.arange(h.shape[1])
    direct = h[:, idx, idx].copy()
    h[:,idx,idx] = 0
    base = 1+(h@x[...,None])[...,0]
    r = np.log2(1+direct*x/base)
    cap = x.copy()
    cap[:,:50] = np.maximum(0,x[:,:50]-GAMMA*base[:,:50]/direct[:,:50])
    # A single-coordinate witness generated offline. Never an input to the policy.
    u = cap*.5
    eps = np.eye(100)[None,:,:]*u[:,None,:]
    trial = x[:,None,:]-eps
    change = np.log2(1+direct[:,None,:]*trial/(1+trial@h.transpose(0,2,1))).sum(2)-r.sum(1)[:,None]
    score = 1-np.exp2(-r)
    half = 1-np.log2(1+np.exp2(-r))
    rows = []
    for name,weight in (("unit",np.ones_like(r)), ("half",half)):
        c = (h.transpose(0,2,1)@(weight/base)[...,None])[...,0]
        # Compare fixed proxy ranks, never an optimization metric or teacher signal.
        est = c*x-score
        chosen = np.argmax(np.where(cap>0, est, -np.inf),axis=1)
        for j in np.flatnonzero(valid):
            rows.append(dict(draw=i[j],stage="ABC"[stage[j]],kind=name,idx=chosen[j],
                             gain=change[j,chosen[j]], best=change[j].max(),
                             demandless_fraction=1-(x[j]*c[j]).sum()/np.sum(1-1/base[j])))
    save(out,rows)
    for st in "ABC":
        for name in ("unit","half"):
            gains=[t["gain"] for t in rows if t["stage"]==st and t["kind"]==name]
            print(st,name,len(gains),np.mean(gains),np.sum(np.array(gains)>0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    probe(args.input,args.output)
