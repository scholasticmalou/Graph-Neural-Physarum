"""Instrumentation fidelity: same decisions, module identities and permutation tests."""
from pathlib import Path

import numpy as np
import torch

from p2_trace_blocks import (JOBS, OUT, X5, X4, lock, read, sha, save, models, observe, census, ops)


def check():
    result=read(OUT/"gate.json")
    assert result["lock"]==lock()
    assert result["gate"]==sha(Path(__file__))
    return sha(OUT/"gate.json")


def task(key):
    g0,mask,items=next(census(int(key[-1])))
    sel=torch.tensor([1,2,5,9,15,16,19,23])
    g=g0.slice(sel)
    occ=mask[sel]
    assert occ.any(1).all()
    order=torch.tensor([3,0,2,1,4,7,5,6])
    reverse=torch.arange(g.edge_mask.size(1)-1,-1,-1)
    report={}
    for dev in ("cpu","cuda"):
        nets=models(key,dev)
        for mode in ("z","p"):
            x,ref=observe(nets,key,g,occ,mode)
            exact,control=observe(nets,key,g,occ,mode,False)
            for k in exact:
                assert np.array_equal(exact[k],x[k]),(k,key,dev,mode)
            other,perm=observe(nets,key,g.slice(order),occ[order],mode)
            z,single=observe(nets,key,g.slice(torch.tensor([0])),occ[:1],mode)
            # Edge reordering tests invariant summaries independent of edge storage.
            e,flipped=observe(nets,key,ops.reorder(g,reverse),occ[:,reverse],mode)
            checks={}
            for k in ("ok","theta","Q","x","m_current","m_gru_in","p_feature","m_four"):
                vals=x[k].astype(float)
                err=lambda v,w:float(np.max(np.abs(v-w)/(1+np.abs(v))))
                ordered=e[k]
                if k in ("Q","x","m_current","m_gru_in"):
                    ordered=ordered[:,:,reverse.numpy()]
                results=[err(vals[order.numpy()],other[k]),err(vals[:1],z[k]),err(vals,ordered)]
                if dev=="cuda":
                    results.append(err(stored[mode][k].astype(float),vals))
                assert max(results)<1.e-5,(key,mode,k,results)
                checks[k]=results
            if dev=="cpu":
                if mode=="z":
                    stored={}
                stored[mode]=x
            report[dev+"_"+mode]=dict(checks=checks,cost=[ref,control,perm,single,flipped])
            print(key,dev,mode,max(max(r) for r in checks.values()),flush=True)
    return report


if __name__=="__main__":
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    sig=lock()
    report={k:task(k) for k in JOBS}
    save(OUT/"gate.json",dict(lock=sig,gate=sha(Path(__file__)),checks=report,device=torch.cuda.get_device_name(0)))
    print("GATE",check())
