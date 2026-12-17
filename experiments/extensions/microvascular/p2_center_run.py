"""Sealed synthetic X6: the 17 rows are policy interventions, not optimizer trials."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import sys
import time

import numpy as np
import torch

from p2_center_replay import (JOBS,OUT,TAGS,read,save,sha,panels,models,simulate,
                              hashes,check_sources)


def signature():
    assert read(OUT/"gate.json")["lock"]==check_sources()
    return dict(gate=sha(OUT/"gate.json"),runner=sha(Path(__file__)))


def one(job):
    key,slot=job
    torch.set_num_threads(1)
    torch.cuda.set_device(slot)
    seal=signature()
    folder=OUT/key
    folder.mkdir(exist_ok=True)
    pair=models(key,"cuda")
    batches=panels()
    clock=time.time()
    packets={}
    for part,(graphs,mask,keys) in batches.items():
        for side,g in graphs.items():
            for condition in (("full","landmark") if mask is not None else ("full",)):
                tag="_".join((part,side,condition))
                meta=folder/(tag+".json")
                dst=folder/(tag+".npz")
                if meta.exists():
                    prior=read(meta)
                    assert prior["seal"]==seal and prior["data"]==sha(dst)
                else:
                    data,receipt=simulate(key,pair,g,mask,landmark=condition=="landmark")
                    assert len(keys)==g.batch_size
                    assert data["x"].shape[:3]==(len(TAGS),16,len(keys))
                    path=folder/(tag+".temp.npz")
                    np.savez(path,**data)
                    path.replace(dst)
                    save(meta,dict(seal=seal,label=key,split=part,side=side,kind=condition,
                                   keys=keys,data=sha(dst),receipt=receipt))
                    print(key,tag,receipt["systems"]["all_systems"],round(receipt["wall"],2),flush=True)
                packets[tag]=sha(meta)
    assert len(packets)==13
    return key,dict(weights=hashes(pair),files=packets,wall=time.time()-clock,slot=slot)


if __name__=="__main__":
    seal=signature()
    n=int(sys.argv[1])
    assert 1<=n<=torch.cuda.device_count()
    # Static lanes keep overlapping jobs from being sent to the same busy device.
    with ProcessPoolExecutor(max_workers=n,mp_context=get_context("spawn")) as pool:
        jobs={}
        for j in range(0,len(JOBS),n):
            tasks=[(v,i) for i,v in enumerate(JOBS[j:j+n])]
            for key,row in pool.map(one,tasks):
                jobs[key]=row
    save(OUT/"done.json",dict(seal=seal,jobs=jobs))
    print("DONE",sha(OUT/"done.json"),flush=True)
