"""Receipt-compatible continuation for X5b. Apply the X4 FP64 guard to failed frames."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout, redirect_stderr
import json
import multiprocessing
from pathlib import Path
import sys
from time import time
from unittest.mock import patch

import torch

from p2_factors_refine import refine, BOUND
from p2_passive_probe import FrozenProbe, OUT, ops, sha, read, save, passed


class StrictProbe(FrozenProbe):
    def __init__(self,arm,seed):
        super().__init__(arm,seed,"cuda")
        # Receipts are JSON: compare both digests as a list, not tuple vs list.
        self.info["state"]=list(self.digests)
        self.folder.mkdir(exist_ok=True)
        self.group = None

    def partition(self,group,start,size,compute):
        self.group=(group,start)
        return super().partition(group,start,size,compute)

    def simulate(self,ids,change=None,vector=None):
        raw=ops.physics.solve_microvascular_flow
        steps=[]
        corrections=[]
        def guarded(d,g,**kw):
            t=len(steps)
            steps.append(t)
            orig=raw(d,g,**kw)
            bad=orig["mass_residual"]>=BOUND
            if not bad.any():
                return orig
            print("RESIDUAL",self.name,self.group,t,orig["mass_residual"][bad].tolist(),flush=True)
            fixed,sweeps=refine(orig,g,d,kw.get("occluded_edge_mask"))
            for j in bad.nonzero().flatten().tolist():
                corrections.append(dict(t=t,index=j,key=self.key[ids[j]].tolist(),sweeps=sweeps,
                    before=float(orig["mass_residual"][j]),after=float(fixed["mass_residual"][j]),
                    flow=float(abs(fixed["Q"][j]-orig["Q"][j]).max()),
                    power=float(fixed["dissipation"][j]/orig["dissipation"][j]-1)))
            return fixed

        with patch.object(ops.physics,"solve_microvascular_flow",guarded):
            summary,fields,receipt=super().simulate(ids,change,vector)
        assert len(steps)==16
        receipt.update(precision=sha(Path(__file__)),corrections=corrections)
        return summary,fields,receipt


def one(key):
    assert key in ("h0","h1","sq0","sq1")
    start=time()
    with (OUT/f"continue_{key}.log").open("a") as f,redirect_stdout(f),redirect_stderr(f):
        task=StrictProbe(key[:-1],int(key[-1]))
        sig=read(OUT/"b_gate.json")
        assert sig["code"]==task.info["engine"] and sig["source"]==task.info["source"]
        results={}
        for section in ("one","head"):
            complete=task.folder/(section+".json")
            if not complete.is_file():
                task.collect(section)
            receipt=read(complete)
            assert receipt["lock"]==task.info and receipt["data"]==sha(complete.with_suffix(".npz"))
            results[section]=sha(complete)
        task.check()
    return key,dict(files=results,seconds=time()-start)


if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs={}
        for k,meta in pool.map(one,("h0","sq0","h1","sq1")):
            print(k,meta,flush=True)
            jobs[k]=meta
    save(OUT/"b_done.json",dict(code=sha(Path(__file__)),refine=sha(Path(__file__).with_name(
        "p2_factors_refine.py")),gate=sha(OUT/"b_gate.json"),jobs=jobs,source=passed()))
