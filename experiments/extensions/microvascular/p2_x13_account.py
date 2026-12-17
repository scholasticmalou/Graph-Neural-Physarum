"""X13 frozen movement decomposition. No policy training, no replay state writes."""
import os
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

ROOT=Path(__file__).resolve().parent
X12=Path(os.environ["GENFP_X12"])
sys.path.insert(0,str(X12))
from p2_x12_eval import (FULL, DEST, lock, GROUPS, TAGS, get_graphs, load, read, sha, state,
                         save, write, torch, ops, Dual)
from p2_x12_model import parent, passive_mask, certified_path_inputs, logits, settle, sat, stimuli
from p2_x12_data import PH

SPEC=ROOT/"GENFP_MICRO_MOTION_2026-12-15.md"
assert sha(SPEC)=="38209ef73921d7555b4cb0ffd070eb2b008126cc901b4c4b86676b18941cf8da"
assert sha(DEST/"complete.json")=="3e20bf02e735176cd2018b3f9d681be4ceb13a6eaefc07aaf7f373cffb7f588b"
SEAL=read(DEST/"complete.json")
assert SEAL["lock"]==lock()
PANEL=("N","D","event")
CHECKS=("base","live","l_near","l_path")
BRANCH=("f_near","f_path","l_near","l_path")
BILL=ROOT/"account"
TV=ops.tv


def stamp():
    return dict(spec=sha(SPEC),source=sha(Path(__file__)),seal=sha(DEST/"complete.json"),
                parent=sha(X12/"p2_x12_model.py"),torch=str(torch.__version__))


def packet(key,tag,fields):
    filename=DEST/(key+".json")
    assert sha(filename)==SEAL["jobs"][key]
    meta=read(filename)
    src=FULL/key/(tag+".npz")
    assert sha(src)==meta["fields"][tag]["raw"]
    with np.load(src) as z:
        return {k:torch.from_numpy(z[k]) for k in fields.split()}


def compute(x,s,f,theta,plain,y):
    ds=s-x
    dv=plain-s
    A,B,M=TV(s,x),TV(s,f),TV(y,x)
    K=torch.where(ds*dv<0,torch.minimum(ds.abs(),dv.abs()),0.).sum(-1)
    payment=theta*B
    direct=M-TV(plain,x)
    diff=(A+payment-K+direct-M).abs()
    torch.testing.assert_close(TV(plain,s),payment,rtol=0,atol=3.e-12)
    torch.testing.assert_close(TV(y,s),payment,rtol=0,atol=3.e-12)
    assert diff.max()<3.e-12 and (direct.abs()<=TV(y,plain)+3.e-12).all()
    return dict(A=A,B=B,theta=theta,M=M,K=K,paid=payment,branch=direct,R=TV(y,plain),
                F=TV(f,x),closure=diff)


def model(arm,seed):
    m=Dual("base",seed).requires_grad_(False) if arm=="base" else load(arm,seed)
    assert state(m.state_dict())==read(DEST/f"{arm}{seed}.json")["state"]
    return m.eval()


def account(key):
    torch.set_num_threads(1)
    path=BILL/(key+".npz")
    if path.with_suffix(".json").exists():
        assert read(path.with_suffix(".json"))["stamp"]==stamp()
        return key,sha(path.with_suffix(".json"))
    collected={}
    highest=0.
    for tag in TAGS:
        for label in PANEL:
            block=f"{tag}_{label}"
            z=packet(key,block,"x source full theta B original dist")
            x=z["x"]
            d=compute(x[:-1],z["source"],z["full"],z["theta"],z["original"],x[1:])
            torch.testing.assert_close(d["B"],z["B"])
            torch.testing.assert_close(d["R"],z["dist"])
            d["net"]=.5*(x[1:]-x[0]).abs().sum(-1)
            d["common_net"]=.5*(z["source"]-x[0]).abs().sum(-1)
            highest=max(highest,float(d["closure"].max()))
            collected.update({block+"/"+k:v for k,v in d.items()})
    save(path.with_suffix(".json"),dict(stamp=stamp(),peak=highest,hash=write(path,collected)))
    print("budget",key,highest,flush=True)
    return key,sha(path.with_suffix(".json"))


if __name__=="__main__":
    BILL.mkdir(exist_ok=True)
    assert not (BILL/"complete.json").exists()
    with ProcessPoolExecutor(6) as pool:
        records=dict(pool.map(account,SEAL["jobs"]))
    save(BILL/"complete.json",dict(stamp=stamp(),jobs=records))
    print("ACCOUNT",sha(BILL/"complete.json"))
