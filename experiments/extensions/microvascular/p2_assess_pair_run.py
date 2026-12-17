"""Freeze X8 comparisons before opening the archived alternatives. No new physical solves."""
from pathlib import Path
from time import perf_counter
from contextlib import contextmanager
from unittest.mock import patch
import sys
import json
import os

import numpy as np
import torch

CODE=Path(__file__).resolve().parent
BASE=Path(os.environ["GENFP_X7"]).resolve()
SRC=BASE/"experiments/extensions/microvascular"
sys.path.append(str(SRC))
from p2_trace_blocks import OUT as OLD, JOBS, SPLITS, panels, read, sha, ops
from p2_trace_run import signature
from p2_assess_pair_core import (assess, intervals, compare, decisions, projects, charge,
                                  locally, margin, TOL, RESERVE, RULES)


STEM="GENFP_MICRO_ASSESS_2026-12-15"
OUT=Path(os.environ["GENFP_X8"]).resolve()
PLAN=OUT/(STEM+".md")
GUARD=OUT/"gate.json"
PHASE=OUT/"choices.json"
CHECK=OUT/"truth.json"


def save(file,element):
    with file.open("x",encoding="utf8") as out:
        json.dump(element,out,indent=1,allow_nan=False,default=lambda x:x.item())


def pack(file,**kw):
    assert not file.exists()
    arrays={k:v.detach().cpu().numpy() if torch.is_tensor(v) else v for k,v in kw.items()}
    assert all(np.isfinite(x).all() for x in arrays.values() if x.dtype.kind in ("f","c"))
    np.savez_compressed(file,**arrays)
    return sha(file)


def stamp():
    assert sha(PLAN)=="7ebfbf05167012bb3fa9c17f036da97b88c6ff08df6cd6ac6a5b812b82f3457c"
    assert sha(OLD/"done.json")=="e0dbff849942cd7937bb2d07ce27f9e812be553db845f47890395d104e252d9b"
    assert read(OLD/"done.json")["lock"]==signature()
    assert sha(OLD/"extract/verified.json")=="9417a56d516edbc22aa545296fff3c2e51281fd8d457d9947e19eef226f98aba"
    return dict(protocol=sha(PLAN),controller=sha(Path(__file__)),
                evaluator=sha(CODE/"p2_assess_pair_core.py"),source=sha(OLD/"done.json"),
                verified=sha(OLD/"extract/verified.json"),python=sys.version,torch=str(torch.__version__),
                numpy=np.__version__)


@contextmanager
def no_solve():
    def forbidden(*args,**kwargs):
        raise AssertionError("X8 is an archive-only comparison")
    with patch.object(torch.linalg,"solve",forbidden),patch.object(np.linalg,"solve",forbidden),\
         patch.object(ops.physics,"solve_microvascular_flow",forbidden):
        yield


def source(name,part,pol):
    jsonfile=OLD/"extract"/(name+".json")
    assert sha(jsonfile)==read(OLD/"extract/verified.json")["entries"][name]
    slot=read(jsonfile)["pack"]["details"][part]["receipt"]
    path=OLD/name/(part+"_"+pol+".npz")
    assert sha(path)==slot["files"][path.name]
    return path,slot


def snapshot(name,part,pol,g):
    raw,_=source(name,part,pol)
    with np.load(raw) as data:
        # Current successful state following a first recovery, before any later loss.
        # This mask only uses service at t and earlier, never the state at t+1.
        ok=data["ok"][:,:-1]
        active=ok&~np.maximum.accumulate((~ok)&np.maximum.accumulate(ok,1),1)
        ids,t=np.nonzero(active)
        keys=["source","full","qs","qf","P","Q","G","x","p_value"]
        if name.startswith("sq"):
            keys.append("credit")
        public={k:torch.from_numpy(data[k][ids,t]) for k in keys}
    graph=g.slice(torch.from_numpy(ids))
    assert not any(k in public for k in ("ok","loss","mask","occ","index","t"))
    return graph,public,ids,t


def slice_state(state,index):
    return {k:v[index] for k,v in state.items()}


def small_checks(dev):
    # Independent D benchmark: parallel direct edge, two series edges, one padded slot.
    x=torch.tensor([[1.,2.,3.,0.]],dtype=torch.double,device=dev)
    d=torch.tensor([[2./3.,1./3.,1.,0.]],dtype=torch.double,device=dev)
    q=x*d
    G=torch.tensor([[[3.,1.,4.,0.],[.25,2.,2.,0.]]],dtype=x.dtype,device=dev)
    cap=torch.tensor([[True,True,True,False]],device=dev)
    f=torch.tensor([[.4,.4,1.,0.]],dtype=x.dtype,device=dev)
    exact=(G[:,:,0]*G[:,:,1])/(G[:,:,0]+G[:,:,1])
    flow=torch.stack((exact,exact,G[:,:,2],G[:,:,3]),2)
    r=intervals(G,d[:,None],q[:,None],cap[:,None],f[:,None])
    assert (abs(flow-r["center"])<=r["radius"]+1.e-12).all()
    # Negating the storage orientation does not change the interval verdict.
    flip=intervals(G,-d[:,None],-q[:,None],cap[:,None],f[:,None])
    for k in ("good","bad","status","order"):
        assert torch.equal(r[k],flip[k])
    same=intervals(x[:,None].expand(-1,2,-1),d[:,None],q[:,None],cap[:,None],f[:,None])
    assert not same["order"].any() and (same["status"]==1).all()
    assert same["radius"].max()<1.e-12
    narrow=torch.tensor([[[1.,2.,3.,0.],[.10,.20,.30,0.]]],device=dev,dtype=x.dtype)
    certain=intervals(narrow,d[:,None],q[:,None],cap[:,None],f[:,None])
    assert certain["status"].tolist()==[[1,-1]] and certain["order"].item()==-1
    assert not compare(x[:,None].expand(-1,2,-1)).any()
    # A nominally cheaper alternative is not sufficient to override service.
    ok=margin(q,cap,f)
    cand=torch.stack((q*.1,q),1)
    m=margin(cand,cap[:,None],f[:,None])
    out=decisions(ok,cap,{name:m for name in ("Direct","Chord","Pair")},x[:,:2])
    assert out["use_Pair"].all() and out["use_Floor"].all()
    assert not out["use_State"].any() and not out["use_Power"].any()
    assert (margin(-q,cap,f)==ok).all()


def fidelity(groups):
    locked=stamp()
    summary={}
    for dev in ("cpu","cuda"):
        small_checks(dev)
        for name in ("h0","sq1"):
            part=SPLITS[0]
            g,x,ids,t=snapshot(name,part,"p",groups[part][0]["D"])
            pick=torch.tensor([0,1,3,8,21,43,60,90])
            g=g.slice(pick).to(dev)
            x={k:w.to(dev) for k,w in slice_state(x,pick).items()}
            arm=name[:-1]
            ref=assess(arm,g,x)
            sel=torch.tensor([3,6,1,0,2,7,4,5],device=dev)
            seq=assess(arm,g.slice(sel),slice_state(x,sel))
            bad=dict(x)
            bad["x"]=x["x"]*1.25
            try:
                assess(arm,g,bad)
            except (AssertionError,ValueError,RuntimeError):
                pass
            else:
                raise AssertionError("invalid budget passed")
            order=torch.arange(g.edge_mask.shape[1]-1,-1,-1,device=dev)
            shuffled={k:(v if k in ("P","p_value") else v[:,order]) for k,v in x.items()}
            perm=assess(arm,ops.reorder(g,order),shuffled)
            rev=ops.reorder(g,torch.arange(len(order),device=dev))
            rev.edge_index.copy_(g.edge_index.flip(1))
            inv=assess(arm,rev,{k:(-v if k in ("Q","qs","qf") else v) for k,v in x.items()})
            ctrl=assess(arm,g.slice(sel[:1]),slice_state(x,sel[:1]))
            peaks=[]
            for field in ("alpha","use_Direct","use_State","use_Floor","use_Pair","use_Chord",
                          "cost","key_Direct","key_Chord","key_Pair","cert_order","cert_status"):
                a=ref[field]
                for left,right in ((a[sel],seq[field]),(a,perm[field]),(a,inv[field]),
                                   (a[sel[:1]],ctrl[field])):
                    torch.testing.assert_close(left,right,atol=1.e-9,rtol=1.e-9)
                    peaks.append(float(abs(left.double()-right.double()).max()))
            # Reproduce s/f endpoint previews from the existing local operator.
            flow=ops.Flow(g)
            gs=charge(flow,g.coordinates(),g,x,torch.stack((x["source"],x["full"]),1))
            test=locally(flow,x["G"],ref["drop"],x["Q"],gs)
            torch.testing.assert_close(test,torch.stack((x["qs"],x["qf"]),1),atol=1.e-9,rtol=1.e-9)
            if dev=="cpu":
                summary[name]=dict(cpu=float(max(peaks)),b=[ref["use_"+i].tolist() for i in RULES])
            else:
                summary[name]["cuda"]=float(max(peaks))
                assert [ref["use_"+i].tolist() for i in RULES]==summary[name]["b"]
    save(GUARD,dict(stamp=locked,rules=RULES,checks=summary,cuda=torch.cuda.get_device_name(0)))
    print("GATE",sha(GUARD),flush=True)


def bench(g,x,arm):
    from statistics import median
    flow=ops.Flow(g)
    chart=g.coordinates()
    y,_=projects(arm,x)
    gz=charge(flow,chart,g,x,y)
    dp=flow.drop(x["P"])
    def evaluate(fn):
        for _ in range(2):
            fn()
        samples=[]
        for _ in range(15):
            start=perf_counter()
            fn()
            samples.append(perf_counter()-start)
        return median(samples)
    return dict(n=g.batch_size,constitutive=evaluate(lambda:charge(flow,chart,g,x,y)),
                response=evaluate(lambda:locally(flow,x["G"],dp,x["Q"],gz)),
                interval=evaluate(lambda:intervals(gz,dp[:,None],x["Q"][:,None],
                                                     flow.cap[:,None],flow.min[:,None])))


def compare_all(groups):
    locked=stamp()
    assert read(GUARD)["stamp"]==locked and not PHASE.exists()
    markers={}
    for name in JOBS:
        for part in SPLITS:
            for pol in ("z","p"):
                g,x,ids,t=snapshot(name,part,pol,groups[part][0]["D"])
                timer=perf_counter()
                result=assess(name[:-1],g,x)
                elapsed=perf_counter()-timer
                blob=f"{name}_{part}_{pol}"
                file=OUT/(blob+"_choice.npz")
                diag=bench(g,x,name[:-1])
                digest=pack(file,**result,index=ids,t=t)
                markers[blob]=dict(choice=digest,label=name,split=part,policy=pol,wall=elapsed,
                                   bench=diag,n=len(ids))
        print("SCORED",name,flush=True)
    assert sum(r["n"] for r in markers.values())==4072
    save(PHASE,dict(stamp=locked,guard=sha(GUARD),runs=markers))
    print("SEALED",sha(PHASE),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    stages={"gate":fidelity,"choose":compare_all}
    with torch.no_grad(),no_solve():
        stages[sys.argv[1]](panels())
