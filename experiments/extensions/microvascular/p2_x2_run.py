"""Execute the five locked synthetic P2-X2 probes and a separate X-Q offline receipt."""
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
import json
import numpy as np
import torch

from p2_x2 import (ROOT,PREV,GATE,ARMS,MATCH,SEEDS,base,old,load,state,sha,read,save,
                   count,solve,Flow,frozen,SPLITS,validate,propose,solved,compress,
                   tv,local,signals,allocate,check_mass,equal_move,POWER)
from p2_x2_gate import confirm
from p2_x_run import exact_state,record
from p2_x_core import preview

DEST=ROOT/"runs"
PAIRS=(("r","rq"),("ha","ra"),("ra","aq"),("ha","aq"),("aq","soft"))


def trajectory(g,mask,m,flow,d,arm):
    co=g.coordinates()
    top=base.topology(g)
    x,h=old.start(g),None
    frames,items=[],[]
    calls=[]
    hook=m.core.memory.register_forward_hook(lambda *args:calls.append(1))
    tic=perf_counter()
    try:
        with count() as cost:
            for t in range(16):
                now=solved(g,co,mask,x)
                power,obj=base.metric(now,g)
                frames.append(dict(x=x,power=power,obj=obj,beta=base.boundary(g,now),
                                   **{k:now[k] for k in ("Q","P","G","cap_deficit")}))
                if t==15:
                    break
                s,f,h=propose(m,g,top,co,x,now,h)
                if t==0:
                    torch.testing.assert_close(f,d["x"][1],atol=1.e-12,rtol=0)
                y,r=local(flow,g,co,x,now,s,f,arm)
                items.append(dict(source=s,full=f,**r))
                x=y
    finally:
        hook.remove()
    elapsed=perf_counter()-tic
    assert len(calls)==15 and cost["all_systems"]==cost["equilibria"]==16*g.batch_size
    data=compress(frames)
    for key in ("Q","P","G","x","power","cap_deficit"):
        torch.testing.assert_close(data[key][0],d[key][0],rtol=1.e-10,atol=1.e-10)
    data.update(compress(items),tgt=flow.cap)
    return data,dict(seconds=elapsed,systems=cost,memory=len(calls))


def single(g,mask,m,flow,d,old_steps):
    co,top=g.coordinates(),base.topology(g)
    rows=[]
    h=None
    tic=perf_counter()
    with count() as counts:
        for t in range(15):
            x=d["x"][t]
            now=exact_state(d,t,flow)
            s,f,h=propose(m,g,top,co,x,now,h)
            r,ref=preview(flow,g,co,x,now,s,f)
            for tag,z in (("s",s),("f",f),("r",r)):
                torch.testing.assert_close(z,old_steps[tag+"_x"][t],atol=1.e-12,rtol=0)
            record_step={}
            proposals={"r":r}
            for arm in ARMS:
                y,signals0=local(flow,g,co,x,now,s,f,arm)
                if arm=="rq":
                    assert (signals0["theta"]==.5).all()
                elif arm=="ha":
                    theta=signals0["theta"]
                else:
                    torch.testing.assert_close(theta,signals0["theta"],atol=0.,rtol=0.)
                if arm=="ra":
                    torch.testing.assert_close(signals0["credit"],ref["credit"],atol=1.e-10,rtol=1.e-9)
                if arm=="aq":
                    info=signals0
                    record_step.update(info)
                if arm=="soft":
                    torch.testing.assert_close(signals0["credit"],info["credit"],atol=0.,rtol=0.)
                    record_step.update(soft_offset=tv(y,proposals["aq"]),soft_dist=signals0["dist"])
                record(record_step,arm,y,solved(g,co,mask,y))
                proposals[arm]=y
            for left,right in PAIRS:
                u,v=proposals[left],proposals[right]
                fixed,first_larger=equal_move(x,u,v)
                name=left+"_"+right
                record(record_step,name,fixed,solved(g,co,mask,fixed))
                record_step[name+"_first"]=first_larger
            rows.append(record_step)
    assert counts["all_systems"]==counts["equilibria"]==150*g.batch_size
    return compress(rows),dict(seconds=perf_counter()-tic,systems=counts)


def offline(g,mask,flow,d,prev):
    assert mask is not None
    co=g.coordinates()
    tic=perf_counter()
    records=[]
    with count() as n:
        for t in range(15):
            # Old X stored the complete endpoint flows, direct pulse and new conductances.
            s,f=[prev[k+"_x"][t] for k in ("s","f")]
            qs,qf=[prev[k+"_q"][t] for k in ("s","f")]
            torch.testing.assert_close(qf,d["Q"][t+1],rtol=1.e-10,atol=1.e-10)
            _,credit,r=signals(flow,d["Q"][t],qs,qf,prev["a_direct"][t],d["G"][t+1],True,True)
            half=torch.full_like(tv(s,f),.5)
            y=allocate(s,f,credit,half)
            r.update(check_mass(y,s,f,half))
            record(r,"xq",y,solved(g,co,mask,y))
            records.append(r)
    assert n["equilibria"]==n["adjoints"]==15*g.batch_size
    return compress(records),dict(seconds=perf_counter()-tic,systems=n)

def confirm_file(path,graphs,occ,info):
    error=0.
    with np.load(path) as f:
        meta=json.loads(str(f["meta"]))
        assert all(info[k]==meta[k] for k in ("lock","policy","seed","split","state","keys","gate","x1"))
        for side,g in graphs.items():
            for action in ARMS:
                prefix=side+"_"+action+"_"
                packet={side+"_"+k[len(prefix):]:f[k] for k in f.files if k.startswith(prefix)}
                report=meta[side][action]
                assert report["memory"]==15 and report["systems"]["adjoints"]==0
                error=max(error,validate(packet,graphs["D"],occ,side,dict(calls={"systems":report["systems"]["all_systems"]})))
                take=lambda k:packet[side+"_"+k]
                y=take("x")[1:]
                total=take("B")
                theta=take("theta")
                for anchor,dose in (("source",theta),("full",1.-theta)):
                    np.testing.assert_allclose(.5*abs(y-take(anchor)).sum(-1),dose*total,atol=3.e-12,rtol=0)
                if action=="rq":
                    assert (theta==.5).all()
                if info["split"]!="equal_pressure_24":
                    for field,k in (("Q","q"),("x","x"),("power","p")):
                        np.testing.assert_allclose(take(field)[1],f[side+"_same_"+action+"_"+k][0],
                                                   atol=1.e-8,rtol=1.e-10)
            if occ is not None:
                assert meta[side]["xq"]["systems"]["adjoints"]==15*g.batch_size
    return error


@torch.no_grad()
def execute(job):
    split,arm,s=job
    name=f"{split}_{arm}{s}.npz"
    graphs,occ,keys=panels[split]
    root=DEST/name
    m=models[arm,s]
    stage0,stage1=GATE/"scores"/name,PREV/"runs"/name
    info=dict(lock=lock,split=split,policy=arm,seed=s,state=state(m.state_dict()),keys=keys,
              gate=sha(stage0),x1=sha(stage1))
    assert info["gate"]==gate_manifest["files"][name] and info["x1"]==parent["files"][name]
    if not root.exists():
        data={}
        with np.load(stage0) as archive,np.load(stage1) as hist:
            for f in (archive,hist):
                rec=json.loads(str(f["meta"]))
                assert rec["keys"]==keys and rec["state"]==info["state"]
            for side,g in graphs.items():
                info[side]={}
                flow=Flow(g)
                d={k:torch.from_numpy(archive[side+"_"+k]) for k in
                         ("x","Q","P","G","power","cap_deficit")}
                data.update({side+"_qmin":flow.min,side+"_valid":flow.edge})
                for action in ARMS:
                    packet,info[side][action]=trajectory(g,occ,m,flow,d,action)
                    data.update({side+"_"+action+"_"+k:v for k,v in packet.items()})
                if split!="equal_pressure_24":
                    prev={k:torch.from_numpy(hist[side+"_same_"+k]) for k in
                                ("s_x","f_x","r_x","s_q","f_q","a_direct")}
                    result,info[side]["same"]=single(g,occ,m,flow,d,prev)
                    data.update({side+"_same_"+k:v for k,v in result.items()})
                    if occ is not None:
                        result,info[side]["xq"]=offline(g,occ,flow,d,prev)
                        data.update({side+"_offline_"+k:v for k,v in result.items()})
        assert state(m.state_dict())==info["state"] and all(torch.isfinite(v).all() for v in data.values())
        frozen.write_packet(root,data,info)
    error=confirm_file(root,graphs,occ,info)
    print("PASS",name,error,flush=True)
    return name,sha(root),error


if __name__=="__main__":
    torch.set_num_threads(1)
    lock=dict(signature=confirm(),runner=sha(Path(__file__)))
    parent=read(PREV/"finished.json")
    gate_manifest=read(GATE/"synthetic.json")
    models={(a,s):load(a,s) for a in MATCH for s in SEEDS}
    frozen.pack=old.archive()
    panels,setup=frozen.inputs()
    for k,v in setup.items():
        assert v["keys"]==parent["setup"][k]["keys"]
        if k in frozen.EVENTS:
            assert v["events"]==parent["setup"][k]["events"]
    DEST.mkdir(exist_ok=True)
    jobs=[(split,a,s) for split in SPLITS for a,s in models]
    tic=perf_counter()
    with get_context("fork").Pool(8) as pool:
        res=list(pool.imap_unordered(execute,jobs))
    assert len(set(name for name,_,_ in res))==len(jobs)==20
    assert lock==dict(signature=confirm(),runner=sha(Path(__file__)))
    receipt=dict(lock=lock,setup=setup,files={f:h for f,h,_ in sorted(res)},
                 peak_mass=max(e for _,_,e in res),seconds=perf_counter()-tic)
    save(ROOT/"finished.json",receipt)
    print("COMPLETE",sha(ROOT/"finished.json"),receipt["seconds"],receipt["peak_mass"],flush=True)
