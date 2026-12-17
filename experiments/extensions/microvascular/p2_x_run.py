"""P2-X paired replay and frozen rollouts; no fitting and no real-data entrypoint."""
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path
import json
import sys
from time import perf_counter
import numpy as np
import torch

from p2_x_core import (base,old,ROOT,GATE,sha,state,read,save,SEEDS,MATCH,METHODS,
     SPLITS,load,ready,solve,Flow,propose,preview,validate,count,POWER,frozen,tv,equal_move)

DEST=ROOT/"runs"


def compress(items):
    return {k:torch.stack([r[k] for r in items]) for k in items[0]}


def solved(g,co,occ,y):
    co.require_feasible(y)
    return solve(g,co,y,occ)


def record(row,name,y,sol):
    row[name+"_x"]=y
    row[name+"_q"]=sol["Q"]
    row[name+"_p"]=sol["dissipation"]*POWER


def exact_state(d,t,flow):
    z={k:d[k][t] for k in ("P","Q","G")}
    z["dP"]=flow.drop(z["P"])
    z["dissipation"]=(z["Q"]*z["dP"]).sum(1)
    torch.testing.assert_close(z["dissipation"]*POWER,d["power"][t],atol=1.e-10,rtol=1.e-10)
    return z


def alternatives(g,occ,m,d,flow):
    co=g.coordinates()
    top=base.topology(g)
    h=None
    items=[]
    tic=perf_counter()
    with count() as n:
        for t in range(15):
            x=d["x"][t]
            sol=exact_state(d,t,flow)
            s,f,h=propose(m,g,top,co,x,sol,h)
            torch.testing.assert_close(f,d["x"][t+1],atol=1.e-12,rtol=0)
            sf=exact_state(d,t+1,flow)
            ss=solved(g,co,occ,s)
            torch.testing.assert_close(ss["dissipation"]*POWER,d["off_power"][t],atol=1.e-9,rtol=1.e-10)
            torch.testing.assert_close(ss["max_cap_deficit"],d["off_gap"][t],atol=1.e-9,rtol=1.e-10)
            torch.testing.assert_close(tv(x,s),d["off_move"][t],atol=1.e-12,rtol=0)
            r,rinfo=preview(flow,g,co,x,sol,s,f)
            a,ainfo=flow.full(s,f,ss,sf)
            opposite=torch.maximum(torch.minimum(f+s-a,torch.maximum(f,s)),torch.minimum(f,s))
            half=(f+s)*.5
            row={}
            record(row,"s",s,ss)
            record(row,"f",f,sf)
            for label,y in (("h",half),("r",r),("a",a),("b",opposite)):
                for anchor in (s,f):
                    torch.testing.assert_close(tv(y,anchor),.5*tv(s,f),atol=2.e-12,rtol=1.e-10)
                record(row,label,y,solved(g,co,occ,y))
            for tag,u,v in (("fs",f,s),("rh",r,half),("ah",a,half)):
                fixed,mask=equal_move(x,u,v)
                record(row,tag,fixed,solved(g,co,occ,fixed))
                row[tag+"_first_larger"]=mask
            row.update({"r_"+k:v for k,v in rinfo.items()})
            row.update({"a_"+k:v for k,v in ainfo.items()})
            items.append(row)
    assert n["equilibria"]==120*g.batch_size and n["adjoints"]==15*g.batch_size
    return compress(items),dict(systems=n,seconds=perf_counter()-tic)


def closed(g,occ,m,method,flow,d):
    assert method in METHODS
    co=g.coordinates()
    top=base.topology(g)
    tic=perf_counter()
    diag=[]
    h=None
    x=old.start(g)
    native=[]
    with count() as n:
        for t in range(16):
            sol=solved(g,co,occ,x)
            p,obj=base.metric(sol,g)
            native.append(dict(x=x,power=p,obj=obj,beta=base.boundary(g,sol),
                               **{k:sol[k] for k in ("P","Q","G","cap_deficit")}))
            if t==15:
                break
            s,f,h=propose(m,g,top,co,x,sol,h)
            if t==0:
                torch.testing.assert_close(f,d["x"][1],atol=1.e-12,rtol=0)
            if method=="shared":
                y=s
            elif method=="half":
                y=.5*(s+f)
            elif method=="sparse":
                y,receipt=preview(flow,g,co,x,sol,s,f)
            else:
                ss=solved(g,co,occ,s)
                sf=solved(g,co,occ,f)
                y,receipt=flow.full(s,f,ss,sf)
            diag.append(dict(total=tv(s,f),retained=tv(s,y),missed=tv(f,y),source=s,full=f,
                             **({k:receipt[k] for k in ("target","residual","gain","credit")}
                                if method in ("sparse","exact") else {})))
            x=y
    elapsed=perf_counter()-tic
    factor=1 if method=="exact" else 0
    assert n["equilibria"]==(16+30*factor)*g.batch_size
    assert n["adjoints"]==15*g.batch_size*factor
    out=compress(native)
    for k in ("Q","P","G","power","cap_deficit","x"):
        torch.testing.assert_close(out[k][0],d[k][0],atol=1.e-10,rtol=1.e-10)
    out.update(compress(diag),tgt=g.capillary_mask&g.edge_mask)
    return out,dict(systems=n,seconds=elapsed)


def check(file,graphs,occ,meta):
    mass=0.
    with np.load(file) as data:
        info=json.loads(str(data["meta"]))
        for k in ("stamp","input","split","arm","seed","state","keys"):
            assert info[k]==meta[k]
        for side,g in graphs.items():
            for method in METHODS:
                prefix=side+"_"+method+"_"
                packet={side+"_"+k[len(prefix):]:data[k] for k in data.files if k.startswith(prefix)}
                rec=info[side][method]
                n=rec["systems"]["equilibria"]-(30*g.batch_size if method=="exact" else 0)
                mass=max(mass,validate(packet,graphs["D"],occ,side,dict(calls={"systems":n})))
                if method!="shared":
                    np.testing.assert_allclose(packet[side+"_total"]*.5,packet[side+"_retained"],atol=2.e-12,rtol=0)
                    np.testing.assert_allclose(packet[side+"_retained"],packet[side+"_missed"],atol=2.e-12,rtol=0)
                if info["split"]!="equal_pressure_24":
                    tag=dict(shared="s",half="h",sparse="r",exact="a")[method]
                    for field,col in (("x","x"),("Q","q"),("power","p")):
                        np.testing.assert_allclose(packet[side+"_"+field][1],data[f"{side}_same_{tag}_{col}"][0],
                                                   rtol=1.e-9,atol=1.e-9)
    return mass

@torch.no_grad()
def job(spec):
    split,a,s=spec
    name=f"{split}_{a}{s}.npz"
    graphs,occ,keys=inputs[split]
    src=GATE/"scores"/name
    assert sha(src)==old_manifest["files"][name]
    m=models[a,s]
    info=dict(input=sha(src),stamp=stamp,split=split,arm=a,seed=s,keys=keys,state=state(m.state_dict()))
    path=DEST/name
    if not path.exists():
        data={}
        with np.load(src) as pack:
            rec=json.loads(str(pack["meta"]))
            assert rec["keys"]==keys and rec["state"]==info["state"]
            assert rec["signature"]==old_manifest["signature"]
            for side,g in graphs.items():
                d={k:torch.from_numpy(pack[side+"_"+k]) for k in
                       ("x","P","Q","G","power","cap_deficit","off_power","off_gap","off_move")}
                flow=Flow(g)
                info[side]={}
                data.update({side+"_qmin":g.q_min_capillary,side+"_tgt":flow.cap,side+"_valid":flow.edge})
                if split!="equal_pressure_24":
                    r,info[side]["same"]=alternatives(g,occ,m,d,flow)
                    data.update({side+"_same_"+k:v for k,v in r.items()})
                for method in METHODS:
                    r,info[side][method]=closed(g,occ,m,method,flow,d)
                    data.update({side+"_"+method+"_"+k:v for k,v in r.items()})
        assert all(torch.isfinite(v).all() for v in data.values())
        assert state(m.state_dict())==info["state"]
        frozen.write_packet(path,data,info)
    err=check(path,graphs,occ,info)
    print("CHECKED",name,err,flush=True)
    return name,sha(path),err


if __name__=="__main__":
    torch.set_num_threads(1)
    stamp=dict(tests=ready(),run=sha(Path(__file__)))
    old_manifest=read(GATE/"synthetic.json")
    models={(a,s):load(a,s) for a in MATCH for s in SEEDS}
    frozen.pack=old.archive()
    inputs,setup=frozen.inputs()
    for k,v in setup.items():
        assert v["keys"]==old_manifest["setup"][k]["keys"]
        if k in frozen.EVENTS:
            assert v["events"]==old_manifest["setup"][k]["events"]
    DEST.mkdir(exist_ok=True)
    tic=perf_counter()
    jobs=[(k,a,s) for k in SPLITS for a,s in models]
    with get_context("fork").Pool(8) as pool:
        results=list(pool.imap_unordered(job,jobs))
    assert len(set(k for k,h,e in results))==len(jobs)==20
    assert stamp==dict(tests=ready(),run=sha(Path(__file__)))
    receipt=dict(stamp=stamp,setup=setup,files={k:h for k,h,e in sorted(results)},
                 error=max(e for k,h,e in results),seconds=perf_counter()-tic)
    save(ROOT/"finished.json",receipt)
    print("COMPLETE",sha(ROOT/"finished.json"),receipt["seconds"],receipt["error"])
