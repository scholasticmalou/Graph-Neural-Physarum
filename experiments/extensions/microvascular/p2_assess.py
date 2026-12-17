"""Evaluation-only after all arms are sealed. The anatomical holdout requires a synthetic receipt."""
from dataclasses import fields
from multiprocessing import get_context
from pathlib import Path
import hashlib
import json
import sys
from time import perf_counter

import numpy as np
import torch

from p2_fit import sealed
from p2_policy import (ROOT, BASE, PRE, old, SEAL, ARMS, SEEDS, COND, Policy,
    model, topology, project, metric, solve, control, boundary, physics,
    flow_boundary, meter, sha, state, read, save, TOL)
import evaluate_micro_o as original

SPLITS=("id_24","ood_42","equal_pressure_24")
EVENTS=("event_id_24","event_ood_42")
REAL=("absolute","joint","contrast","damage","damage_cond")
TAGS=("legacy","O",*ARMS)
DIR=ROOT/"scores"


def signature():
    assert sha(BASE/"evaluate_micro_o.py")=="c4f56f8e5b304e972c5b9a51ba13b86440d7a8df1991ec874066770150e84438"
    for stage in "ABC":
        sealed(stage)
    files=[ROOT/f"seal_{k}.json" for k in "ABC"]+[Path(__file__),BASE/"evaluate_micro_o.py"]
    return {v.name:sha(v) for v in files}


def load(label,s):
    arm=label.removesuffix("_off")
    if arm in ("legacy","O"):
        m=model(s,24 if arm=="legacy" else "sealed")
    else:
        m=Policy(arm,s)
        folder=ROOT/(arm+str(s))
        info=read(folder/"done.json")
        assert sha(folder/"e24.pt")==info["weights"]
        m.load_state_dict(torch.load(folder/"e24.pt",weights_only=True))
        assert state(m.state_dict())==info["state"]
        m.silent=arm!=label
    return m.eval().requires_grad_(False)


def sample_keys(g):
    keys=[]
    for i in range(g.batch_size):
        h=hashlib.sha256()
        nodes=g.node_mask[i]
        edges=g.edge_mask[i]
        for t in (g.coords[i,nodes],g.edge_index[i,:,edges],g.lengths[i,edges]):
            h.update(t.contiguous().numpy().tobytes())
        keys.append(h.hexdigest())
    return keys


@torch.no_grad()
def inputs():
    groups={}
    setup={}
    hashes=set()
    for split in ("train_64","val_20",*SPLITS):
        g=old.data(pack,split)
        keys=sample_keys(g)
        assert not hashes.intersection(keys) and len(set(keys))==len(keys)
        hashes.update(keys)
        if split=="train_64":
            setup[split]=dict(keys=keys)
            continue
        x=old.start(g)
        co=g.coordinates()
        with meter() as counts:
            init=solve(g,co,x)
            assert init["cap_feasible"].all()
            n=flow_boundary(g,init)
            partial=control(g,init,(0,3))
            for other in (n,partial):
                real=solve(other,co,x)
                for k in ("P","Q","dissipation"):
                    torch.testing.assert_close(real[k],init[k],rtol=1e-10,atol=1e-9)
        setup[split]=dict(keys=keys,solves=counts)
        groups[split]=(dict(D=g,N=n,M=partial),None,keys)
        if "event_"+split in EVENTS:
            events=pack["thrombosis_events"][split]
            damaged,occ=original.damaged(g,events)
            assert len(events)==(47 if split=="id_24" else 32)
            mapping=[keys[v["graph_idx"]] for v in events]
            groups["event_"+split]=({"D":damaged},occ,mapping)
            setup["event_"+split]=dict(keys=mapping,events=events)
    return groups,setup


@torch.no_grad()
def evaluate(m,g,occ,tag):
    tic=perf_counter()
    with meter() as costs:
        hist=list(old.rollout(m,g,occ))
    elapsed=perf_counter()-tic
    assert len(hist)==costs["calls"]==16
    co=g.coordinates()
    for row in hist:
        co.require_feasible(row.x)
    packet={k:torch.stack([v.sol[k] for v in hist]) for k in ("P","Q","G","cap_deficit")}
    packet.update({k:torch.stack([getattr(v,k) for v in hist]) for k in ("x","power","obj")})
    packet["beta"]=torch.stack([boundary(g,v.sol) for v in hist])
    packet["tgt"]=g.capillary_mask & g.edge_mask
    if tag=="N":
        assert (packet["beta"]==-1).all()
        # Matched initial field. These three extra readouts never advance a state.
        anchors=[hist[1].x]
        for a in (1,2,3):
            alt=old.replace(g,fixed_mask=torch.zeros_like(g.fixed_mask))
            alt.fixed_mask[:,a]=True
            assert (boundary(alt,hist[0].sol)==-1).all()
            action,_=m.decide(alt,topology(alt),co,hist[0].x,hist[0].sol,None)
            anchors.append(project(hist[0].x,action,co))
        arr=torch.stack(anchors)
        packet["anchor_tv"]=.5*(arr[:,None]-arr[None]).abs().sum(-1).amax((0,1))
    if tag=="D" and occ is None:
        assert (packet["beta"]-1).abs().max()<1.e-9
    assert all(torch.isfinite(v).all() for v in packet.values())
    return packet,dict(calls=costs,seconds=elapsed)


def verify_history(packet,archive):
    for k,label in (("power","power_t"),("obj","obj_t")):
        expected=torch.tensor([z[label] for z in archive],dtype=torch.double).T
        torch.testing.assert_close(packet[k],expected,rtol=1e-8,atol=1e-7)


def write_packet(path,data,info):
    tmp=path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,meta=json.dumps(info,allow_nan=False),
                        **{k:v.detach().numpy() for k,v in data.items()})
    tmp.replace(path)


@torch.no_grad()
def panel(job):
    split,label,s=job
    dst=DIR/f"{split}_{label}{s}.npz"
    if dst.exists():
        with np.load(dst) as z:
            assert json.loads(str(z["meta"]))["signature"]==stamp
        return dst.name
    graphs,occ,keys=groups[split]
    m=models[label,s]
    info=dict(signature=stamp,split=split,label=label,seed=s,keys=keys,state=state(m.state_dict()))
    data={}
    for side,g in graphs.items():
        if side=="M" and label.endswith("_off"):
            continue
        p,info[side]=evaluate(m,g,occ,side)
        data.update({side+"_"+k:v for k,v in p.items()})
        if side=="D" and split!="val_20":
            ref=prior[split]["runs"]
            for j,r in enumerate(ref["stay"]["rows"]):
                assert abs(float(p["power"][0,j])-r["power"])<1e-7
                assert abs(float(p["cap_deficit"][0,j].max())-r["gap"])<1e-7
                if occ is not None:
                    assert r["gap"]>1e-3
            if label=="O":
                verify_history(p,ref["o"+str(s)]["rows"])
    if occ is None:
        with meter() as check:
            for side,other in (("D","N"),("N","D")):
                g=graphs[other]
                other_state=solve(g,g.coordinates(),data[side+"_x"][1])
                power,_=metric(other_state,g)
                data[side+"_cross_power"]=power
                data[side+"_cross_gap"]=other_state["max_cap_deficit"]
                ratio=power*data[side+"_power"][1]/data["D_power"][0].square()
                assert ratio.min()>=1.-1.e-8
                torch.testing.assert_close(data["D_x"][0],data[side+"_x"][0],rtol=0,atol=0)
                torch.testing.assert_close(data["D_Q"][0],data[side+"_Q"][0],rtol=1e-10,atol=1e-9)
            assert check["calls"]==2
        info["cross"]=check
    assert state(m.state_dict())==info["state"]
    write_packet(dst,data,info)
    return dst.name


def lock_all():
    global pack,stamp,groups,models,prior
    stamp=signature()
    pack=old.archive()
    groups,setup=inputs()
    models={(label,s):load(label,s) for label in (*TAGS,"contrast_off","damage_cond_off") for s in SEEDS}
    prior={k:read(BASE/"assessment"/(k+".json")) for k in (*SPLITS,*EVENTS)}
    for k,v in prior.items():
        assert v["stamp"]["seal"]==sha(BASE/"sealed.json")
        if k in EVENTS:
            assert v["events"]==setup[k]["events"]
    DIR.mkdir(exist_ok=True)
    jobs=[(t,a,s) for t in groups for a,s in models if not (t in EVENTS and a.endswith("_off"))]
    tic=perf_counter()
    with get_context("fork").Pool(10) as pool:
        files=list(pool.imap_unordered(panel,jobs))
    assert len(files)==len(set(files))==124
    original.models={}
    refs={}
    for tag,(graphs,occ,_) in groups.items():
        refs[tag]={}
        for side,g in graphs.items():
            if side=="D" and tag in prior:
                r=prior[tag]["runs"]["unit"]
            else:
                r=original.one_method("unit",g,None)
            assert r["calls"]==16
            refs[tag][side]=r
    save(ROOT/"unit.json",refs)
    assert stamp==signature()
    save(ROOT/"synthetic.json",dict(signature=stamp,setup=setup,seconds=perf_counter()-tic,
            files={f:sha(DIR/f) for f in sorted(files)},unit=sha(ROOT/"unit.json")))
    print("SYNTHETIC",len(files),sha(ROOT/"synthetic.json"))


def anatomy():
    # No real data is used by the training, locking or synthetic verification functions.
    stamp=signature()
    verified=read(ROOT/"verified.json")
    assert sha(ROOT/"synthetic.json")==verified["source"] and read(ROOT/"synthetic.json")["signature"]==stamp
    out=ROOT/"anatomy"
    out.mkdir(exist_ok=True)
    previous=read(BASE/"assessment"/"anatomy.json")
    assert previous["stamp"]["seal"]==sha(BASE/"sealed.json")
    real=physics.MicrovascularBatch(**old.archive()["real_holdout_secomb"])
    g,align=original.alignment(real)
    assert align["fingerprint"]==previous["alignment"]["fingerprint"]
    assert (int(g.node_mask.sum()),int(g.edge_mask.sum()),int(g.capillary_mask.sum()))==(972,1130,553)
    assert int(g.fixed_mask.sum())==1 and int(g.node_inflow.ne(0).sum())==35
    files={}
    for label in REAL:
        for s in SEEDS:
            path=out/f"{label}{s}.npz"
            if not path.exists():
                m=load(label,s)
                fingerprint=state(m.state_dict())
                data,cost=evaluate(m,g,None,"real")
                assert (data["beta"]==-1).all()
                assert state(m.state_dict())==fingerprint
                assert abs(float(data["power"][0])-align["aligned"]["power"])<1e-6
                write_packet(path,data,dict(state=fingerprint,signature=stamp,seed=s,label=label,
                             cost=cost,source=verified["source"]))
            with np.load(path) as z:
                info=json.loads(str(z["meta"]))
                assert info["signature"]==stamp and info["source"]==verified["source"]
                print(label,s,float(z["power"][-1,0]),int((z["cap_deficit"][-1,0]>TOL).sum()),
                      float(z["cap_deficit"][-1,0].max()),flush=True)
            files[path.name]=sha(path)
    save(ROOT/"anatomy.json",dict(files=files,signature=stamp,alignment=align,
         previous={k:previous["runs"][k] for k in ("o0","o1","unit","stay")}))


if __name__=="__main__":
    torch.set_num_threads(1)
    if sys.argv[1]=="synthetic":
        lock_all()
    elif sys.argv[1]=="anatomy":
        anatomy()
    else:
        raise ValueError(sys.argv)
