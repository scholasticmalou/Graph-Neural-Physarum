"""Post-seal synthetic panels and fixed-state trend sensitivity. No model selection."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import json

import numpy as np
import torch
from p2_factors import (OUT,DATA,ARMS,SEEDS,STAGES,X3,ops,Frozen,rollout,old,head,reference,forecast,
                        state,sha,read,save,count,check_ledger)
from p2_factors_fit import check_run,seal
from p2_suffix import INTACT,EVENTS,GATE,X1,packet,rows,table

DEST=OUT/"runs"


def panels():
    data=torch.load(DATA,weights_only=True)
    index=read(X3/"finished.json")["setup"]
    groups={}
    seen=set()
    for part in ("train_64","val_20",*INTACT):
        g=old.data(data,part)
        keys=ops.sample_keys(g)
        assert index[part]["keys"]==keys and len(set(keys))==len(keys) and not seen.intersection(keys)
        seen.update(keys)
        if part not in INTACT:
            continue
        with packet(part,0,GATE) as (z,_):
            init={"Q":torch.from_numpy(z["D_Q"][0])}
        groups[part]=(dict(D=g,N=ops.flow_boundary(g,init),M=ops.control(g,init,(0,3))),None,keys)
        event="event_"+part
        if event in EVENTS:
            cases=data["thrombosis_events"][part]
            assert index[event]["events"]==cases
            ids=torch.tensor([r["graph_idx"] for r in cases])
            k=torch.tensor([r["occluded_edge"] for r in cases])
            ge=g.slice(ids)
            occ=torch.zeros_like(ge.edge_mask).scatter(1,k[:,None],True)
            assert (ge.edge_mask&occ).sum()==len(cases) and not (ge.capillary_mask&occ).any()
            groups[event]=(dict(D=ge),occ,index[event]["keys"])
    return groups


def setup():
    global groups,policy,models,stamp
    torch.set_num_threads(1)
    tags=read(OUT/"sealed.json")
    stamp=dict(seal=sha(OUT/"sealed.json"),runner=sha(Path(__file__)))
    policy={s:Frozen(s) for s in SEEDS}
    models={}
    for arm in ARMS:
        for seed in SEEDS:
            net=head(seed)
            path=X3/f"{arm}{seed}/e24.pt"
            assert sha(path)==reference(arm,seed)["weights"]
            net.load_state_dict(torch.load(path,weights_only=True))
            assert state(net.state_dict())==reference(arm,seed)["state"]
            models["hist",arm,seed]=net.eval().requires_grad_(False)
            for stage in tags["stages"]:
                models[stage,arm,seed]=check_run(tags["stamp"],stage,arm,seed)[1]
    groups=panels()


def replay(m,net,arm,g,mask,uq):
    memory=[]
    hook=m.core.memory.register_forward_hook(lambda *a:memory.append(1))
    tic=perf_counter()
    try:
        with count() as ledger:
            _,_,_,steps,frames=rollout(m,net,arm,g,mask,uq,True)
    finally:
        hook.remove()
    elapsed=perf_counter()-tic
    check_ledger(ledger,g.batch_size)
    assert len(memory)==15
    data=ops.compress(frames)
    data.update(ops.compress(steps),tgt=g.edge_mask&g.capillary_mask,qmin=g.q_min_capillary,valid=g.edge_mask)
    assert all(torch.isfinite(t).all() for t in data.values())
    return data,dict(systems=ledger,seconds=elapsed,memory=len(memory))


def verify(dst,graphs,mask,meta):
    err=0.
    diffs={}
    part,seed,arm=meta["split"],meta["seed"],meta["arm"]
    with np.load(dst) as z,packet(part,seed,X3,"hl" if arm=="h" else "sql") as (prior,_):
        info=json.loads(str(z["meta"]))
        assert all(info[k]==meta[k] for k in ("split","arm","seed","stage","lock","keys","backbone","head"))
        for side,g in graphs.items():
            pre=side+"_"
            get=lambda k:z[pre+k]
            report=info[side]
            check_ledger(report["systems"],g.batch_size)
            assert report["memory"]==15
            err=max(err,ops.validate(z,graphs["D"],mask,side,dict(calls={"systems":report["systems"]["all_systems"]})))
            for field in ("x","Q","P","power","cap_deficit"):
                np.testing.assert_allclose(get(field)[0],prior[pre+field][0],rtol=1.e-9,atol=1.e-8)
            for field in ("source","full"):
                np.testing.assert_allclose(get(field)[0],prior[pre+field][0],rtol=1.e-8,atol=1.e-9)
            if not meta["uq"] or side!="N":
                np.testing.assert_allclose(get("gain")[0],prior[pre+"gain"][0],atol=1.e-8,rtol=1.e-7)
            else:
                assert (abs(get("gain")[0]-prior[pre+"gain"][0])>1.e-6).any()
            y=get("x")[1:]
            for end,mass in (("source",get("theta")),("full",1-get("theta"))):
                np.testing.assert_allclose(.5*abs(y-get(end)).sum(-1),get("B")*mass,rtol=0,atol=3.e-12)
            if meta["stage"]=="hist":
                ok=get("cap_deficit").max(2)<=1.e-6
                original=prior[pre+"cap_deficit"].max(2)<=1.e-6
                diffs[side]=dict(final=int((ok[-1]!=original[-1]).sum()),
                    path=int((ok!=original).any(0).sum()),states=int((ok!=original).sum()),
                    max_x=float(abs(get("x")-prior[pre+"x"]).max()),
                    max_power=float(abs(get("power")-prior[pre+"power"]).max()))
    return err,diffs


@torch.no_grad()
def score(job):
    part,stage,arm,seed=job
    stem=f"{part}_{stage}_{arm}{seed}"
    graphs,mask,keys=groups[part]
    m=policy[seed]
    net=models[stage,arm,seed]
    uq=stage in ("p","pt")
    info=dict(split=part,arm=arm,stage=stage,seed=seed,keys=keys,lock=stamp,uq=uq,
              backbone=state(m.state_dict()),head=state(net.state_dict()))
    dst=DEST/(stem+".npz")
    if not dst.exists():
        data={}
        for side,g in graphs.items():
            row,info[side]=replay(m,net,arm,g,mask,uq)
            data.update({side+"_"+k:v for k,v in row.items()})
        assert info["backbone"]==state(m.state_dict()) and info["head"]==state(net.state_dict())
        ops.write_packet(dst,data,info)
    err,diff=verify(dst,graphs,mask,info)
    return dst.name,sha(dst),err,diff


@torch.no_grad()
def frozen_read(part_seed):
    part,seed=part_seed
    graphs,mask,keys=groups[part]
    records=[]
    with packet(part,seed,GATE) as (orig,_), packet(part,seed,X1) as (prior,_), count() as ledger:
        for side,g in graphs.items():
            co=g.coordinates()
            flow=ops.Flow(g)
            fields={k:torch.from_numpy(orig[side+"_"+k]) for k in ("x","P","Q","G","power","cap_deficit")}
            first={k:torch.from_numpy(prior[side+"_same_"+k]) for k in ("s_x","f_x","s_q","f_q","s_p","f_p")}
            previous=None
            for t in range(15):
                x=fields["x"][t]
                sol=ops.exact_state(fields,t,flow)
                s,f=first["s_x"][t],first["f_x"][t]
                qs,qf,_,raw=forecast(flow,g,co,x,sol,s,f,False)
                xs,xf,_,new=forecast(flow,g,co,x,sol,s,f,True)
                assert torch.equal(xs,qs) and torch.equal(xf,qf)
                if side!="N":
                    assert torch.equal(raw,new)
                _,w,d=ops.targets(flow,sol["Q"],qs,qf)
                items=ops.objects(flow,sol["Q"],qs,qf,previous)
                previous=items[...,0]
                blank=items.clone()
                blank[...,1]=0.
                mass=ops.tv(f,s)
                conditions=[]
                for a in "sf":
                    test=first[a+"_q"][t]
                    conditions.append((flow.min-test.abs()).masked_fill(~flow.cap,0.).amax(1)<=1.e-6)
                ok=fields["cap_deficit"][t].amax(1)<=1.e-6
                predictions={}
                for (stage,arm,s0),net in models.items():
                    if s0!=seed:
                        continue
                    k=stage+"_"+arm
                    gain=new if stage in ("p","pt") else raw
                    theta=net(items,w,gain,mass)
                    predictions[k]=theta
                    predictions[k+"_trend"]=theta-net(blank,w,gain,mass)
                    # Switch only the estimate on this same frozen state.
                    predictions[k+"_input"]=net(items,w,new,mass)-net(items,w,raw,mass)
                for j,key in enumerate(keys):
                    records.append(dict(split=part,seed=seed,index=j,side=side,graph=key,t=t,
                       ok=int(ok[j]),good_s=int(conditions[0][j]),good_f=int(conditions[1][j]),
                       raw=float(raw[j]),corrected=float(new[j]),m0=float(d["m0"][j]),mf=float(d["mf"][j]),
                       **{k:float(v[j]) for k,v in predictions.items()}))
    assert ledger["all_systems"]==0
    return records


def verify_reads(rr):
    oldrows={(v["split"],v["side"],int(v["seed"]),int(v["t"]),int(v["index"])):v
             for v in rows(X3/"forecast.csv")}
    err=0.
    for q in rr:
        base=oldrows.pop((q["split"],q["side"],q["seed"],q["t"],q["index"]))
        assert q["graph"]==base["graph"]
        for k in ("ok","good_s","good_f"):
            assert int(base[k])==q[k]
        for a in ARMS:
            for k,j in ((a,"hist_"+a),(a+"_hist","hist_"+a+"_trend"),("pred","raw")):
                err=max(err,abs(float(base[k])-q[j]))
    assert not oldrows and len(rr)==5970 and err<1.e-8
    event=[q for q in rr if q["split"] in EVENTS and q["ok"] and q["good_s"]]
    assert sum(1-q["good_f"] for q in event)==181 and sum(q["good_f"] for q in event)==571
    return err


if __name__=="__main__":
    torch.set_num_threads(1)
    sealed=seal()
    assert read(OUT/"sealed.json")==sealed
    DEST.mkdir(exist_ok=True)
    tasks=[(s,stage,a,i) for s in (*INTACT,*EVENTS) for stage in ("hist",*sealed["stages"])
           for a in ARMS for i in SEEDS]
    tic=perf_counter()
    with ProcessPoolExecutor(max_workers=4,initializer=setup) as pool:
        scores=list(pool.map(score,tasks))
        counter=[(s,i) for s in (*INTACT[:2],*EVENTS) for i in SEEDS]
        results=[v for b in pool.map(frozen_read,counter) for v in b]
    runner=dict(seal=sha(OUT/"sealed.json"),runner=sha(Path(__file__)))
    error=verify_reads(results)
    if not (OUT/"readout.csv").exists():
        table(OUT/"readout.csv",results)
    else:
        assert all({k:str(v) for k,v in r.items()}==stored for r,stored in
                   zip(results,rows(OUT/"readout.csv"),strict=True))
    assert seal()==sealed
    meta=dict(lock=runner,files={k:h for k,h,_,_ in scores},drift={k:d for k,_,_,d in scores if d},
              peak=max(err for _,_,err,_ in scores),seconds=perf_counter()-tic,
              readout=sha(OUT/"readout.csv"),sensitivity_error=error)
    assert len(meta["files"])==len(tasks)
    save(OUT/"finished.json",meta)
    print("EVAL",len(tasks),len(results),meta["peak"],error,round(meta["seconds"],1),flush=True)
