"""After all X9b weights are sealed: simulate frozen policies; retain full and compact trajectories."""
from pathlib import Path
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from p2_coordination import (ROOT,OUT,JOBS,MODES,ops,state,rollout,save,sha,read,
                             projections,TOL)
from p2_coordination_fit import permit,verified
from p2_factors_eval import panels
from p2_trace_blocks import OUT as X7


RESULT=OUT/"test"
SMALL=OUT/"release"


def lock():
    sealed=read(OUT/"sealed.json")
    assert len(sealed["experiments"])==16 and sealed["lock"]==permit()
    return dict(seal=sha(OUT/"sealed.json"),runner=sha(Path(__file__)),fit=sealed["lock"])


def compact(r,m,net,mode,arm,g,original,occ,side):
    d=ops.compress(r["frames"])
    d.update(ops.compress(r["actions"]))
    assert d["x"].shape[:2]==(16,g.batch_size) and d["theta"].shape[0]==15
    em=g.edge_mask
    cap=em&g.capillary_mask
    weight=d["weight"]
    assert not weight[:,~cap].any()
    torch.testing.assert_close(weight.sum(2),torch.ones_like(d["theta"]),rtol=0.,atol=1.e-11)
    # Rebuild action inputs and the physical outputs with the historical validator.
    netflow=torch.stack([ops.injections(g,row) for row in r["frames"]])
    fixed=netflow.masked_fill(~g.fixed_mask[None],0.)
    beta=2*torch.minimum(fixed.relu().sum(2),(-fixed).relu().sum(2))/netflow.relu().sum(2)-1
    d["beta"]=beta
    d["obj"]=torch.stack([ops.metric(dict(frame,dissipation=frame["power"]/ops.POWER),g)[1]
                          for frame in r["frames"]])
    d["tgt"]=cap
    d["qmin"]=g.q_min_capillary
    d["valid"]=em
    flowmax=ops.validate({side+"_"+k:v.numpy() for k,v in d.items()},original,occ,side,
                         dict(calls={"systems":g.batch_size*16}))
    d["ok"]=r["ok"]
    theta=d["theta"]
    x=d["x"]
    actual=.5*(x[1:]-d["source"]).abs().sum(-1)
    torch.testing.assert_close(actual,theta*d["B"],atol=3.e-12,rtol=0)
    torch.testing.assert_close(.5*(x[1:]-d["full"]).abs().sum(-1),(1.-theta)*d["B"],atol=3.e-12,rtol=0.)
    z=d["design"].clone()
    derivative=net.output.weight[0]
    readout=(z*derivative).sum(-1)+net.output.bias[0]
    torch.testing.assert_close(readout.sigmoid(),theta,atol=1.e-12,rtol=0)
    remove_e=(readout-(z[...,16:19]*derivative[16:19]).sum(-1)).sigmoid()
    remove_h=(readout-(z[...,19:]*derivative[19:]).sum(-1)).sigmoid()
    assert not d["error"][0].any() and not d["features"][0,:,:,1].any()
    torch.testing.assert_close(d["features"][1:,:,:,1],torch.diff(d["features"][:,:,:,0],dim=0))
    torch.testing.assert_close((d["hidden"]*weight[...,None]).sum(2),d["risk"])
    if mode in ("old","loss"):
        torch.testing.assert_close(theta,remove_e)
    if mode!="gru":
        torch.testing.assert_close(theta,remove_h)
    torch.testing.assert_close(theta[0],remove_e[0],atol=1.e-12,rtol=0)
    base=torch.stack([row["source"] for row in r["actions"]])
    payment=.5*(x[1:]-x[:-1]).abs().sum(-1)
    active=d["cap_deficit"]>TOL
    qscale=d["qmin"].clamp_min(.1)
    state_margin=((d["Q"].abs()-d["qmin"]+TOL)/qscale).masked_fill(~cap,torch.inf).amin(2)
    assert torch.equal(state_margin>=0,r["ok"])
    aux=dict(moves=payment,net=.5*(x[-1]-x[0]).abs().sum(-1),gap_t=d["cap_deficit"].amax(2),
             power_t=d["power"],obj_t=d["obj"],unmet_t=active.sum(2),new_t=(active&~active[:1]).sum(2),
             targets=cap.sum(1),ok=r["ok"],e=r["ell"],margin=state_margin,theta=theta,B=d["B"],
             err_abs=(d["error"].abs()*weight).sum(2),mass=d["mass_error"],
             err_sign=(d["error"]*weight).sum(2),clear_e=remove_e,clear_h=remove_h,
             x0=x[0],initial=x[1]-x[0],initial_s=base[0],initial_f=d["full"][0],
             correction=(z[...,16:19]*derivative[16:19]).sum(-1),memory=(z[...,19:]*derivative[19:]).sum(-1))
    assert all(torch.isfinite(v).all() for v in list(aux.values())+list(d.values()))
    return d,aux,flowmax


def write(path,d):
    pending=path.with_suffix(".partial.npz")
    np.savez_compressed(pending,**{k:(v.numpy() if torch.is_tensor(v) else v) for k,v in d.items()})
    pending.replace(path)
    return sha(path)


def same_state(key,nets):
    # Evaluate every trained head on exactly the same X7 state, including its realized past error.
    receipt=read(ROOT/"past.json")
    outputs={}
    for part in ("event_id_24","event_ood_42"):
        for pol in ("z","p"):
            slot=f"{key}_{part}_{pol}"
            path=X7/key/f"{part}_{pol}.npz"
            past=ROOT/(slot+"_past.npz")
            sealed=receipt["items"][slot]
            assert sha(path)==sealed["source"] and sha(past)==sealed["sha"]
            with np.load(path) as y,np.load(past) as a:
                ids,t=a["index"],a["time"]
                now=lambda name:torch.from_numpy(y[name][ids,t])
                features=now("features")
                w=now("weight")
                gain,mass=now("gain"),now("B")
                er=torch.from_numpy(a["correction_err"])
                h=now("m_current")
                u,r=projections(features,w,er,h)
                q=part+"_"+pol+"/"
                outputs.update({q+"ids":ids,q+"t":t})
                for tag,net in nets.items():
                    for name,err,memory in (("",u,r),("_no_e",u*0,r),("_no_h",u,r*0)):
                        value,_=net.readout(features,w,gain,mass,err,memory,tag)
                        outputs[q+tag+name]=value
    return write(SMALL/("shared_"+key+".npz"),outputs)


@torch.no_grad()
def evaluate(key):
    torch.set_num_threads(1)
    snapshot=lock()
    sealed=read(OUT/"sealed.json")
    folder=RESULT/key
    folder.mkdir(exist_ok=True)
    filename=SMALL/("eval_"+key+".json")
    if filename.exists():
        ref=read(filename)
        assert ref["lock"]==snapshot
        return key,sha(filename)
    nets={}
    models={}
    for mode in MODES:
        proof,m,net=verified(key,mode,snapshot["fit"])
        assert proof==sealed["experiments"][mode+"_"+key]
        nets[mode]=net
        models[mode]=m
    parts=panels()
    saved={}
    tiny={}
    for part,(graphs,occ,keys) in parts.items():
        for side,g in graphs.items():
            initial=None
            for mode in MODES:
                tag=mode+"_"+part+"_"+side
                m=models[mode]
                net=nets[mode]
                count=[]
                hook=m.core.memory.register_forward_hook(lambda *a:count.append(1))
                start=perf_counter()
                try:
                    run=rollout(m,net,mode,key[:-1],g,occ,True)
                finally:
                    hook.remove()
                elapsed=perf_counter()-start
                assert len(count)==15
                d,small,residual=compact(run,m,net,mode,key[:-1],g,graphs["D"],occ,side)
                if initial is None:
                    initial=small
                for k in ("initial_s","initial_f","x0"):
                    torch.testing.assert_close(initial[k],small[k],rtol=0.,atol=0.)
                assert state(net.state_dict())==sealed["experiments"][mode+"_"+key]["weight"]
                assert state(m.state_dict())==sealed["experiments"][mode+"_"+key]["backbone"]
                file=folder/(tag+".npz")
                digest=write(file,d)
                saved[tag]=dict(digest=digest,n=len(keys),graphs=keys,part=part,mode=mode,
                                side=side,seconds=elapsed,residual=residual,**run["info"])
                tiny.update({tag+"/"+field:v for field,v in small.items()})
        print("CHECKED",key,part,flush=True)
    assert len(saved)==44
    assert sum(r["ledger"]["equilibria"] for r in saved.values())==4*271*16
    shared=same_state(key,nets)
    npz=write(SMALL/("eval_"+key+".npz"),tiny)
    save(filename,dict(lock=snapshot,program=key,items=saved,shared=shared,compact=npz))
    return key,sha(filename)


if __name__=="__main__":
    torch.set_num_threads(1)
    snapshot=lock()
    RESULT.mkdir(exist_ok=True)
    SMALL.mkdir(exist_ok=True)
    assert not (SMALL/"finished.json").exists()
    with ProcessPoolExecutor(max_workers=4) as pool:
        traces=dict(pool.map(evaluate,JOBS))
    assert snapshot==lock()
    for key,digest in traces.items():
        record=SMALL/("eval_"+key+".json")
        assert sha(record)==digest
        manifest=read(record)
        for name,attr in manifest["items"].items():
            assert sha(RESULT/key/(name+".npz"))==attr["digest"]
        assert sha(record.with_suffix(".npz"))==manifest["compact"]
        assert sha(SMALL/("shared_"+key+".npz"))==manifest["shared"]
    save(SMALL/"finished.json",dict(lock=snapshot,jobs=traces))
    print("EVALUATED",sha(SMALL/"finished.json"),flush=True)
