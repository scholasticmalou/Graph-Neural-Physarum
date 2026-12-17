"""E0 checks, per decision and per trajectory. Uses the training pool exclusively."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import numpy as np
import torch

from p2_coordination import (OUT,X5,T,MODES,JOBS,DELTA,save,read,sha,rollout,census,
                            new_state,backward,state,linear_trace)
from p2_coordination_gate import params,distribution


def stamp():
    receipt=read(OUT/"structure.json")
    assert receipt["stamp"]==params()
    return dict(structure=sha(OUT/"structure.json"),program=sha(Path(__file__)))


def record(net,mode,r,io):
    data=backward(net,r,io)
    theta=torch.stack([x["theta"] for x in r["actions"]])
    design=torch.stack([x["design"] for x in r["actions"]])
    assert torch.equal(theta,.5*torch.ones_like(theta))
    assert not data["per"][:,:-52].any()
    full=torch.cat((design,torch.ones_like(theta)[...,None]),-1)
    linear=(data["action"][...,None]*.25*full).sum(0)
    torch.testing.assert_close(linear,data["per"][:,-52:],atol=1.e-8,rtol=1.e-9)
    if mode!="old":
        assert data["margin"].max()<=0. and data["power"].min()>=0.
        assert data["margin"].abs().max()*T<=1+.5/DELTA and data["power"].max()*T<=.25
    return {k:v.detach().cpu().numpy() for k,v in dict(theta=theta.T,design=full.transpose(0,1),
        ok=r["ok"].T,loss=r["loss"],rho=r["rho"].T,slack=r["m"].T,energy=r["ell"].T,
        m_grad=data["margin"].T,act=data["action"].T,price_grad=data["power"].T,
        contribution=data["per"][:,-52:],clipped=data["cap"][:,-52:]).items()}


def summarize(x):
    good=x["ok"]
    idx=x["index"]
    a=x["act"]
    pos=(x["slack"]<0)
    active=distribution(x["m_grad"][pos])
    raw=distribution(np.linalg.norm(x["contribution"],axis=-1))
    cap=distribution(np.linalg.norm(x["clipped"],axis=-1))
    assert np.isfinite(x["act"]).all() and np.isfinite(x["contribution"]).all()
    direction=-(x["clipped"]*x["repeat"][:,None]).sum(0)/x["repeat"].sum()
    estimate=(x["design"]@direction)*.25
    intact=idx[:,1]<0
    assert intact.sum()==128 and np.array_equal(good[:,0],intact)
    transitions=good[:,:-1]&~good[:,1:]
    times=np.arange(T)[None]
    t0=np.where(good.any(1),good.argmax(1),16)
    fall=np.where(transitions.any(1),transitions.argmax(1),16)
    damage=~intact
    lost=damage&(fall<16)
    stable=damage&(t0<15)&~lost
    early=(t0[:,None]<=times)&(times<fall[:,None])&lost[:,None]
    leading=lost[:,None]&(times==fall[:,None])
    first=intact[:,None]&(times==0)
    def signals(mask):
        g=a[mask]
        proj=estimate[mask]
        return dict(n=len(g),up=(g<-1.e-12).sum(),down=(g>1.e-12).sum(),median=float(np.median(g)) if len(g) else None,
                    share_up=(proj>1.e-12).sum(),share_down=(proj<-1.e-12).sum(),
                    projection=float(proj.mean()) if len(g) else None)
    obs={}
    for k,s in enumerate(("D","N")):
        cut=(idx[:,2]==k)[:,None]
        obs[s]=dict(first=signals(first&cut),earlier=signals(early&cut),fall=signals(leading&cut),
            pre_cases=((a>1.e-12)&early&cut).any(1).sum(),
            entry_safe=signals(stable[:,None]&(times==t0[:,None])&cut),
            entry_lost=signals(lost[:,None]&(times==t0[:,None])&cut))
    fi,fa=signals(first),signals(leading)
    checks=dict(active=active["top"]<=.5,contribution=cap["peak"]<=.5,
          initial=all(obs[s]["first"]["up"]>=32 for s in obs),
          ahead=all(obs[s]["pre_cases"]>0 for s in obs),
          split=fa["n"]>0 and fa["down"]*fi["n"]>fi["down"]*fa["n"])
    return dict(checks=checks,accepted=all(checks.values()),by_side=obs,first=fi,fall=fa,active=active,
            raw=raw,used=cap,clip=int((np.linalg.norm(x["contribution"],axis=-1)>1).sum()),
            action=distribution(a),slope=float(T*abs(x["m_grad"]).max()))


def inspect(job):
    label,mode=job
    torch.set_num_threads(1)
    lock=stamp()
    tag=mode+"_"+label
    folder=OUT/"admit"
    dest=folder/(tag+".json")
    data=dest.with_suffix(".npz")
    if dest.exists():
        current=read(dest)
        assert current["lock"]==lock and current["digest"]==sha(data)
        return tag,current
    m,net=new_state(label)
    before=[state(y.state_dict()) for y in (m,net)]
    logs=[];rows=[];repeat=[];idx=[]
    start=perf_counter()
    for g,occ,identity in census(int(label[-1])):
        with linear_trace(net) as io:
            r=rollout(m,net,mode,label[:-1],g,occ)
        fields=record(net,mode,r,io)
        logs.append(r["info"])
        rows.append(fields)
        repeat.extend([v["repeats"] for v in identity])
        idx.extend([(v["graph"],v["edge"],int(v["side"]=="N")) for v in identity])
    assert before==[state(y.state_dict()) for y in (m,net)]
    z={k:np.concatenate([v[k] for v in rows]) for k in rows[0]}
    z.update(repeat=np.array(repeat),index=np.array(idx))
    assert len(z["index"])==504 and z["repeat"].sum()==1536
    file=X5/("census_"+label+".npz")
    assert sha(file)==read(X5/("a_"+label+".json"))["files"][file.name]
    with np.load(file) as orig:
        assert np.array_equal(orig["key"],z["index"])
        assert np.array_equal(orig["clean_ok"],z["ok"])
        np.testing.assert_allclose(orig["clean_rho"],z["rho"],atol=1.e-7,rtol=1.e-7)
        np.testing.assert_allclose(orig["clean_e"],z["energy"],atol=1.e-7,rtol=1.e-7)
        np.testing.assert_allclose(orig["clean_design"][...,:16],z["design"][...,:16],atol=1.e-6,rtol=1.e-6)
        if mode=="old":
            ref=orig["clean_old_action"]
            drift=float((abs(ref-z["act"])/(1+abs(ref))).max())
            assert drift<1.e-4,drift
        else:
            drift=None
    info=summarize(z)
    np.savez_compressed(data,**z)
    report=dict(label=label,mode=mode,lock=lock,backbone=before[0],initial=before[1],steps=logs,
                report=info,drift=drift,digest=sha(data),elapsed=perf_counter()-start)
    save(dest,report)
    print(tag,info["checks"],"top",round(info["active"]["top"],4),"first",info["first"]["up"],
          "fall",info["fall"]["down"],info["fall"]["n"],"raw/clip",
          round(info["raw"]["peak"],3),round(info["used"]["peak"],3),flush=True)
    return tag,report


def verify():
    lock=stamp()
    entries={}
    for label in JOBS:
        origin=None
        for mode in MODES:
            tag=mode+"_"+label
            path=OUT/"admit"/(tag+".json")
            r=read(path)
            assert r["lock"]==lock and r["digest"]==sha(path.with_suffix(".npz"))
            entries[tag]=dict(report=r["report"],log=sha(path))
            with np.load(path.with_suffix(".npz")) as f:
                common={k:f[k] for k in ("theta","slack","rho","energy","ok","index","repeat")}
                if origin is None:
                    origin=common
                else:
                    assert all(np.array_equal(v,origin[k]) for k,v in common.items())
    return dict(lock=lock,inputs=entries,approved=all(r["report"]["accepted"] for k,r in entries.items()
            if not k.startswith("old_")))


if __name__=="__main__":
    torch.set_num_threads(1)
    folder=OUT/"admit"
    folder.mkdir(exist_ok=True)
    assert not (folder/"receipt.json").exists()
    with ProcessPoolExecutor(max_workers=int(sys.argv[1])) as pool:
        list(pool.map(inspect,[(j,m) for m in MODES for j in JOBS]))
    final=verify()
    save(folder/"receipt.json",final)
    print("E0",final["approved"],sha(folder/"receipt.json"),flush=True)
