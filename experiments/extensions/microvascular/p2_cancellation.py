"""Post hoc attribution: opposed gradients, anchor control and a same-TV feasibility witness."""
from pathlib import Path
from multiprocessing import get_context
from time import perf_counter

import numpy as np
import torch
from p2_check import (ROOT, BASE, old, meter, model, gates, data, sha, save, read, state,
                      injections, flow_boundary, topology, project, solve, TOL)
from p2_gradients import cos

DIR=ROOT/"details"


def gradients(m,g):
    path=list(old.rollout(m,g))
    loss=torch.stack([(r.power/path[0].power.detach()).log() for r in path[1:]]).mean()
    params=list(m.named_parameters())
    gg=torch.autograd.grad(loss,[p for _,p in params],allow_unused=True)
    group={}
    for (name,param),v in zip(params,gg,strict=True):
        block=name.split(".")[0]
        if block in ("edge_fault","node_fault"):
            assert v is None or not v.any()
            continue
        group.setdefault(block,[]).append(torch.zeros_like(param).flatten() if v is None else v.flatten())
    flat={k:torch.cat(v) for k,v in group.items()}
    flat["all"]=torch.cat(list(flat.values()))
    return flat,path[0].sol


def strength(g,sol):
    b=injections(g,sol)
    q=b.masked_fill(~g.fixed_mask,0.)
    return torch.minimum(q.relu().sum(1),(-q).relu().sum(1))/b.relu().sum(1)


def detail(item):
    s,ep,k=item
    path=DIR/f"{s}_{ep}_{k}.json"
    if path.exists():
        assert read(path)["stamp"]==stamp
        return path.name
    previous=ROOT/"grad"/path.name
    assert sha(previous)==jobs[path.name]
    info=read(previous)
    ids=info["ids"]
    d=train.slice(ids)
    m=model(s,ep)
    assert state(m.state_dict())==info["state"]
    with meter() as costs:
        gd,init=gradients(m,d)
        n=flow_boundary(d,init)
        gn,_=gradients(m,n)
    assert costs["systems"]==256
    for g,tag in ((gd,"D"),(gn,"N")):
        assert abs(float(g["all"].norm())-info[tag]["e"])<1e-9
    report={}
    for name,u in gd.items():
        v=gn[name]
        report[name]=[float(u.norm()),float(v.norm()),float(((u+v)*.5).norm()),
                      float(((u-v)*.5).norm()),cos(u,v)]
    assert state(m.state_dict())==info["state"] and all(p.grad is None for p in m.parameters())
    save(path,dict(stamp=stamp,s=s,k=k,ep=ep,solves=costs,groups=report))
    return path.name


@torch.no_grad()
def witness(job):
    s,i=job
    source=ROOT/"runs"/f"s{s}_{i}.npz"
    assert sha(source)==cases[source.name]
    with np.load(source) as z:
        g=train.slice(z["ids"].tolist())
        x=torch.from_numpy(z["NN_x"][0])
        y=torch.from_numpy(z["NN_x"][1])
        assert torch.equal(x,old.start(g))
        r=2*x-y
        co=g.coordinates()
        co.require_feasible(r)
        assert torch.allclose(abs(r-x),abs(y-x),atol=1.e-14,rtol=0)
        with meter() as costs:
            init=solve(g,co,x)
            n=flow_boundary(g,init)
            out=solve(n,co,r)
            err_d=abs(strength(g,init)-1)
            err_n=abs(strength(n,init))
            assert err_d.max()<1e-10 and err_n.max()==0
            # Moving the anchor must leave physical pressure drops unchanged for a common y.
            alt=solve(n,co,y)
            gauge=[]
            for j in (1,2,3):
                g2=flow_boundary(g,init,j)
                check=solve(g2,co,y)
                assert not strength(g2,init).any()
                gauge.append(float((alt["dP"]-check["dP"]).abs().max()))
                torch.testing.assert_close(alt["Q"],check["Q"],rtol=1e-10,atol=1e-9)
            np.testing.assert_allclose(alt["dissipation"].numpy()*old.physics.POWER_NW_PER_NL_MMHG_MIN,
                                       z["NN_power"][1],atol=1e-9,rtol=1e-10)
        ratio=out["dissipation"]/init["dissipation"]
        return dict(s=s,ids=z["ids"].tolist(),solves=costs,gauge=max(gauge),d_error=float(err_d.max()),
                    ratio=ratio.tolist(),gap=out["max_cap_deficit"].tolist(),ok=out["cap_feasible"].tolist())


if __name__=="__main__":
    torch.set_num_threads(1)
    stamp={**gates(),"attribution":sha(Path(__file__)),"base":sha(ROOT/"grad.json"),"paths":sha(ROOT/"runs.json")}
    DIR.mkdir(exist_ok=True)
    assert sha(ROOT/"p2_gradients.py")==read(ROOT/"grad.json")["stamp"]["grad_script"]
    jobs=read(ROOT/"grad.json")["files"]
    cases=read(ROOT/"runs.json")["files"]
    train=data()
    tic=perf_counter()
    with get_context("fork").Pool(8) as pool:
        f=pool.map(detail,[(s,e,k) for s in (0,1) for e in ("init",1,"sealed") for k in range(8)])
        checks=pool.map(witness,[(s,i) for s in (0,1) for i in range(8)])
    assert len(f)==48 and len(checks)==16
    save(ROOT/"details.json",dict(files={x:sha(DIR/x) for x in f},checks=checks,
                                   stamp=stamp,wall=perf_counter()-tic))
    print("PAIR CHECK",sum(sum(v["ok"]) for v in checks),sum(sum(z<1-1e-8 for z in v["ratio"]) for v in checks))
