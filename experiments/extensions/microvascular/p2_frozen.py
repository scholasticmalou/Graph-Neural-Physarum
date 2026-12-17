"""Cross the control attributes read by MicroO with the actual equilibrium boundary."""
from pathlib import Path
from multiprocessing import get_context
from time import perf_counter
import json

import numpy as np
import torch

from p2_check import (ROOT, old, topology, solve, project, data, meter, chi, observe,
                      model, flow_boundary, gates, read, save, sha, state, check_identity,
                      identity_t0, cross, margins, metric, TOL)

OUT=ROOT/"runs"


def dist(g,src):
    # Distances from a node set to the nearer endpoint of each valid edge.
    u,v=g.edge_index.unbind(1)
    far=g.node_mask.shape[1]+1
    d=torch.full_like(g.node_mask,far,dtype=torch.long).masked_fill(src,0)
    for _ in range(far):
        a,b=(d.gather(1,t).masked_fill(~g.edge_mask,far) for t in (u,v))
        new=d.scatter_reduce(1,u,b+1,"amin").scatter_reduce(1,v,a+1,"amin")
        if torch.equal(d,new):
            break
        d=new
    assert (d[g.node_mask]<far).all()
    return torch.minimum(d.gather(1,u),d.gather(1,v)).masked_fill(~g.edge_mask,-1)


def difference(a,b,field):
    gap=(a[field]-b[field]).abs()
    return gap.amax(-1) if gap.ndim==3 else gap


def snapshot(m,g,x,init,idx):
    co=g.coordinates()
    fixed=flow_boundary(g,init,idx)
    sol=solve(fixed,co,x)
    errors=check_identity(init,sol)
    z=observe(m,fixed,x,init)
    assert not z["source"].any()
    natural,h=m.decide(fixed,topology(fixed),co,x,sol,None)
    matched=(natural-z["score"]).abs().max()
    assert matched<1e-8
    assert (chi(fixed,sol)>0).all()
    return fixed,z,dict(chi=chi(fixed,sol).tolist(),errors=errors,
                       action_error=float(matched),hidden_error=float((z["h"]-h).abs().max()))


def trace(m,actor,world,first,init,x):
    co=world.coordinates()
    top=topology(actor)
    step=first["y"]
    h=first["h"]
    records=[]
    for t in range(16):
        sol=init if t==0 else solve(world,co,x)
        p,obj=metric(sol,world)
        cap=world.capillary_mask & world.edge_mask
        gap=sol["cap_deficit"]
        assert torch.equal((gap.amax(1)<=TOL),sol["cap_feasible"])
        if t==0:
            a=first["score"]
        elif t<15:
            a,h=m.decide(actor,top,co,x,sol,h)
            step=project(x,a,co)
        row=dict(x=x,power=p,obj=obj,deficit=gap,flow=sol["Q"],P=sol["P"],
                 active=((margins(world,sol)<.02)&cap).sum(1))
        if t<15:
            row.update(score=a,hidden=h)
            co.require_feasible(step)
            x=step
        if t==1:
            after=sol
        records.append(row)
    packet={k:torch.stack([v[k] for v in records if k in v]) for k in records[0]}
    return packet,after


@torch.no_grad()
def run(item):
    s,i=item
    target=OUT/f"s{s}_{i}.npz"
    if target.exists():
        with np.load(target) as f:
            assert json.loads(str(f["stamp"]))==stamp
        return target.name
    tic=perf_counter()
    m=model(s)
    frozen=state(m.state_dict())
    ids=list(range(8*i,8*i+8))
    g=train.slice(ids)
    x=old.start(g)
    co=g.coordinates()
    co.require_feasible(x)
    with meter() as initial:
        sol=solve(g,co,x)
        features=identity_t0(g,sol)
        direct=observe(m,g,x,sol)
        assert not direct["source"].any() and not chi(g,sol).any()
    packet=dict(ids=torch.tensor(ids),valid=g.edge_mask,targets=g.capillary_mask&g.edge_mask,
                edges=g.edge_index,cap_min=g.q_min_capillary,lower=co.lower,upper=co.upper,
                dR=dist(g,g.fixed_mask),g0=features,initial_margin=margins(g,sol),d0=direct["score"])
    anchors=[]
    with meter() as anchor_cost:
        for j in range(4):
            fix,z,info=snapshot(m,g,x,sol,j)
            anchors.append(info)
            d=dist(g,g.fixed_mask ^ fix.fixed_mask)
            assert torch.equal(direct["broadcast"],z["broadcast"])
            l1,l2,dh,da=(difference(direct,z,k) for k in ("l1","l2","h","score"))
            assert not (l1[d>0]>1e-10).any() and not (l2[d>=2]>1e-10).any()
            assert not (dh[d>=2]>1e-10).any() and not (da[d>=2]>1e-10).any()
            packet[f"anchor{j}"]=z["score"]
            packet[f"share{j}"]=z["y"]
            if j==0:
                n,flow=fix,z
                packet.update(dchange=d,L1=l1,L2=l2,hidden0=dh)
    # First action and hidden state shared within each row of the 2x2.
    # The actor sees only the chosen public encoding and the realized fields.
    after={}
    ledger={}
    for label,actor,first in (("D",g,direct),("N",n,flow)):
        for world,graph in (("D",g),("N",n)):
            tag=label+world
            with meter() as cost:
                block,after[tag]=trace(m,actor,graph,first,sol,x)
            assert cost["calls"]==15
            ledger[tag]=dict(cost)
            for name,v in block.items():
                packet[tag+"_"+name]=v
        a,b=label+"D",label+"N"
        assert torch.equal(packet[a+"_x"][1],packet[b+"_x"][1])
        assert torch.equal(packet[a+"_hidden"][0],packet[b+"_hidden"][0])
        err=cross(sol,after[a],after[b])
        assert err[:,:2].abs().max()<1.e-8 and err[:,2].min()>-1e-8
        packet[label+"_cross"]=err
    # Additional T1 reads: same material, memory and realized state. Toggle
    # only the public mask. No candidate is executed and no extra solve is made.
    for a in ("D","N"):
        mask=n if a=="D" else g
        for b in ("D","N"):
            tag=a+b
            x1=packet[tag+"_x"][1]
            h1=packet[tag+"_hidden"][0]
            v,_=m.decide(mask,topology(mask),co,x1,after[tag],h1)
            packet[tag+"_toggle"]=v
    assert state(m.state_dict())==frozen
    info=dict(seed=s,block=i,state=frozen,anchors=anchors,init=initial,anchor_cost=anchor_cost,
              path_cost=ledger,seconds=perf_counter()-tic)
    temp=target.with_suffix(".work.npz")
    np.savez_compressed(temp,**{k:v.numpy() for k,v in packet.items()},
                        stamp=json.dumps(stamp),meta=json.dumps(info))
    temp.replace(target)
    return target.name


if __name__=="__main__":
    torch.set_num_threads(1)
    stamp={**gates(),"actor_script":sha(Path(__file__))}
    train=data()
    OUT.mkdir(exist_ok=True)
    tic=perf_counter()
    jobs=[(s,i) for s in (0,1) for i in range(8)]
    with get_context("fork").Pool(8) as pool:
        files=pool.map(run,jobs)
    assert len(set(files))==16
    save(ROOT/"runs.json",dict(files={f:sha(OUT/f) for f in files},stamp=stamp,wall=perf_counter()-tic))
    print("FROZEN",len(files),flush=True)
