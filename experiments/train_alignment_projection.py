"""Recover nominal performance with a two-halfspace projection of the AdamW displacement."""
import json
from pathlib import Path
import sys
import time

import torch
from torch.nn.utils import parameters_to_vector

import train_pressure_alignment as f
from train_shared_replay import teacher


ROOT=Path("project")


def project(d,gu,gv):
    vectors=torch.stack((gu,gv))
    unit=vectors/vectors.norm(dim=1,keepdim=True).clamp_min(1e-30)
    # With two inequalities, the closest point is inside, on a face, or
    # on their intersection. The origin is a fallback for degenerate faces.
    faces=d[None]-(unit@d)[:,None]*unit
    orth=unit[1]-(unit[0]@unit[1])*unit[0]
    orth=orth-(unit[0]@orth)*unit[0]
    orth=orth/orth.norm().clamp_min(1e-30)
    both=faces[0]-orth*(orth@faces[0])
    candidates=torch.cat((d[None],faces,both[None],torch.zeros_like(d)[None]))
    feasible=((candidates@unit.T)<=1e-12).all(1)
    dist=(candidates-d).square().sum(1).masked_fill(~feasible,torch.inf)
    k=int(dist.argmin())
    return candidates[k],k


def gate():
    d=torch.tensor([1.,-2.,3.],dtype=torch.double)
    x,y,z=torch.eye(3,dtype=torch.double)
    for u,v,best in [(x,y,d-x),(x,-y,3*z),(-x,y,d),(x,-x,d-x),(x,x,d-x),
                     (x,0*y,d-x),(x+y,x-y,-.5*(x+y)+3*z),(0*x,0*y,d)]:
        q,_=project(d,u,v)
        torch.testing.assert_close(q,best)
    x,y,z=(r.clone() for r in torch.eye(3,dtype=torch.double))
    q,_=project(x+y+z,x,-x+y*.001)
    torch.testing.assert_close(q,z)
    print("verified projection")


def run(arm,seed):
    assert arm in ("raw","project")
    f.a.enable_strict_determinism(3+seed*100)
    m=teacher(seed,"tight").train()
    root=ROOT/f"out/{arm}{seed}"
    root.mkdir()
    start=f.a.sha256_tensors(m.state_dict())
    schedule=json.loads(Path(f"out/margin{seed}/history.json").read_text())
    opt=torch.optim.AdamW(m.parameters(),lr=f.a.LR,weight_decay=f.a.WEIGHT_DECAY)
    graphs=f.a.blocks("train")
    normals=f.t.verify_panels(Path("panels.pt"),"cpu")[0]["train"]
    history=[]
    for epoch in schedule:
        tic=time.monotonic()
        updates=[]
        for ids,paired in zip(torch.tensor(epoch["order"]).split(8),torch.tensor(epoch["replay"]).split(8),strict=True):
            for head in (0,1):
                lc,u=f.gradients(m,f.a.case(graphs[head],ids,epoch["task"]),True)
                ln,v=f.gradients(m,f.t.nominal(normals[head],paired),False)
                # gradients() clears the challenge gradient before the nominal backward.
                torch.nn.utils.clip_grad_norm_(m.parameters(),f.a.GRAD_CLIP,error_if_nonfinite=True)
                with torch.no_grad():
                    original=parameters_to_vector(m.parameters())
                    opt.step()
                    raw=parameters_to_vector(m.parameters())-original
                    q,face=project(raw,u,v)
                    if arm=="project" and face:
                        accepted=original+q
                        offset=0
                        for p in m.parameters():
                            p.copy_(accepted[offset:offset+p.numel()].reshape_as(p))
                            offset+=p.numel()
                    d=parameters_to_vector(m.parameters())-original
                    if arm=="project":
                        assert all(d@a<=1e-10*(1+a.norm()) for a in (u,v))
                    updates.append(dict(head=head,face=face,cost_c=lc,cost_n=ln,proposed_c=float(u@raw),
                        proposed_n=float(v@raw),actual_c=float(u@d),actual_n=float(v@d),size=float(d.norm())))
        record=dict(epoch=epoch["epoch"],seconds=time.monotonic()-tic,changed=sum(r["face"]>0 for r in updates))
        print(arm,seed,record,flush=True)
        history.append(dict(record,updates=updates))
        (root/"history.json").write_text(json.dumps(history))
    assert sum(len(r["updates"]) for r in history)==192
    dest=root/"e12.pt"
    torch.save(m.state_dict(),dest)
    (root/"manifest.json").write_text(json.dumps(dict(arm=arm,seed=seed,initial=start,
         sha=f.a.sha256_file(dest),source=f.a.sha256_file(Path(f"out/margin{seed}/e12.pt")),
         schedule=f.a.sha256_file(Path(f"out/margin{seed}/history.json")))))


if __name__=="__main__":
    torch.set_num_threads(1)
    gate()
    if len(sys.argv)>1:
        run(sys.argv[1],int(sys.argv[2]))
