"""Factorial boundary shift and batch-gradient balance on the original P policy."""
import json
import sys
import time
from pathlib import Path

import torch
from torch.nn.utils import parameters_to_vector

import train_competition as t
from audit_pressure_alignment import MARGIN, shifted


a=t.a
ARMS=("margin","balance","both")


def loss(model,batch,with_margin):
    old,g,x0,x=batch
    if not with_margin or old is None:
        return t.loss_for(model,"path",batch)[0]
    _,_,values=t.steps(model,"path",*batch,need_loss=True,loss_graph=shifted(g,MARGIN))
    return (torch.stack(values[1:])/values[0].detach()).log().mean()


def gradients(model,batch,with_margin):
    model.zero_grad(set_to_none=True)
    objective=loss(model,batch,with_margin)
    objective.backward()
    grad=parameters_to_vector([p.grad if p.grad is not None else torch.zeros_like(p) for p in model.parameters()])
    if not torch.isfinite(grad).all() or not objective.isfinite():
        raise ValueError("Invalid batch gradient")
    return objective.item(),grad


def merge(u,v,balanced):
    if not balanced:
        return (u+v)*.5
    return .5*(u/u.norm().clamp_min(1e-30)+v/v.norm().clamp_min(1e-30))


def apply(model,opt,gu,gv,balanced):
    before=parameters_to_vector(model.parameters()).detach()
    joint=merge(gu,gv,balanced)
    offset=0
    for p in model.parameters():
        grad=joint[offset:offset+p.numel()].view_as(p)
        if p.grad is not None or grad.count_nonzero():
            p.grad=grad.clone()
        offset+=p.numel()
    assert offset==len(joint)
    torch.nn.utils.clip_grad_norm_(model.parameters(),a.GRAD_CLIP,error_if_nonfinite=True)
    opt.step()
    dx=parameters_to_vector(model.parameters()).detach()-before
    return dict(nc=float(gu.norm()),nn=float(gv.norm()),cos=float(torch.cosine_similarity(gu,gv,0)),
                actual_challenge=float(dx@gu),actual_nominal=float(dx@gv))


def gate(device):
    a.enable_strict_determinism(3)
    model=t.build("path",0,device).train()
    block=a.blocks("train")[1]
    old,g,x0,x=a.case(block,torch.arange(4),"tight")
    batch=(old.to(device),g.to(device),x0.to(device),x.to(device))
    plain,gu=gradients(model,batch,False)
    adjusted,gs=gradients(model,batch,True)
    ref=shifted(batch[1],MARGIN)
    model.zero_grad(set_to_none=True)
    path,_,scores=t.steps(model,"path",*batch,need_loss=True)
    c=a.ADAPTER.coordinates(batch[1])
    manual=torch.stack([a.water_score(y,c,ref,a.ADAPTER)["total"] for y in path])
    loss_manual=(manual[1:]/manual[0].detach()).log().mean()
    loss_manual.backward()
    grad=parameters_to_vector([p.grad if p.grad is not None else torch.zeros_like(p) for p in model.parameters()])
    torch.testing.assert_close(grad,gs,rtol=1e-6,atol=1e-8)
    assert abs(float(loss_manual.detach())-adjusted)<1e-9
    with torch.no_grad():
        modified=t.steps(model,"path",*batch,need_loss=True,loss_graph=ref)[0]
        assert all(torch.equal(u,v) for u,v in zip(path,modified,strict=True))
    assert plain!=adjusted and not torch.equal(gu,gs)
    # Check the original P all-step objective against a separate physical replay.
    model.zero_grad(set_to_none=True)
    fresh=t.steps(model,"path",*batch)[0]
    raw=torch.stack([a.water_score(y,c,batch[1],a.ADAPTER)["total"] for y in fresh])
    obj=(raw[1:]/raw[0].detach()).log().mean()
    obj.backward()
    original_grad=parameters_to_vector([p.grad if p.grad is not None else torch.zeros_like(p) for p in model.parameters()])
    torch.testing.assert_close(original_grad,gu,rtol=1e-6,atol=1e-8)
    torch.testing.assert_close(raw.detach(),torch.stack(scores).detach())
    assert abs(plain-obj.item())<1e-9
    u=gu.new_tensor([100.,0.])
    v=gu.new_tensor([-1.,1.])
    assert merge(u,v,False)@v<0 and merge(u,v,True)@v>0 and merge(u,v,True)@u>0
    assert merge(u,-u,True).norm()==0 and merge(u,u*0,True).isfinite().all()
    record=dict(device=device,base=plain,adjusted=adjusted,verified=True)
    Path(f"gate_{device}.json").write_text(json.dumps(record))
    print(record)


def train(arm,s):
    assert arm in ARMS
    for device in ("cpu","cuda"):
        assert json.loads(Path(f"gate_{device}.json").read_text())["verified"]
    a.enable_strict_determinism(3+100*s)
    model=t.build("path",s).train()
    old=json.loads(Path(f"prior/out/path{s}/manifest.json").read_text())
    initial=a.sha256_tensors(model.state_dict())
    assert initial==old["initial"]
    blocks=a.blocks("train")
    normals=t.verify_panels(Path("panels.pt"),"cpu")[0]["train"]
    opt=torch.optim.AdamW(model.parameters(),lr=a.LR,weight_decay=a.WEIGHT_DECAY)
    root=Path(f"out/{arm}{s}")
    root.mkdir()
    log=[]
    for row in old["history"]:
        start=time.monotonic()
        steps=[]
        for ids,paired in zip(torch.tensor(row["order"]).split(8),torch.tensor(row["replay"]).split(8),strict=True):
            for head in (0,1):
                batch=a.case(blocks[head],ids,row["task"])
                nominal=t.nominal(normals[head],paired)
                x,gu=gradients(model,batch,arm in ("margin","both"))
                y,gv=gradients(model,nominal,False)
                info=apply(model,opt,gu,gv,arm in ("balance","both"))
                steps.append(dict(info,head=head,challenge=x,nominal=y))
        assert len(steps)==16
        stats=dict(epoch=row["epoch"],task=row["task"],order=row["order"],replay=row["replay"],
                   stats=steps,seconds=time.monotonic()-start)
        log.append(stats)
        print(arm,s,row["epoch"],row["task"],stats["seconds"],flush=True)
        (root/"history.json").write_text(json.dumps(log))
    assert len(log)==12
    path=root/"e12.pt"
    torch.save(model.state_dict(),path)
    (root/"manifest.json").write_text(json.dumps(dict(arm=arm,seed=s,sha=a.sha256_file(path),
        initial=initial,history=log,source=a.sha256_file(Path(f"prior/out/path{s}/manifest.json")))))


if __name__=="__main__":
    torch.set_num_threads(1)
    if sys.argv[1]=="gate":
        gate(sys.argv[2])
    else:
        train(sys.argv[1],int(sys.argv[2]))
