"""Paired same-history thresholds; the actor sees only the actual graph state."""
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch
import train_closedloop as c
from src.hanoi_hydraulics import solve_hazen_williams

a, e, t = c.a, c.e, c.t
ARMS = ("mix","pair","cross")


def twins(block, ids, loose, task, device="cpu"):
    old,g,x0,x = a.case(block,torch.cat([ids,loose]),task)
    n = len(ids)
    g = replace(g,h_min_node=torch.cat((g.effective_h_min()[:n],old.effective_h_min()[n:])))
    return tuple(z.to(device) for z in (old,g,x0,x))


def gaps(g, heads):
    users = g.node_mask & ~g.effective_res_mask()
    return (g.effective_h_min()[:,None]-heads).relu().masked_fill(~users[:,None],0.)


def run_pair(m,batch):
    old,g,x0,x = batch
    heads = []
    path = t.steps(m,"path",*batch,head_sink=heads.append)[0]
    co = a.ADAPTER.coordinates(g)
    sol = solve_hazen_williams(co.to_native(path[-1]),g)
    heads.append(sol["H"])
    levels = torch.stack([h.amin(1) for h in heads[1:]],1)
    # Both designs scored with their original (loose) requirements.
    obj = t.reduce_nominal_hydraulic_metrics(sol["H"],sol["Q"],sol["dH"],old,
        nom_head_weight=a.ADAPTER.nom_head_weight,smooth_tau=a.ADAPTER.smooth_tau)["nom_obj"]
    return levels,obj,path


def contrasts(d,other_d,y,other_y):
    return c.excess(d,other_d.detach()).mean(), ((y/other_y.detach()).log()-1e-8).relu().mean()


def terms(m,batch,ref,ref_loose,cross,*,cost_loss=c.excess):
    levels,obj,_ = run_pair(m,batch)
    n = len(ref)
    g = batch[1].slice(slice(0,n))
    d = gaps(g,levels[:n])
    losses = [c.excess(d,ref).mean(),cost_loss(obj[n:],ref_loose).mean()]
    if cross:
        losses.extend(contrasts(d,gaps(g,levels[n:]),obj[n:],obj[:n]))
    return torch.stack(losses)


def plan(row,arm):
    batches = torch.tensor(row["order"]).split(8)
    normal = torch.tensor(row["replay"]).split(8)
    assert sorted(row["order"]) == sorted(row["replay"]) == list(range(64))
    for i,ids in enumerate(batches):
        loose = batches[(i+1)%len(batches)] if arm=="mix" else ids
        assert not torch.isin(ids,loose).any() if arm=="mix" else torch.equal(ids,loose)
        yield ids,loose,normal[i]


@torch.no_grad()
def cache(s,h):
    model = c.base("w1",s)
    block = a.blocks("train")[h]
    old,_,x0,x = a.case(block,torch.arange(64),"tight")
    path = t.steps(model,"path",old,old,x0,x)[0]
    score = a.water_score(path[-1],a.ADAPTER.coordinates(old),old,a.ADAPTER)["total"]
    assert torch.isfinite(score).all() and (score>0).all()
    torch.save(dict(y=score,model=a.sha256_tensors(model.state_dict())),f"cache/{s}_{h}.pt")
    print(s,h,score.mean().item())


def gate(device):
    m = c.base("margin",0,device)
    block = a.blocks("train")[1]
    ids = torch.arange(3)
    batch = twins(block,ids,ids,"wide",device)
    old,g,x0,x = batch
    levels,obj,path = run_pair(m,batch)
    n = len(ids)
    assert torch.equal(x[:n],x[n:]) and torch.equal(x0[:n],x0[n:])
    co = a.ADAPTER.coordinates(old)
    d = gaps(g.slice(slice(0,n)),levels[:n])
    alt = gaps(g.slice(slice(0,n)),levels[n:])
    actual = torch.stack([e.score(g,co,z)[0] for z in path[1:]],1)
    torch.testing.assert_close(d,actual[:n],atol=1e-8,rtol=1e-8)
    torch.testing.assert_close(obj,a.water_score(path[-1],co,old,a.ADAPTER)["total"])
    strict = g.slice(slice(0,n))
    direct = torch.stack([e.score(strict,a.ADAPTER.coordinates(strict),z[n:])[0] for z in path[1:]],1)
    torch.testing.assert_close(alt,direct,atol=1e-8,rtol=1e-8)
    p = [m.memory.weight_hh,m.readout.weight]
    left = torch.autograd.grad(d.mean()+obj.log().mean(),p,retain_graph=True)
    right = torch.autograd.grad(actual[:n].mean()+a.water_score(path[-1],co,old,a.ADAPTER)["total"].log().mean(),p)
    for u,v in zip(left,right,strict=True):
        assert u.isfinite().all() and u.norm()>0
        torch.testing.assert_close(u,v,rtol=1e-6,atol=1e-7)
    for half in (slice(0,n),slice(n,None)):
        alone = t.steps(m,"path",old.slice(half),g.slice(half),x0[half],x[half])[0]
        for z,q in zip(alone,path,strict=True):
            torch.testing.assert_close(z,q[half],rtol=1e-7,atol=1e-9)
    targets = [torch.ones_like(d,requires_grad=True),torch.ones_like(d,requires_grad=True),
               torch.ones_like(obj,requires_grad=True),torch.ones_like(obj,requires_grad=True)]
    u,v,y,z = targets
    assert sum(contrasts(u,v,y,z)).item()==0
    sum(contrasts(2*u,v,2*y,z)).backward()
    assert u.grad.sum()>0 and y.grad.sum()>0 and v.grad is z.grad is None
    for arm in ARMS:
        batches = list(plan(e.read(Path("prior/out/margin0/manifest.json"))["history"][0],arm))
        assert sorted(torch.cat([b[1] for b in batches]).tolist())==list(range(64))
    result = dict(device=device,verified=True,mean=obj.detach().mean().item())
    Path(f"gate_{device}.json").write_text(json.dumps(result))
    print(result)


def train(arm,s,*,service_trial=None,cycles=1,cost_loss=c.excess,head_rate=None):
    assert arm in ARMS or (arm=="global" and service_trial is not None)
    assert cycles >= 1 and (head_rate is None or arm=='global')
    for device in ("cpu","cuda"):
        assert e.read(Path(f"gate_{device}.json"))["verified"]
    m = c.base("margin",s).train()
    stamp = a.sha256_tensors(m.state_dict())
    w1 = a.sha256_tensors(c.base("w1",s).state_dict())
    blocks = a.blocks("train")
    normals = c.normal("train")
    refs = {}
    files = {}
    for h in (0,1):
        for k in ("nominal","tight","wide","loose"):
            f = Path(f"cache/{s}_{h}.pt" if k=="loose" else f"previous/cache/{s}_{h}_{k}.pt")
            data = torch.load(f,weights_only=True)
            assert data["model"] == (w1 if k in ("nominal","loose") else stamp)
            refs[h,k] = data["y"]
            files[str(f)] = e.digest(f)
    label = getattr(service_trial, 'output_label', arm)
    root = Path(f"out/{label}{s}")
    root.mkdir()
    opt = torch.optim.AdamW(m.parameters(),lr=a.LR,weight_decay=a.WEIGHT_DECAY)
    if service_trial is not None:
        service_trial.setup(m,opt,root)
    source = Path(f"prior/out/margin{s}/manifest.json")
    history = []
    schedule = e.read(source)["history"]
    assert [row['epoch'] for row in schedule]==list(range(1,13))
    for ep,row in enumerate(schedule*cycles,1):
        start = time.monotonic()
        task = row["task"]
        records = []
        for ids,loose,nom in plan(row,arm):
            for h in (0,1):
                opt.zero_grad(set_to_none=True)
                loss = terms(m,twins(blocks[h],ids,loose,task),refs[h,task][ids],refs[h,"loose"][loose],arm=="cross",cost_loss=cost_loss)
                context_stats = service_trial.capture() if service_trial else {}
                if head_rate is not None:
                    rate = head_rate(16*(ep-1)+len(records))
                    assert opt.param_groups[0]['lr']==a.LR and len(opt.param_groups)==2
                    opt.param_groups[1]['lr'] = rate
                    context_stats.update(head_lr=rate,body_lr=a.LR)
                (loss.sum()/3).backward()
                normal = cost_loss(c.result(m,t.nominal(normals[h],nom)),refs[h,"nominal"][nom]).mean()
                (normal/3).backward()
                norm = torch.nn.utils.clip_grad_norm_(m.parameters(),a.GRAD_CLIP,error_if_nonfinite=True)
                opt.step()
                records.append(dict(strict=ids.tolist(),loose=loose.tolist(),normal=nom.tolist(),head=h,
                                    norm=float(norm),terms=loss.detach().tolist(),nominal=normal.item(),**context_stats))
                if service_trial:
                    service_trial.reset()
        history.append(dict(task=task,epoch=ep,updates=records,seconds=time.monotonic()-start))
        (root/"history.json").write_text(json.dumps(history,allow_nan=False))
        if service_trial is not None and (ep%3==0 or cycles>1) and ep<12*cycles:
            service_trial.snapshot(m,root,ep)
        print(arm,s,ep,round(time.monotonic()-start,1),torch.tensor([r["terms"]+[r["nominal"]] for r in records]).mean(0).tolist(),flush=True)
    assert len(history)==12*cycles and sum(len(r["updates"]) for r in history)==192*cycles
    final=root/f'e{12*cycles}.pt'
    torch.save(m.state_dict(),final)
    (root/"manifest.json").write_text(json.dumps(dict(arm=arm,seed=s,initial=stamp,source=e.digest(source),
        refs=files,history=e.digest(root/"history.json"),weights=e.digest(final)),allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(1)
    a.enable_strict_determinism(3 if sys.argv[1]=="gate" else 3+100*int(sys.argv[2]))
    if sys.argv[1]=="gate":
        gate(sys.argv[2])
    elif sys.argv[1]=="cache":
        cache(int(sys.argv[2]),int(sys.argv[3]))
    else:
        train(sys.argv[1],int(sys.argv[2]))
