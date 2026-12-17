"""Replay, path supervision, then state-conditioned gain with shared W1 starts."""
from pathlib import Path
import json
import sys
from time import monotonic

import numpy as np
import torch

import train_demand_release as a
from run_genfp_water_w1 import verify_panels
from src.genfp_competition import CompetitionGain
from src.hanoi_hydraulics import reduce_nominal_hydraulic_metrics
from src.neural_physarum_v2 import uniform_native_shares


ARMS=("replay","path","gain")


def build(arm,seed,device="cpu"):
    model=a.archived_model(Path("archived_w1"),"probe",seed,device,dual=False)
    if arm=="gain":
        model.competition=CompetitionGain(model.memory.hidden_size).to(device)
    return model


def steps(model,arm,old,g,x0,x,*,schedule=None,need_loss=False,loss_graph=None,head_sink=None):
    """Use the already solved next state for offline path scoring, never as a policy input."""
    c=a.ADAPTER.coordinates(g)
    scoring=g if loss_graph is None else loss_graph
    top=a.prepare_topology(g)
    h=None if old is None else a.prefix(model,old,x0,x,c,top)
    assert h is None or not h.requires_grad
    policy=model.bind_graph(g,top)
    trajectory=[x]
    gains=[]
    scores=[]
    for j in range(15):
        cache=[]
        obs=a.fields(g,c,top,x,sink=cache.append)
        if head_sink is not None:
            head_sink(cache[0]["H"])
        if need_loss:
            sol,=cache
            scores.append(reduce_nominal_hydraulic_metrics(
                sol["H"],sol["Q"],sol["dH"],scoring,nom_head_weight=a.ADAPTER.nom_head_weight,
                smooth_tau=a.ADAPTER.smooth_tau)["nom_obj"])
        action,h=policy(obs,top,h,c,x,trajectory[0])
        if schedule is not None:
            alpha=x.new_full((len(x),1),schedule[j])
        elif arm=="gain":
            alpha=model.competition(h,top.edge_mask)
        else:
            alpha=x.new_ones((len(x),1))
        x=a.propose(x,action*alpha,c)
        trajectory.append(x)
        gains.append(alpha.squeeze(1))
    if need_loss:
        scores.append(a.water_score(x,c,scoring,a.ADAPTER)["total"])
    return trajectory,torch.stack(gains,1),scores


def loss_for(model,arm,batch,*,check=False):
    old,g,x0,x=batch
    traj,alpha,score=steps(model,arm,old,g,x0,x,need_loss=True)
    values=torch.stack(score[1:])/score[0].detach()
    def objective(v):
        if arm=="replay" or old is None:
            return a.anchor_loss(v[[4,9,14]])
        return v.log().mean()
    loss=objective(values)
    if check:
        c=a.ADAPTER.coordinates(g)
        reference=torch.stack([a.water_score(y,c,g,a.ADAPTER)["total"] for y in traj])
        other=reference[1:]/reference[0].detach()
        torch.testing.assert_close(values,other,rtol=1e-10,atol=1e-11)
        params=[model.readout.weight,model.memory.weight_hh,model.competition.readout.weight]
        direct=torch.autograd.grad(objective(other),params,retain_graph=True)
        reused=torch.autograd.grad(loss,params,retain_graph=True)
        for u,v in zip(direct,reused,strict=True):
            torch.testing.assert_close(u,v,atol=1e-7,rtol=1e-7)
            assert u.norm()>0 and torch.isfinite(u).all()
    if not loss.isfinite():
        raise ValueError("Non-finite path loss")
    return loss,alpha.detach()


def nominal(graph,ids):
    g=graph.slice(ids)
    x=uniform_native_shares(a.ADAPTER.coordinates(g))
    return None,g,x,x


def train(arm,seed):
    assert arm in ARMS
    for device in ("cpu","cuda"):
        assert json.loads(Path(f"gate_{device}.json").read_text())["verified"]
    a.enable_strict_determinism(3+100*seed)
    m=build(arm,seed).train()
    initial=a.sha256_tensors(m.state_dict())
    old_meta=json.loads(Path(f"prior/out/plain{seed}/manifest.json").read_text())
    shared={k:v for k,v in m.state_dict().items() if not k.startswith("competition.")}
    assert a.sha256_tensors(shared)==old_meta["initial"]
    tight=a.blocks("train")
    normals=verify_panels(Path("panels.pt"),"cpu")[0]["train"]
    rng=np.random.default_rng(31773+seed)
    root=Path(f"out/{arm}{seed}")
    root.mkdir()
    opt=torch.optim.AdamW(m.parameters(),lr=a.LR,weight_decay=a.WEIGHT_DECAY)
    log=[]
    for old in old_meta["history"]:
        tic=monotonic()
        replay=rng.permutation(64)
        losses=[]
        alphas=[]
        for ids,paired in zip(torch.tensor(old["order"]).split(8),torch.tensor(replay).split(8),strict=True):
            for head in (0,1):
                opt.zero_grad(set_to_none=True)
                values=[]
                for batch in (a.case(tight[head],ids,old["task"]),nominal(normals[head],paired)):
                    loss,alpha=loss_for(m,arm,batch)
                    (.5*loss).backward()
                    values.append(loss.item())
                    alphas.append(float(alpha[:,0].mean()))
                torch.nn.utils.clip_grad_norm_(m.parameters(),a.GRAD_CLIP,error_if_nonfinite=True)
                opt.step()
                losses.append(values)
        record=dict(epoch=old["epoch"],task=old["task"],updates=len(losses),
                    loss=np.mean(losses,axis=0).tolist(),first_strength=np.mean(np.reshape(alphas,(-1,2)),axis=0).tolist(),
                    seconds=monotonic()-tic)
        print(arm,seed,record,flush=True)
        log.append(dict(record,order=old["order"],replay=replay.tolist()))
        (root/"history.json").write_text(json.dumps(log))
    assert len(log)==12 and sum(z["updates"] for z in log)==192
    path=root/"e12.pt"
    torch.save(m.state_dict(),path)
    (root/"manifest.json").write_text(json.dumps(dict(arm=arm,seed=seed,initial=initial,
        shared=old_meta["initial"],history=log,sha=a.sha256_file(path))))


if __name__=="__main__":
    torch.set_num_threads(1)
    train(sys.argv[1],int(sys.argv[2]))
