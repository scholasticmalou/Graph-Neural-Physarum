"""Frozen P: actual loss at service loss, nominal step replay and gradient balance."""
from dataclasses import replace
import json
from pathlib import Path
import sys

import torch

import evaluate_competition as e
import train_competition as t
from evaluate_demand_release import score
from src.hanoi_hydraulics import solve_hazen_williams,reduce_nominal_hydraulic_metrics


a=e.a
PRIOR=Path("prior")
MARGIN=2*a.ADAPTER.smooth_tau


def restore(arm,s):
    m=t.build("path",s)
    if arm!="w1":
        root=PRIOR/"out"/f"{arm}{s}"
        meta=e.read(root/"manifest.json")
        assert meta["initial"]==a.sha256_tensors(m.state_dict())
        assert e.digest(root/"e12.pt")==meta["sha"]
        m.load_state_dict(torch.load(root/"e12.pt",weights_only=True))
    return m.eval()


def shifted(g,offset):
    users=g.node_mask & ~g.effective_res_mask()
    return replace(g,h_min_node=g.effective_h_min()+users.double()*offset)


def metrics(g,sol):
    return reduce_nominal_hydraulic_metrics(sol["H"],sol["Q"],sol["dH"],g,
        nom_head_weight=a.ADAPTER.nom_head_weight,smooth_tau=a.ADAPTER.smooth_tau)


def charges(g,c,x):
    sol=solve_hazen_williams(c.to_native(x),g)
    base=metrics(g,sol)
    new=metrics(shifted(g,MARGIN),sol)
    return torch.stack([base["nom_max_deficit"],base["nom_diss_kw"],base["nom_obj"],new["nom_obj"]],-1)


@torch.no_grad()
def crossing(k):
    doc=e.read(PRIOR/f"eval/{k}.json")
    batch=e.inputs(*e.JOBS[k],True)["wide"]
    g=batch[1]
    c=a.ADAPTER.coordinates(g)
    output=[]
    for s in (0,1):
        model=restore("path",s)
        trace=t.steps(model,"path",*batch[:4])[0]
        scores=torch.stack([charges(g,c,x) for x in trace])
        for i,r in enumerate(doc["outputs"]["wide"][f"path{s}"]):
            z=scores[:,i]
            torch.testing.assert_close(z[:,0],torch.tensor(r["path"],dtype=torch.double),atol=1e-7,rtol=1e-8)
            first=r["first_service"]
            row=dict(seed=s,group=k,i=i,first=first,relost=r["relost"],scores=z.tolist())
            if first is not None:
                changes=(z[first+1:,1:]/z[first,1:]).log().sum(0)/15
                row.update(delta=changes.tolist(),end=(z[-1,1:]-z[first,1:]).tolist())
                if r["relost"]:
                    j=first+1+int((z[first+1:,0]>e.TOL).nonzero()[0,0])
                    row.update(cross=j,onset=(z[j,1:]-z[j-1,1:]).tolist())
            output.append(row)
    return output


@torch.no_grad()
def nominal(k):
    doc=e.read(PRIOR/f"eval/{k}.json")
    _,g,x0,x,_=e.inputs(*e.JOBS[k],True)["nominal"]
    c=a.ADAPTER.coordinates(g)
    top=a.prepare_topology(g)
    obs=a.fields(g,c,top,x)
    output=[]
    for s in (0,1):
        models={name:restore(name,s) for name in ("w1","path")}
        policies={k:m.bind_graph(g,top) for k,m in models.items()}
        first={k:policy(obs,top,None,c,x,x0) for k,policy in policies.items()}
        native={k:a.propose(x,z[0],c) for k,z in first.items()}
        records={}
        for tag,key,match,source in (("w1","w1",None,"w1"),("path","path",None,"path"),
                    ("boost","path","w1","path"),("shrink","w1","path","w1"),
                    ("replace_first","path",None,"w1")):
            action,_=first[source]
            h=first[key][1]
            if match:
                goal=a.tv(x,native[match])
                l,r=goal.new_zeros(len(x)),goal.new_full((len(x),),8.)
                for _ in range(34):
                    mid=(l+r)/2
                    low=a.tv(x,a.propose(x,mid[:,None]*action,c))<goal
                    l,r=torch.where(low,mid,l),torch.where(low,r,mid)
                alpha=(l+r)*.5
            else:
                alpha=x.new_ones(len(x))
            state=a.propose(x,alpha[:,None]*action,c)
            move=a.tv(x,state)
            started=state
            if match:
                assert (move-goal).abs().max()<1e-8
            scores=[charges(g,c,state)]
            for j in range(1,15):
                action,h=policies[key](a.fields(g,c,top,state),top,h,c,state,x0)
                state=a.propose(state,action,c)
                scores.append(charges(g,c,state))
            records[tag]=[]
            for i,r in enumerate(doc["outputs"]["nominal"][f"{key}{s}"]):
                if tag in ("w1","path"):
                    torch.testing.assert_close(state[i],torch.tensor(r["final"],dtype=torch.double),rtol=1e-9,atol=1e-11)
                records[tag].append(dict(alpha=float(alpha[i]),first=float(move[i]),
                       distance=float(a.tv(started,native["w1"])[i]),scores=torch.stack(scores)[:,i].tolist()))
        for i in range(len(x)):
            output.append(dict(seed=s,group=k,i=i,methods={k:v[i] for k,v in records.items()}))
    return output


def gradient(job):
    # Fixed, matched training batches; aggregate norms, never update the network.
    arm,seed,head,mode=job
    model=restore(arm,seed)
    block=a.blocks("train")[head]
    normal=t.verify_panels(Path("panels.pt"),"cpu")[0]["train"][head]
    ids=torch.arange(8)
    gradients=[]
    for batch in (a.case(block,ids,mode),t.nominal(normal,ids)):
        model.zero_grad(set_to_none=True)
        loss,_=t.loss_for(model,"path",batch)
        loss.backward()
        gradients.append(torch.cat([p.grad.flatten() if p.grad is not None else torch.zeros_like(p).flatten()
                                    for p in model.parameters()]))
    u,v=gradients
    return dict(arm=arm,seed=seed,head=head,mode=mode,challenge=float(u.norm()),normal=float(v.norm()),
                cosine=float(u@v/(u.norm()*v.norm())))


if __name__=="__main__":
    n=int(sys.argv[1])
    torch.set_num_threads(1)
    a.enable_strict_determinism(0)
    if n<10:
        results=crossing(n)
    elif n<20:
        results=nominal(n)
    else:
        jobs=[(a,s,h,t) for a in ("w1","path") for s in (0,1) for h in (0,1) for t in ("tight","wide")]
        results=gradient(jobs[n-20])
    Path(f"audit/{n}.json").write_text(json.dumps(results,allow_nan=False))
    print("verified",n)
