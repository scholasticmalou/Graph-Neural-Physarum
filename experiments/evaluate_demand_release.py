"""One frozen four-way evaluation on common graph/threshold/initial materials."""
from pathlib import Path
import json
import sys

import torch

import train_demand_release as a
from src.hanoi_hydraulics import solve_hazen_williams,track_gga_calls
from train_genfp_boundary_heads import load_panels
from src.neural_physarum_v2 import uniform_native_shares


TOL=1e-4
DELTA=1e-4


def read(path):
    return Path(path).read_text(encoding="utf8")


def locked():
    models={}
    for s in (0,1):
        manifests=[]
        for arm in a.ARMS:
            m=a.make_model(arm,s)
            if arm!="frozen":
                root=Path(f"out/{arm}{s}")
                meta=json.loads(read(root/"manifest.json"))
                assert meta["sha"]==a.sha256_file(root/"e12.pt")
                assert meta["arm"]==arm and meta["seed"]==s
                assert meta["initial"]==a.sha256_tensors(m.state_dict())
                assert meta["frozen"]==a.sha256_file(Path("frozen.json"))
                assert len(meta["history"])==12 and sum(t["updates"] for t in meta["history"])==192
                manifests.append(meta)
                m.load_state_dict(torch.load(root/"e12.pt",weights_only=True))
            models[arm+str(s)]=m.eval()
        assert manifests[1]["initial"]==manifests[2]["initial"]
        for rows in zip(*(t["history"] for t in manifests),strict=True):
            assert all(r["order"]==rows[0]["order"] and r["task"]==rows[0]["task"] for r in rows)
    return models


def score(g,c,x):
    c.require_feasible(x)
    sol=solve_hazen_williams(c.to_native(x),g)
    user=g.node_mask & ~g.effective_res_mask()
    deficit=(g.effective_h_min()-sol["H"].amin(1)).relu().masked_fill(~user,0.)
    assert torch.isfinite(deficit).all() and torch.isfinite(sol["mean_diss_kw"]).all()
    return deficit,sol["mean_diss_kw"]


@torch.no_grad()
def release_probe(g,c,x):
    # Is there a safe single exchange from this donor to a high-value eligible receiver?
    initial,_=score(g,c,x)
    target=initial.argmax(1)
    with torch.enable_grad():
        z=x.detach().requires_grad_()
        H=solve_hazen_williams(c.to_native(z),g)["H"].amin(1)
        slope,=torch.autograd.grad(H.gather(1,target[:,None]).sum(),z)
    dest=slope.masked_fill((c.upper-x<DELTA)|~c.edge_mask,-torch.inf)
    first,second=dest.topk(2,dim=1).indices.unbind(1)
    row,src=((x-c.lower>=DELTA)&c.edge_mask).nonzero(as_tuple=True)
    dst=torch.where(first[row]==src,second[row],first[row])
    valid=torch.isfinite(dest[row,dst])
    row,src,dst=[v[valid] for v in (row,src,dst)]
    possible=torch.zeros_like(c.edge_mask)
    safe=possible.clone()
    possible[row,src]=True
    for chunk in torch.arange(len(row)).split(48):
        if not len(chunk):
            continue
        idx=row[chunk]
        trial=x[idx].clone()
        ar=torch.arange(len(idx))
        trial[ar,src[chunk]]-=DELTA
        trial[ar,dst[chunk]]+=DELTA
        graph=g.slice(idx)
        deficit,_=score(graph,a.ADAPTER.coordinates(graph),trial)
        ok=(deficit.amax(1)<initial[idx].amax(1)-1e-7)&~((deficit>TOL)&(initial[idx]<=TOL)).any(1)
        safe[idx,src[chunk]]=ok
    return possible,safe


@torch.no_grad()
def evaluate(model,arm,old,g,x0,x,critical,evidence):
    c=a.ADAPTER.coordinates(g)
    top=a.prepare_topology(g)
    h=None if old is None else a.prefix(model,old,x0,x,c,top)
    policy=model.bind_graph(g,top)
    init=x
    states=[init]
    actions=[]
    for j in range(15):
        with track_gga_calls() as trace:
            obs=a.fields(g,c,top,x)
            y,h,details=a.step(model,arm,policy,obs,top,h,c,x,init)
        assert trace.nominal_calls==1 and trace.other_calls==int(policy.reads_load_probe) and not trace.n1_calls
        rec={"move":a.tv(x,y)}
        held=torch.zeros_like(c.edge_mask)
        if details is not None:
            q,held,b,p,base=details
            rec.update(price=q.flatten(),interval=(p*c.edge_mask).sum(1)/c.edge_mask.sum(1),
                       lift=(b-base).amax(1),protected=held.sum(1))
            assert torch.equal(y[held],x[held])
            if evidence is not None and j in (5,14):
                deficit,_=score(g,c,x)
                can,witness=release_probe(g,c,x)
                eligible=held & can & (deficit.amax(1)>TOL)[:,None]
                rec.update(late_test=(eligible).sum(1),late_false=(eligible&witness).sum(1))
        if j==0 and evidence is not None:
            possible,safe=evidence
            refused=(y>=x-1e-10)
            rec.update(eligible=possible.sum(1),safe=safe.sum(1),testable=(possible&held).sum(1),
                       false_protection=(held&safe).sum(1),unused=(refused&safe).sum(1),
                       nonseller=(possible&refused).sum(1))
        actions.append(rec)
        x=y
        states.append(x)
    scores=[score(g,c,z) for z in states]
    path=torch.stack([v[0] for v in scores])
    orig=path[0]>TOL
    new=(path>TOL)&~orig.unsqueeze(0)
    raw=a.water_score(x,c,g,a.ADAPTER)
    torch.testing.assert_close(raw["nom_max_deficit"],path[-1].amax(1))
    torch.testing.assert_close(raw["nom_diss_kw"],scores[-1][1])
    rows=[]
    for i in range(len(x)):
        depth=path[:,i].amax(1)
        steps=[{k:v[i].item() for k,v in m.items()} for m in actions]
        stops=[j for j,m in enumerate(steps) if m["move"]<=1e-10]
        rows.append(dict(start=depth[0].item(),original=int(orig[i].sum()),
                         first=bool(depth[1]<=TOL),ok=bool(depth[-1]<=TOL),
                         any_ok=bool((depth[1:]<=TOL).any()),max_final=depth[-1].item(),
                         target=bool(((path[-1,i]<=TOL)|~orig[i]).all()),
                         new=bool(new[1:,i].any()),final_new=bool(new[-1,i].any()),
                         tight_lost=bool((new[1:,i]&critical[i]).any()),
                         stall=len(stops),unserved_stall=sum(bool(depth[j]>TOL) for j in stops),
                         unmet_steps=int((depth[:-1]>TOL).sum()),area=float(depth[1:].sum()),
                         diss=float(scores[-1][1][i]),obj=float(raw["nom_obj"][i]),
                         total_tv=sum(t["move"] for t in steps),net=float(a.tv(init,x)[i]),
                         path=depth.tolist(),actions=steps,final=x[i].tolist()))
    return rows


@torch.no_grad()
def run(shard):
    torch.set_num_threads(1)
    a.enable_strict_determinism(0)
    models=locked()
    hashes=lambda:{k:a.sha256_tensors(v.state_dict()) for k,v in models.items()}
    before=hashes()
    jobs=[(s,h,j) for s,n in (("val",16),("id",24),("ood",16),("fresh_id",24),("fresh_ood",16))
          for h in (0,1) for j in range(0,n,8)]
    split,head,j=jobs[shard]
    ids=torch.arange(j,j+8)
    result={}
    if split.startswith("fresh"):
        data=load_panels(Path("fresh.pt"),"cpu")[0]
        g=data[split.split("_")[1]][head].slice(ids)
        x=uniform_native_shares(a.ADAPTER.coordinates(g))
        cases={"nominal":(None,g,x,x,torch.zeros_like(g.node_mask))}
    else:
        block=a.blocks(split)[head]
        cases={mode:(*a.case(block,ids,mode),block["critical"][ids]) for mode in ("tight","wide")}
    for mode,(old,g,x0,x,critical) in cases.items():
        c=a.ADAPTER.coordinates(g)
        if old is not None:
            check,_=score(g,c,block["w"][ids])
            assert (check<=TOL).all()
        proof=release_probe(g,c,x) if mode=="tight" else None
        result[mode]={k:evaluate(m,k[:-1],old,g,x0,x,critical,proof) for k,m in models.items()}
    assert before==hashes()
    path=Path(f"eval/{shard}.json")
    path.write_text(json.dumps(dict(split=split,head=head,j=j,weights=before,result=result),allow_nan=False))
    print("verified",shard)


if __name__=="__main__":
    run(int(sys.argv[1]))
