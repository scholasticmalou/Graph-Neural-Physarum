"""Frozen W1 pressure footprint, receptive field and feasible material replays."""
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from genfp_water_d2 import ADAPTER, ROOT, load_graphs, solve_hazen_williams, tv
from run_genfp_water_d2 import fields, propose
from src.determinism import enable_strict_determinism, sha256_file, sha256_tensors
from src.physical_observables import prepare_topology
from train_genfp_water_w1_dual import archived_model


def solve(g,chart,x):
    return solve_hazen_williams(chart.to_native(x),g)


def levels(g,chart,x):
    return solve(g,chart,x)["H"].amin(1)


def target_masks(g,sol,i,k):
    nodes=g.node_mask.size(-1)
    u,v=g.edge_index[0].numpy()
    valid=g.edge_mask[0].numpy()
    head=sol["H"][0,k].detach().numpy()
    high=np.where(head[u]>head[v],u,v)
    low=np.where(high==u,v,u)
    active=valid & (np.abs(sol["Q"][0,k].detach().numpy())>1e-12)
    dist=np.full(nodes,nodes+1)
    dist[i]=0
    seen=np.zeros(nodes,bool)
    seen[i]=True
    user=sol["user_mask"][0].numpy()
    for _ in range(nodes):
        a,b=dist[u[valid]],dist[v[valid]]
        np.minimum.at(dist,u[valid],b+1)
        np.minimum.at(dist,v[valid],a+1)
        seen[high[active & user[low] & seen[low]]]=True
    hop=np.minimum(dist[u],dist[v])+1
    return torch.tensor(hop),torch.tensor(active & user[low] & seen[low])


def greedy(x,lo,hi,score,amount):
    delta=torch.zeros_like(x)
    for sign,slack in ((1,hi-x),(-1,x-lo)):
        ids=(sign*score).argsort(descending=True)
        room=slack[ids].clamp_min(0.)
        delta[ids]+=sign*torch.minimum(room,(amount-(room.cumsum(0)-room)).clamp_min(0))
    return delta


def replay(g,chart,x,states,node):
    xx=torch.cat(list(states.values()))
    batch=g.slice(torch.zeros(len(xx),dtype=torch.long))
    c=ADAPTER.coordinates(batch)
    c.require_feasible(xx,atol=1e-9)
    worst=levels(batch,c,xx)
    deficits=(g.effective_h_min()-worst).clamp_min(0)
    deficits[:,~(g.node_mask & ~g.effective_res_mask())[0]]=0.
    return {name:dict(level=float(worst[j,node]),maximum=float(deficits[j].max()),
                      count=int((deficits[j]>1e-4).sum()),move=float(tv(x,xx[j:j+1])))
            for j,name in enumerate(states)}


def inspect(g,chart,x,h,model,i):
    top=prepare_topology(g)
    policy=model.bind_graph(g,top)
    obs=fields(g,chart,top,x)
    action,_=policy(obs,top,h,chart,x,x)
    zero=obs.node.clone()
    zero[0,i,:2]=zero.new_tensor([0.,np.log(2)/(1+np.log(2))])
    ctrl,_=policy(replace(obs,node=zero),top,h,chart,x,x)
    y=propose(x,action,chart)
    y0=propose(x,ctrl,chart)
    d=y-x
    amount=float(tv(x,y))
    assert amount>1e-12
    with torch.enable_grad():
        z=x.detach().requires_grad_()
        sol=solve(g,chart,z)
        value,k=sol["H"][0,:,i].min(0)
        grad,=torch.autograd.grad(value,z)
    hop,up=target_masks(g,sol,i,int(k))
    valid=g.edge_mask[0]
    remote=valid & (hop>=3)
    assert torch.equal(action[0,remote],ctrl[0,remote])
    receive=valid & (chart.upper[0]-x[0]>1e-10)
    donors=valid & (x[0]-chart.lower[0]>1e-10)
    benefit=grad[0]-grad[0,donors].min()
    best=int(benefit.masked_fill(~receive,-torch.inf).argmax())
    best_up=receive & up & (grad[0]>0)
    delta=(action-ctrl).abs()[0]
    incoming=d[0].clamp_min(0)
    def stats(mask):
        good=mask & best_up
        return dict(edges=int(mask.sum()),uphill=int(good.sum()),signal=float(delta[mask].sum()),
                    max_signal=float(delta[mask].max()) if mask.any() else 0.,
                    fraction=float(incoming[mask].sum()/amount),
                    induced=float((y-y0)[0,mask].sum()),
                    positive_upstream=float(incoming[good].sum()/amount),
                    sensitivity=float(grad[0,good].sum()),
                    first_order=float((grad*d)[0,mask].sum()))
    states={"start":x,"raw":y,"muted":y0}
    for factor in (.0001,.125,.25,.5,1.5,2.):
        p=x+factor*d
        if (p>=chart.lower-1e-12).all() and (p<=chart.upper+1e-12).all():
            states[str(factor)]=p
    # Compare to the same amount, also at a small common TV where concentrating
    # the full action onto just a few pipes is less likely to cause a new deficit.
    for key,amt in (("full",amount),("small",min(.001,amount)),("tiny",min(1e-6,amount))):
        w=greedy(x[0],chart.lower[0],chart.upper[0],grad[0],amt)
        if abs(float(w.abs().sum())/2-amt)<1e-10:
            states[key+"_rank"]=x+w[None]
            states[key+"_model"]=x+(amt/amount)*d
    results=replay(g,chart,x,states,i)
    assert abs(results["start"]["level"]-float(value))<1e-6
    for name,r in results.items():
        r["gain"]=r["level"]-float(value)
        if name.endswith("_rank"):
            assert abs(r["move"]-results[name.replace("rank","model")]["move"])<1e-9
    return dict(target=i,scenario=int(k),tv=amount,hop=int(hop[best]),top=int(best),
                top_up=bool(up[best]),top_added=float(d[0,best]),top_score=float(benefit[best]),
                upper_room=(chart.upper[0]-x[0]).tolist(),
                best_fraction=float(incoming[best]/amount),first_order=float((grad*d).sum()),
                near=stats(valid & ~remote),far=stats(remote),path=results,
                edges=[dict(e=j,hop=int(hop[j]),up=bool(up[j]),gradient=float(grad[0,j]),
                            signal=float(delta[j]),dx=float(d[0,j]),induced=float((y-y0)[0,j]))
                       for j in valid.nonzero().flatten().tolist()])


def run(g,chart,x,model,steps):
    top=prepare_topology(g)
    policy=model.bind_graph(g,top)
    h=None
    path=[]
    initial=x
    for t in range(steps):
        cache=[]
        obs=fields(g,chart,top,x,sink=cache.append)
        head=cache[0]["H"].amin(1)
        path.append(float((g.effective_h_min()-head)[top.free].clamp_min(0).max()))
        action,h=policy(obs,top,h,chart,x,initial)
        x=propose(x,action,chart)
    path.append(float((g.effective_h_min()-levels(g,chart,x))[top.free].clamp_min(0).max()))
    return x,h,path


def synthetic(key,g,seed,model):
    chart=ADAPTER.coordinates(g)
    history=torch.tensor(json.loads((ROOT/"events"/f"{key}.json").read_text())["history"],dtype=torch.double)
    start,witness=history[:1],history[-1:]
    for x in (start,witness):
        chart.require_feasible(x)
    user=g.node_mask & ~g.effective_res_mask()
    H,W=levels(g,chart,start),levels(g,chart,witness)
    gain=W-H
    eligible=user & (gain>=3.)
    record={"key":key,"seed":seed}
    if eligible.any():
        target=int(H.masked_fill(~eligible,torch.inf).argmin())
        threshold=torch.where(user,torch.minimum(H,W)-3.,g.effective_h_min())
        threshold[0,target]=H[0,target]+3.
        anchor=int(threshold.masked_fill(~user,torch.inf).argmin())
        assert anchor!=target
        broad=torch.maximum(threshold,torch.minimum(H+torch.minimum(.8*gain,torch.full_like(H,2.)),W))
        broad=torch.where(user & (gain>.001),broad,threshold)
        broad[0,anchor]=threshold[0,anchor]
        record["coverage"]=float(((broad>H)&user).sum()/user.sum().double())
        for name,bound in (("local",threshold),("wide",broad)):
            assert (bound[user]<=W[user]+1e-10).all() and abs(float((bound-H)[user].max())-3.)<1e-9
            assert bound[user].min()==threshold[user].min()
            case=replace(g,h_min_node=bound)
            record[name]=run(case,chart,start,model,15)[2]
            if name=="local":
                record["early"]=inspect(case,chart,start,None,model,target)
    x,h,_=run(g,chart,start,model,5)
    H=levels(g,chart,x)
    threshold=g.effective_h_min()
    i=int((H-threshold).masked_fill(~user,torch.inf).argmin())
    adjusted=torch.where(user,torch.minimum(H-3.,threshold),threshold)
    adjusted[0,i]=H[0,i]+3.
    record["late"]=inspect(replace(g,h_min_node=adjusted),chart,x,h,model,i)
    if eligible.any():
        # Keep the early target, material and GRU fixed while changing the local signal.
        alt=torch.where(user,torch.minimum(H-3.,threshold),threshold)
        alt[0,target]=H[0,target]+3.
        record["matched"]=inspect(replace(g,h_min_node=alt),chart,x,h,model,target)
    return record


def hanoi(seed,model):
    from evaluate_genfp_water_a1 import real
    g,adapter,_=real("hanoi","cpu")
    chart=adapter.coordinates(g)
    prev=json.loads(Path("a1/out/hanoi.json").read_text())
    ref,=[r for r in prev["runs"] if r["method"]=="probe" and r["seed"]==seed]
    init=torch.tensor([ref["path"][0]["material"]],dtype=torch.float64)
    x,h,_=run(g,chart,init,model,5)
    torch.testing.assert_close(x,torch.tensor([ref["path"][5]["material"]],dtype=x.dtype),atol=1e-12,rtol=1e-11)
    loss=(g.effective_h_min()-levels(g,chart,x)).masked_fill(~g.node_mask | g.effective_res_mask(),0.)
    assert int((loss>1e-4).sum())==1
    result=inspect(g,chart,x,h,model,int(loss.argmax()))
    assert abs(result["path"]["raw"]["maximum"]-ref["path"][6]["nom_max_deficit"])<1e-6
    return result


@torch.no_grad()
def main(shard):
    torch.set_num_threads(1)
    enable_strict_determinism(0)
    models=[archived_model(Path("archived_w1"),"probe",s,"cpu",dual=False) for s in (0,1)]
    initial=[sha256_tensors(m.state_dict()) for m in models]
    if shard<0:
        records=[hanoi(s,m) for s,m in enumerate(models)]
    else:
        frozen=json.loads((ROOT/"frozen.json").read_text())
        assert sha256_file(ROOT/"graphs.pt")==frozen["hashes"]["graphs.pt"]
        records=[]
        for k,g in sorted(load_graphs().items())[shard::20]:
            assert sha256_file(ROOT/f"events/{k}.json")==frozen["hashes"][f"events/{k}.json"]
            for s,m in enumerate(models):
                records.append(synthetic(k,g,s,m))
    assert initial==[sha256_tensors(m.state_dict()) for m in models]
    Path(f"diag/paired{shard}.json").write_text(json.dumps(records,allow_nan=False))
    print("verified",shard,len(records))


if __name__=="__main__":
    main(int(sys.argv[1]))
