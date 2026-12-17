"""Isolate the nonlocal threshold channel, excluding boundary-clamped edges."""
from dataclasses import replace
import json
from pathlib import Path
import sys

import torch

from train_global_service import model,u
from src.genfp_global_service import service_features

a,t,e=u.a,u.t,u.e


@torch.no_grad()
def remote(m,g,*,silent=False,impact=False):
    top=a.prepare_topology(g)
    co=a.ADAPTER.coordinates(g)
    x=t.uniform_native_shares(co)
    obs=a.fields(g,co,top,x)
    margin=obs.service_margin.masked_fill(~top.free,torch.inf)
    target=margin.argmin(1)
    selected=torch.zeros_like(top.free).scatter_(1,target[:,None],True)
    low=g.effective_h_min().masked_fill(~top.free,torch.inf).amin(1)
    scale=(g.effective_res_heads().masked_fill(~top.fixed,-torch.inf).amax(1)-low).abs()
    new=g.effective_h_min()+selected*(margin.amin(1)*scale+1.)[:,None]
    other=replace(g,h_min_node=new)
    assert torch.equal(new.masked_fill(~top.free,torch.inf).amin(1),low)
    changed=a.fields(other,co,top,x)
    torch.testing.assert_close(changed.service_margin[selected],-1./scale)
    torch.testing.assert_close(obs.edge,changed.edge,rtol=0,atol=0)
    assert torch.equal(obs.node[~selected],changed.node[~selected])
    reached=selected
    left,right=top.edge_index.unbind(1)
    for _ in range(2):
        around=(reached.gather(1,left)|reached.gather(1,right)) & top.edge_mask
        new_nodes=torch.zeros_like(reached,dtype=torch.long)
        for ix in (left,right):
            new_nodes.scatter_add_(1,ix,around.long())
        reached=reached|(new_nodes>0)
    far=top.edge_mask & ~reached.gather(1,left) & ~reached.gather(1,right)
    all_far=far
    handle=None
    if silent:
        handle=m.global_service.register_forward_hook(lambda mod,inputs,y:torch.zeros_like(y))
    try:
        act=[m.bind_graph(graph,top)(ob,top,None,co,x,x)[0] for graph,ob in ((g,obs),(other,changed))]
    finally:
        if handle is not None:
            handle.remove()
    y,z=[a.propose(x,v,co) for v in act]
    for p in (y,z):
        far &= (p>co.lower+1e-10)&(p<co.upper-1e-10)
    diff=act[1]-act[0]
    records=[]
    for j in range(len(x)):
        idx=far[j].nonzero().flatten()
        if len(idx)<2:
            records.append(None)
            continue
        v=diff[j,idx]
        i,k=idx[v.argmax()],idx[v.argmin()]
        if i==k:
            i,k=idx[:2]
        delta=diff[j,i]-diff[j,k]
        observed=((z[j,i]/z[j,k])/(y[j,i]/y[j,k])).log()
        torch.testing.assert_close(observed,delta,atol=1e-9,rtol=1e-8)
        records.append(dict(node=int(target[j]),free_far=len(idx),i=int(i),k=int(k),
                            log_ratio=float(delta),observed=float(observed),rms=float(v.std(unbiased=False))))
    if impact:
        # Offline only: roll back remote scores, or just undo their relative allocation at fixed mass.
        revert=a.propose(x,torch.where(all_far,act[0],act[1]),co)
        scale=(z*far).sum(1,keepdim=True)/(y*far).sum(1,keepdim=True).clamp_min(1e-30)
        fixed=torch.where(far,y*scale,z)
        valid=((fixed>=co.lower)&(fixed<=co.upper)|~far).all(1)
        fixed=torch.where(valid[:,None],fixed,z)
        torch.testing.assert_close(fixed.sum(1),z.sum(1))
        def head(shares):
            co.require_feasible(shares)
            return u.solve_hazen_williams(co.to_native(shares),other)["H"].amin(1)[selected]
        full=head(z)
        raw=full-head(revert)
        relative=full-head(fixed)
        for j,r in enumerate(records):
            if r:
                r.update(impact_m=float(raw[j]),fixed_mass_m=float(relative[j]) if valid[j] else None)
    return records


def gate(device):
    a.enable_strict_determinism(3)
    z=torch.tensor([[-.02,.02,.3,10.]],device=device,dtype=torch.double,requires_grad=True)
    valid=torch.tensor([[True,True,True,False]],device=device)
    expected=torch.tensor([[-.02/(1+.02**2)**.5,-.5**.5,.5**.5,(1+1/(1+torch.exp(torch.tensor(15.)).item()))/3]],
                          dtype=z.dtype,device=device)
    f=service_features(z,valid)
    torch.testing.assert_close(f,expected)
    torch.testing.assert_close(f,service_features(z.flip(1).repeat(1,3),valid.flip(1).repeat(1,3)))
    assert torch.autograd.gradcheck(lambda x:service_features(x,valid),(z,))
    m=model("global",0,0,device)
    assert sum(p.numel() for p in m.global_service.parameters())==624
    b=model("pair",0,0,device)
    block=a.blocks("train")[1]
    ids=torch.arange(3)
    batch=u.twins(block,ids,ids,"wide",device)
    with torch.no_grad():
        def run(policy):
            with e.track_gga_calls() as calls:
                levels,obj,path=u.run_pair(policy,batch)
            return path,(calls.nominal_calls,calls.other_calls,calls.n1_calls)
        x,count=run(b)
        y,count2=run(m)
        assert count==count2 and all(torch.equal(v,w) for v,w in zip(x,y,strict=True))
    graph=u.c.normal("train")[1].slice(torch.arange(8)).to(device)
    first=remote(m,graph)
    assert any(first) and all(r["log_ratio"]==0 for r in first if r)
    opt=torch.optim.AdamW(m.global_service.parameters(),lr=.0025)
    for step in range(2):
        opt.zero_grad(set_to_none=True)
        _,obj,_=u.run_pair(m,batch)
        obj.log().mean().backward()
        assert m.global_service.net[-1].weight.grad.norm()>0
        if step:
            assert m.global_service.net[0].weight.grad.norm()>0
        opt.step()
    after=remote(m,graph)
    peaks=[r["log_ratio"] for r in after if r]
    assert max(peaks)>1e-9 and all(r["log_ratio"]==0 for r in remote(m,graph,silent=True) if r)
    rec=dict(device=device,verified=True,calls=count,initial=first,smoke=after)
    Path(f"gate_{device}.json").write_text(json.dumps(rec))
    print(device,count,max(peaks))


if __name__=="__main__":
    torch.set_num_threads(1)
    if sys.argv[1]=="gate":
        gate(sys.argv[2])
    else:
        a.enable_strict_determinism(0)
        for s in (0,1):
            for arm in ("pair","global","silent"):
                m=model("pair" if arm=="pair" else "global",s,12)
                for h,g in enumerate(u.c.normal("validation")):
                    r=remote(m,g,silent=arm=="silent",impact=arm=="global")
                    Path(f"remote/{arm}{s}_{h}.json").write_text(json.dumps(r))
                    print(s,arm,h,len([x for x in r if x]),max(x["log_ratio"] for x in r if x))
