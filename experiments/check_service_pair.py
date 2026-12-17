"""Differentiability, boundary handling and exact hydraulic replay gates."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from train_service_pair import a, u, ARMS, model, track_gga_calls
from src.genfp_service_paths import route, signals
from audit_reverse_service import trace_flow


def check_route(device):
    edges = torch.tensor([[[0,4,1,2,1,0,3,0],[1,1,2,3,3,1,2,5]]],device=device)
    h = torch.tensor([[[9.,6.,4.,3.,8.,0.],[8.,6.,3.,4.,9.,0.]]],device=device,dtype=torch.double)
    q = h.new_tensor([[[.8,.1,.2,.15,.7,.1,0.,0.],[.5,.3,.4,-.1,.4,.2,0.,0.]]])
    users = torch.tensor([[0,1,1,1,0,0]],device=device,dtype=torch.bool)
    valid = torch.tensor([[1]*7+[0]],device=device,dtype=torch.bool)
    d = h.new_tensor([[[0.,.2,.3,.6,0.,0.],[0.,.1,.5,.7,0.,0.]]])
    for downstream in (False,True):
        def send(x,y):
            return route(x,y,h,edges,valid,users,downstream=downstream)
        sign = -1 if downstream else 1
        val = send(d,q)
        for j in range(2):
            inputs = (edges,users,sign*h[:,j],sign*q[:,j],valid)
            K = trace_flow(*(x[0].cpu().numpy() for x in inputs))[0]
            np.testing.assert_allclose(val[0,j].cpu(),K@d[0,j].cpu().numpy(),atol=1e-12)
        assert not val[...,6:].any()
        z = route(d,-q,h,edges.flip(1),valid,users,downstream=downstream)
        torch.testing.assert_close(z,val,rtol=0,atol=0)
        p = torch.tensor([4,0,5,3,1,2],device=device)
        k = torch.tensor([2,1,0,5,7,3,4,6],device=device)
        z = route(d[...,p],q[...,k],h[...,p],p.argsort()[edges[:,:,k]],valid[:,k],users[:,p],downstream=downstream)
        torch.testing.assert_close(z,val[...,k])
        inputs = (d.clone().requires_grad_(),q[...,:6].clone().requires_grad_())
        assert torch.autograd.gradcheck(lambda x,y:send(x,torch.cat((y,q[...,6:]),-1)),inputs)
        assert not send(d,q*0).any() and not send(d*0,q).any() and not send(d,-q).any()
        assert not route(d,q,h*0,edges,valid,users,downstream=downstream).any()


def check(device):
    a.enable_strict_determinism(3)
    check_route(device)
    ids = torch.arange(3)
    batch = u.twins(a.blocks('train')[1],ids,ids,'wide',device)
    old,g,x0,x = batch
    c,top = a.ADAPTER.coordinates(g),a.prepare_topology(g)
    obs = a.fields(g,c,top,x)
    H,Q,margin = obs.service_state
    local,pipes = signals((H,Q,margin*0+.02),top,'both')
    assert not local.any() and not pipes.any()
    local,pipes = signals(obs.service_state,top,'both')
    torch.testing.assert_close(local[...,0].masked_fill(~top.free,0.),local[...,0])
    assert not pipes.masked_select(~top.edge_mask[...,None]).any()
    # On actual cases compare the whole aggregated field with the offline path kernel.
    for i in range(3):
        src = (.02-margin[i]).relu()*top.free[i]
        src = src/torch.hypot(src,src.new_full((),.02))
        for channel,sign in enumerate((1,-1)):
            expected=[]
            for h,q,v in zip(H[i],Q[i],src,strict=True):
                args = (top.edge_index[i],top.free[i],sign*h,sign*q,top.edge_mask[i])
                expected.append(trace_flow(*(z.cpu().numpy() for z in args))[0]@v.cpu().numpy())
            z=np.max(expected,axis=0)
            np.testing.assert_allclose(pipes[i,:,channel].cpu(),z/(1+z),atol=1e-12)
    @torch.no_grad()
    def rollout(m):
        with track_gga_calls() as n:
            path=u.run_pair(m,batch)[-1]
        act,h=m.bind_graph(g,top)(obs,top,None,c,x,x0)
        return [act,h,*path],n.to_dict()
    ref,count = rollout(u.c.base('margin',0,device))
    stamp=None
    for arm in ARMS:
        m=model(arm,0,0,device)
        now=a.sha256_tensors(m.state_dict())
        assert stamp is None or stamp==now
        stamp=now
        actual,n=rollout(m)
        assert count==n and all(torch.equal(t,r) for t,r in zip(actual,ref,strict=True))
    levels,y,_=u.run_pair(m,batch)
    (levels.mean()+y.log().mean()).backward()
    grads=torch.cat([p.grad for p in m.service_paths.parameters()],1).norm(dim=0)
    assert grads.isfinite().all() and (grads>0).all()
    data=dict(device=device,verified=True,gradients=grads.tolist(),calls=count,start=stamp)
    Path(f'gate_{device}.json').write_text(json.dumps(data))
    print(data)


if __name__=='__main__':
    torch.set_num_threads(1)
    check(sys.argv[1])
