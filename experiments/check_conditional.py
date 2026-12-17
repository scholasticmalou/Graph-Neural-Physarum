"""Pre-training fidelity and gradient gates for the conditional policy."""
from dataclasses import replace
import sys
import torch
from src.genfp_conditional import stimulus,correction
from train_conditional import make,optimizer,update,u,a,e,track_gga_calls,write_result,Path
from check_service_pair import check_route


def gate(device):
    a.enable_strict_determinism(3)
    check_route(device)
    def val(t):
        return torch.tensor(t,dtype=torch.double,device=device)
    margins=val([-.1,0,.01,.019,.02,.03]).requires_grad_()
    alpha=stimulus(margins)
    assert alpha.tolist()[:2]==[1,1] and not alpha[4:].any()
    assert torch.autograd.gradcheck(stimulus,(margins[2:4],))
    assert not torch.autograd.grad(alpha.sum(),margins)[0][[0,1,4,5]].any()
    base=val([3.,3-1e-7,3-1e-14,-3.,-3+1e-7,-3+1e-14,0.])[:,None].requires_grad_()
    v=val([-100.,-1.,-1e-7,0.,1e-7,1.,100.])[None,:].expand(7,7).contiguous().requires_grad_()
    y=base+correction(v,base)
    gv,gb=torch.autograd.grad(y.sum(),(v,base))
    assert gv.isfinite().all() and gb.isfinite().all() and (gv[:,3]==1).all() and y.abs().max()<=3.
    ids=torch.arange(4)
    batch=u.twins(a.blocks('train')[1],ids,ids,'wide',device)
    old,g,x0,x=batch
    top=a.prepare_topology(g)
    co=a.ADAPTER.coordinates(g)
    ref=u.c.base('w1',0,device).requires_grad_(False)
    def roll(model):
        with torch.no_grad(),track_gga_calls() as calls:
            path=u.run_pair(model,batch)[2]
        return torch.stack(path),calls.to_dict()
    baseline,calls=roll(ref)
    assert calls['total_calls']==41
    for arm in ('up','both'):
        m=make(arm,0,device)
        z,cnt=roll(m)
        assert cnt==calls and torch.equal(z,baseline)
    stamp=a.sha256_tensors(m.base.state_dict())
    bound=m.bind_graph(g,top)
    design=x.clone().requires_grad_()
    obs=a.fields(g,co,top,design)
    action,h=bound(obs,top,None,co,design,x0)
    act0,h0=ref.bind_graph(g,top)(obs,top,None,co,design,x0)
    assert torch.equal(action,act0) and torch.equal(h[...,:32],h0)
    assert not h[4:,:,32:].any()
    # Stress the actual frozen readout-to-material chain, including saturated bases.
    slope=torch.autograd.grad(act0.sum(),design,retain_graph=True)[0]
    torch.testing.assert_close(torch.autograd.grad(action.sum(),design,retain_graph=True)[0],slope)
    assert slope.isfinite().all() and slope.norm()>0
    offsets=act0-act0.detach()
    for boundary in base.flatten():
        b=offsets+boundary.detach()
        logits=torch.linspace(-1,1,b.numel(),device=device,dtype=b.dtype).reshape_as(b).requires_grad_()
        dv,dx=torch.autograd.grad((b+correction(logits,b)).sum(),(logits,design),retain_graph=True)
        assert dv.isfinite().all() and dx.isfinite().all()
    opt=optimizer(m)
    action.square().sum().backward()
    assert m.output.weight.grad.norm()>0
    update(m,opt)
    opt.zero_grad(set_to_none=True)
    tight=a.fields(g,co,top,x)
    loose=a.fields(old,co,top,x)
    logs=[]
    m.sink=logs.append
    first,h=bound(tight,top,None,co,x,x0)
    alt=m.bind_graph(old,top)
    post,h2=alt(loose,top,h,co,x,x0)
    assert torch.equal(first[4:],act0[4:]) and not h2[4:,:,32:].any()
    assert (h2[:4,0,-1]>0).all() and not logs[-1]['alpha'].any()
    clear=h.detach().clone()
    clear[...,32:]=0
    fresh,_=alt(loose,top,clear,co,x,x0)
    assert not torch.equal(post[:4],fresh[:4])
    (first.square().sum()+post.square().sum()).backward()
    for param in (m.retention.weight,m.project.weight,m.body.memory.weight_hh,m.paths.node,m.paths.edge,
                  m.global_service.net[-1].weight):
        assert param.grad.isfinite().all() and (param.grad.norm(dim=0)>0).all()
    assert all(p.grad is None for p in m.base.parameters())
    update(m,opt)
    opt.zero_grad(set_to_none=True)
    # With existing Adam momentum and nonzero biases a silent update must change nothing.
    def fingerprint():
        tensors=dict(m.state_dict())
        for name,p in m.named_parameters():
            for k,t in opt.state.get(p,{}).items():
                tensors[name+'.'+k]=t
        return a.sha256_tensors(tensors)
    prior=fingerprint()
    silent,hs=alt(loose,top,None,co,x,x0)
    assert not hs[...,32:].any()
    silent.sum().backward()
    assert not update(m,opt)['grads'] and prior==fingerprint()
    assert stamp==a.sha256_tensors(m.base.state_dict())
    # Reverse every pipe, permute nodes and edges, leave padded vertices masked.
    with torch.no_grad():
        nodes=torch.arange(g.num_nodes-1,-1,-1,device=device)
        pipes=torch.arange(g.num_edges-1,-1,-1,device=device)
        kw={k:getattr(g,k)[:,pipes] for k in ('lengths','roughness','edge_mask','non_bridge_mask')}
        for k in ('node_mask','res_mask','res_heads_node','h_min_node','elevations','coords'):
            if getattr(g,k) is not None:
                kw[k]=getattr(g,k)[:,nodes]
        other=replace(g,**kw,edge_index=nodes[g.edge_index.flip(1)[:,:,pipes]],
                      demands=g.demands[:,:,nodes],res_idx=nodes[g.res_idx])
        tc=a.prepare_topology(other)
        cc=a.ADAPTER.coordinates(other)
        xx=x[:,pipes]
        current=bound(tight,top,None,co,x,x0)[0]
        perm=m.bind_graph(other,tc)(a.fields(other,cc,tc,xx),tc,None,cc,xx,x0[:,pipes])[0]
        torch.testing.assert_close(perm,current[:,pipes],rtol=1e-6,atol=1e-8)
        assert not perm[~tc.edge_mask].any()
        for n in (1,8):
            one=old.slice(slice(0,n))
            topo=a.prepare_topology(one)
            chart=a.ADAPTER.coordinates(one)
            o=a.fields(one,chart,topo,x[:n])
            args=(o,topo,None,chart,x[:n],x0[:n])
            assert torch.equal(m.bind_graph(one,topo)(*args)[0],ref.bind_graph(one,topo)(*args)[0])
    result=dict(device=device,verified=True,count=calls,base=stamp,boundary_points=v.numel(),
                material_grad=float(slope.norm()),silent_state=prior)
    write_result(Path('gate_'+device+'.json'),result)
    print(result)


if __name__=='__main__':
    torch.set_num_threads(1)
    gate(sys.argv[1])
