"""Pre-training checks for the single direct-readout UD arm."""
from pathlib import Path
import sys
import torch

from train_conditional import a, e, u, make, optimizer, update, track_gga_calls, write_result
from check_service_pair import check_route
from src.genfp_conditional import stimulus


def gate(device):
    a.enable_strict_determinism(3)
    check_route(device)
    m = make('direct', 0, device)
    opt = optimizer(m)
    assert sum(p.numel() for p in opt.param_groups[1]['params'])==757
    assert {id(p) for p in m.output.parameters()} <= {id(p) for p in opt.param_groups[0]['params']}
    assert sum(p.numel() for p in m.parameters() if p.requires_grad)==24246
    ref = u.c.base('margin',0,device).requires_grad_(False)
    ids = torch.arange(4)
    batch = u.twins(a.blocks('train')[1],ids,ids,'wide',device)
    old,g,x0,x = batch
    top,co = a.prepare_topology(g),a.ADAPTER.coordinates(g)
    base_stamp=a.sha256_tensors(m.base.state_dict())
    with torch.no_grad(), track_gga_calls() as calls:
        initial=u.run_pair(m,batch)[2]
    assert calls.total_calls==41 and all(z.isfinite().all() for z in initial)
    prefix = a.prefix(m,old,x0,x,co,top)
    assert not prefix[...,32:].any()
    now,relaxed=m.bind_graph(g,top),m.bind_graph(old,top)
    z=x.clone().requires_grad_()
    t=a.fields(g,co,top,z)
    l=a.fields(old,co,top,z)
    hlogs=[]
    m.sink=hlogs.append
    first,h=now(t,top,prefix,co,z,x)
    cold,hc=ref.bind_graph(g,top)(t,top,None,co,z,x)
    assert torch.equal(first[:4],cold[:4]) and torch.equal(h[:4,:,32:64],hc[:4])
    post,h2=relaxed(l,top,h,co,z,x)
    again,h3=now(t,top,h2,co,z,x)
    assert torch.equal(hlogs[0]['l'][:4],z.new_ones(4))
    assert (hlogs[1]['l'][:4]==.5).all() and not hlogs[1]['alpha'].any()
    assert (hlogs[2]['l'][:4]==1).all() and not h3[4:,:,32:].any()
    proj=(3*m.output(h2[:4,:,32:64]/.5).squeeze(-1).tanh()).masked_fill(~top.edge_mask[:4],0)
    torch.testing.assert_close(post[:4],.5*(proj+hlogs[1]['base'][:4]),atol=1e-12,rtol=0)
    for value in (first,post,again):
        assert not value[~top.edge_mask].any() and value.abs().max()<=3
    # The scalar memory equals a sum of surviving pulses, including a partial reactivation.
    stim=stimulus(z.new_tensor([.04,.01,.025,.03,.015,-.01,.08]))
    retained=z.new_zeros(())
    for j,s in enumerate(stim):
        retained=s+(1-s)*.5*retained
        terms=sum(stim[i]*((1-stim[i+1:j+1])*.5).prod() for i in range(j+1))
        torch.testing.assert_close(retained,terms,atol=1e-14,rtol=0)
    loss=first.square().sum()+post.square().sum()+again.square().sum()
    loss.backward()
    assert torch.isfinite(z.grad).all() and z.grad.norm()>0
    for p in (m.output.weight,m.output.bias,m.project.weight,m.retention.weight,
              m.body.memory.weight_hh,m.paths.edge,m.paths.node,m.global_service.net[-1].weight):
        assert torch.isfinite(p.grad).all() and (p.grad.reshape(p.shape[0],-1).norm(dim=0)>0).all()
    assert all(p.grad is None for p in m.base.parameters())
    update(m,opt)
    opt.zero_grad(set_to_none=True)
    assert a.sha256_tensors(m.base.state_dict())==base_stamp
    def snapshot():
        params=dict(m.state_dict())
        for name,p in m.named_parameters():
            for k,v in opt.state.get(p,{}).items():
                params[name+'.'+k]=v
        return a.sha256_tensors(params)
    before=snapshot()
    l=a.fields(old,co,top,x)
    silent,hs=relaxed(l,top,None,co,x,x)
    control,hb=m.base.bind_graph(old,top)(l,top,None,co,x,x)
    assert torch.equal(silent,control) and torch.equal(hs[...,:32],hb) and not hs[...,32:].any()
    silent.sum().backward()
    assert not update(m,opt)['grads'] and snapshot()==before
    out=dict(verified=True,device=device,base=base_stamp,calls=calls.to_dict(),
             material_grad=float(z.grad.norm()),silent=before)
    print(out)
    write_result(Path('gate_'+device+'.json'),out)


@torch.no_grad()
def verify_initial(job):
    s,task,head=job
    m=make('direct',s)
    ref=u.c.base('margin',s)
    block=a.blocks('train')[head]
    for ids in torch.arange(64).split(8):
        old,g,x0,x=u.twins(block,ids,ids,task)
        top,co=a.prepare_topology(g),a.ADAPTER.coordinates(g)
        h=a.prefix(m,old,x0,x,co,top)
        assert not h[...,32:].any()
        obs=a.fields(g,co,top,x)
        y,hy=m.bind_graph(g,top)(obs,top,h,co,x,x)
        b,hb=m.base.bind_graph(g,top)(obs,top,h[...,:32].contiguous(),co,x,x)
        z,hz=ref.bind_graph(g,top)(obs,top,None,co,x,x)
        assert (hy[:8,:,-1]==1).all() and not hy[8:,:,32:].any()
        assert torch.equal(y[:8],z[:8]) and torch.equal(hy[:8,:,32:64],hz[:8])
        assert torch.equal(y[8:],b[8:]) and torch.equal(hy[...,:32],hb)
    return dict(seed=s,task=task,head=head,cold=64,silent=64)


if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1]=='initial':
        from multiprocessing import get_context
        a.enable_strict_determinism(3)
        jobs=[(s,t,h) for s in (0,1) for t in ('tight','wide') for h in (0,1)]
        with get_context('fork').Pool(8) as pool:
            rows=pool.map(verify_initial,jobs)
        write_result(Path('coverage.json'),dict(verified=True,rows=rows))
        print(rows)
    else:
        gate(sys.argv[1])
