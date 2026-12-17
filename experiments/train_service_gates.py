"""Matched post-recovery training of a shared vs independent five-weight gate."""
from dataclasses import replace
from pathlib import Path
from multiprocessing import get_context
import math
import sys
import time

import torch

from audit_frozen_paths import State, setup
from train_conditional_helpers import a, e, u, make, digest, write_result
from src.genfp_conditional import service_gates
from src.hanoi_hydraulics import track_gga_calls

REF=Path('direct')
D=REF/'GENFP_DIRECT_SERVICE_2026-12-13.json'
assert digest(D)=='cf90dd825292557f7e7e6815f95b169734c7894e115fe7f38589f362a592e0d2'
INDEX=e.read(D)
assert INDEX['lock']==digest(REF/'locked.json')
ARMS=('shared','split')
STEPS=128


def start(s,arm,device='cpu'):
    model=make('direct',s,device)
    path=REF/f'out/direct{s}/e24.pt'
    assert digest(path)==INDEX['training'][f'direct{s}']['metadata']['weights']
    model.load_state_dict(torch.load(path,map_location=device,weights_only=True))
    model.requires_grad_(False).eval()
    if arm=='direct':
        return model
    assert arm in ARMS
    model.fit_gates_only(separate=arm=='split')
    names={k for k,p in model.named_parameters() if p.requires_grad}
    expected={'retention.weight','retention.bias'}
    if arm=='split':
        expected.update({'authority.weight','authority.bias'})
    assert names==expected
    return model


def frozen_stamp(m):
    return a.sha256_tensors({k:v for k,v in m.state_dict().items()
                             if not k.startswith(('retention.','authority.'))})


def score(st,sol):
    g=st.g
    gaps=(g.effective_h_min()-sol['H'].amin(1)).relu().masked_fill(~st.top.free,0.)
    return gaps.amax(1),sol['mean_diss_kw']


@torch.no_grad()
def first(m,old,g,x0,x):
    st=State(g)
    h=a.prefix(m,old,x0,x,st.co,st.top)
    assert not h[...,32:].any()
    bound=m.bind_graph(g,st.top)
    act,h1=bound(st.observe(x)[0],st.top,h,st.co,x,x)
    assert (h1[:,0,-1]==1).all()
    return a.propose(x,act,st.co),h1


@torch.no_grad()
def prepare(job):
    s,head,task=job
    model=start(s,'direct')
    data=a.blocks('train')[head]
    states=[]
    with track_gga_calls() as calls:
        for ids in torch.arange(64).split(16):
            states.append(first(model,*a.case(data,ids,task)))
    y,h=map(torch.cat,zip(*states))
    dest=Path(f'paired/{s}_{head}_{task}.pt')
    torch.save(dict(x=y,h=h),dest)
    return dict(path=str(dest),digest=digest(dest),calls=calls.to_dict())


def order(s):
    gen=torch.Generator().manual_seed(87103+s)
    for epoch in range(8):
        tasks=[(head,t,ids) for head in (0,1) for t in ('tight','wide')
               for ids in torch.randperm(64,generator=gen).split(16)]
        for i in torch.randperm(len(tasks),generator=gen).tolist():
            yield epoch+1,*tasks[i]


def rollout(m,g,y,h,nsteps=5):
    st=State(g)
    n=len(y)//2
    assert torch.equal(y[:n],y[n:]) and torch.equal(h[:n],h[n:])
    bound=m.bind_graph(g,st.top)
    logs=[]
    m.sink=logs.append
    z=y
    gaps,powers=[],[]
    try:
        for j in range(nsteps+1):
            if j<nsteps:
                obs,sol=st.observe(z)
            else:
                sol=st.solve(z)
            d,p=score(st,sol)
            gaps.append(d)
            powers.append(p)
            if j<nsteps:
                act,h=bound(obs,st.top,h,st.co,z,y)
                z=a.propose(z,act,st.co)
    finally:
        m.sink=None
    d=torch.stack(gaps,1)
    p=torch.stack(powers,1)
    assert torch.isfinite(d).all() and (p>0).all() and torch.isfinite(p).all()
    pressure=torch.log1p((d[:,1:]-e.TOL).relu()/.25)
    energy=(p[n:,1:]/p[n:,:1]).log()
    loss=torch.stack([pressure[:n].mean(),pressure[n:].mean(),energy.mean()])
    return loss,d,p,logs


def gradient(m,arm):
    parts={}
    for name,p in m.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and p.grad.isfinite().all(),name
            parts[name]=float(p.grad.norm())
        else:
            assert p.grad is None,name
    return parts


def train(arm,s):
    for key in ('cpu','cuda','paired'):
        assert e.read(Path(key+'.json'))['verified']
    a.enable_strict_determinism(3+100*s)
    m=start(s,arm)
    params=[p for p in m.parameters() if p.requires_grad]
    npar=sum(p.numel() for p in params)
    assert npar==(5 if arm=='shared' else 10)
    stamp=frozen_stamp(m)
    root=Path('out',arm+str(s))
    root.mkdir()
    torch.save(m.state_dict(),root/'e0.pt')
    opt=torch.optim.Adam(params,lr=.05)
    data=a.blocks('train')
    pairs={}
    for item in e.read(Path('paired.json'))['items']:
        f=Path(item['path'])
        assert digest(f)==item['digest']
        if f.name.startswith(str(s)+'_'):
            pairs[f.name]=torch.load(f,weights_only=True)
    t0=time.monotonic()
    logs=[]
    with track_gga_calls() as calls:
        for j,(epoch,head,task,ids) in enumerate(order(s)):
            lr=.005+.045*(1+math.cos(math.pi*j/(STEPS-1)))/2
            opt.param_groups[0]['lr']=lr
            opt.zero_grad(set_to_none=True)
            g=u.twins(data[head],ids,ids,task)[1]
            pair=pairs[f'{s}_{head}_{task}.pt']
            y,h=[pair[k][ids].repeat((2,)+(1,)*(pair[k].ndim-1)) for k in ('x','h')]
            loss,d,p,events=rollout(m,g,y,h)
            loss.sum().backward()
            grad=gradient(m,arm)
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            if any(grad.values()):
                opt.step()
            record=dict(epoch=epoch,ids=ids.tolist(),head=head,task=task,lr=lr,loss=loss.tolist(),
                        gradients=grad,first=int((d[:16,0]<=e.TOL).sum()),
                        lost=int(((d[:16,0]<=e.TOL)&(d[:16,1]>e.TOL)).sum()))
            for key in ('rho','gate','l','q'):
                record[key]=events[0][key].reshape(2,-1).mean(1).tolist()
            logs.append(record)
            if not (j+1)%16:
                assert frozen_stamp(m)==stamp
                write_result(root/'history.json',logs)
                print(arm,s,epoch,j+1,round(time.monotonic()-t0,1),flush=True)
    assert len(logs)==STEPS
    assert calls.nominal_calls==6*STEPS and calls.other_calls==5*STEPS//2 and calls.n1_calls==0
    torch.save(m.state_dict(),root/'e8.pt')
    write_result(root/'manifest.json',dict(arm=arm,seed=s,parameters=npar,frozen=stamp,
        weights=digest(root/'e8.pt'),initial=digest(root/'e0.pt'),log=digest(root/'history.json'),
        updates=len(logs),calls=calls.to_dict(),seconds=time.monotonic()-t0,
        gates={k:v.tolist() for k,v in m.named_parameters() if v.requires_grad}))

def gate(device):
    a.enable_strict_determinism(3)
    def arr(v):
        return torch.tensor(v,dtype=torch.double,device=device)
    alpha=arr([0.,1.,0.,1.,.25,0.,1.])
    last=arr([0.,0.,1.,.43,.43,.43,1.])
    rho=arr([.35]*7)
    q=arr([.95]*7)
    l,g=service_gates(alpha,last,rho,q)
    assert g[0]==l[0]==0 and (g[alpha==1]==1).all() and (l[alpha==1]==1).all()
    assert torch.equal(service_gates(alpha,last,rho,rho)[1],l)
    assert (g>=alpha).all() and (g<=alpha+(1-alpha)*last).all()
    assert l[2]!=g[2] and l[4]!=g[4]
    ref=start(0,'direct',device)
    ids=torch.arange(8)
    old,graph,x0,x=u.twins(a.blocks('train')[1],ids,ids,'tight',device)
    old1,g1,b1,z1=a.case(a.blocks('train')[1],ids,'tight')
    y,h=first(ref,*(obj.to(device) for obj in (old1,g1,b1,z1)))
    y,h=y.repeat(2,1),h.repeat(2,1,1)
    target=rollout(ref,graph,y,h)
    checks={}
    for arm in ARMS:
        m=start(0,arm,device)
        stamp=frozen_stamp(m)
        with track_gga_calls() as calls:
            term,d,p,events=rollout(m,graph,y,h)
        assert calls.total_calls==11
        assert all(torch.equal(v,w) for v,w in zip((term,d,p),target[:3]))
        assert all(torch.equal(v['gate'],w['l']) for v,w in zip(events,target[3]))
        assert torch.equal(events[0]['last'],torch.ones_like(events[0]['last']))
        if arm=='split':
            # Retention can affect T3 onwards, not this first post-switch T2 action.
            s,qg=torch.autograd.grad(p[:,1].sum(),(m.retention.weight,m.authority.weight),
                                    allow_unused=True,retain_graph=True)
            assert (s is None or not s.any()) and qg.norm()>0
        term.sum().backward()
        checks[arm]=gradient(m,arm)
        assert all(v>0 for v in checks[arm].values())
        opt=torch.optim.Adam([v for v in m.parameters() if v.requires_grad],lr=.05)
        opt.step()
        assert frozen_stamp(m)==stamp
        with torch.no_grad():
            if arm=='split':
                m.authority.bias.add_(1.)
            y2,h2=first(m,*(obj.to(device) for obj in (old1,g1,b1,z1)))
            assert torch.equal(y2,y[:8]) and torch.equal(h2,h[:8])
            after=rollout(m,graph,y,h)[-1]
            assert any(not torch.equal(v['gate'],v['l']) for v in after)==(arm=='split')
            for v in after:
                assert (v['gate'][v['alpha']==1]==1).all()
    write_result(Path(device+'.json'),dict(verified=True,device=device,grads=checks))
    print('passed',device,checks)


if __name__=='__main__':
    setup()
    cmd=sys.argv[1]
    if cmd=='prepare':
        jobs=[(s,h,t) for s in (0,1) for h in (0,1) for t in ('tight','wide')]
        with get_context('fork').Pool(8) as pool:
            items=pool.map(prepare,jobs)
        write_result(Path('paired.json'),dict(verified=True,items=items))
    elif cmd=='gate':
        gate(sys.argv[2])
    elif cmd=='train':
        train(sys.argv[2],int(sys.argv[3]))
