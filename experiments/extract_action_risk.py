"""Freeze actual pre-decision features before V labels a W1 proposal."""
from multiprocessing import get_context
from pathlib import Path
import sys
import time

import numpy as np
import torch

from audit_warning_recovery import (State, gap, a, digest, e, LOCK, model, setup,
                                    TOL, track_gga_calls, write_result)
from freeze_action_risk import ROOT, TITLE, SELECT, SPECS, load_batch
from src.genfp_global_service import service_features
from src.genfp_service_paths import signals
from src.hanoi_hydraulics import HW_KAPPA

FOLDER=ROOT/'features'
SEAL=digest(ROOT/'graphs.json')
assert SEAL=='47d8a10fcb4d43e7eea394b990434ce287f7b2eba16954e53c745015d8ac17aa'
PLAN=e.read(ROOT/'graphs.json')
assert PLAN['lock']==LOCK and PLAN['protocol']==digest(ROOT/(TITLE+'.md'))
assert PLAN['generator']==digest(ROOT/'freeze_action_risk.py')
JOBS=[(i,j) for i,(_,spec) in SPECS.items() for j in range(0,spec[0],8)]


def pool(z,valid):
    """Mean, minimum, maximum of continuous edge-scenario interactions."""
    z=z.flatten(1,2)
    ok=valid.flatten(1,2)[...,None]
    return torch.cat((z.masked_fill(~ok,0.).sum(1)/ok.sum(1),
                      z.masked_fill(~ok,torch.inf).amin(1),
                      z.masked_fill(~ok,-torch.inf).amax(1)),1)


def features(summary,flow,dh,margin,ends,valid,free,x,proposal,exponent,prior):
    # x and proposal are feasible material shares, not logits. No candidate state.
    delta=proposal-x
    log_ratio=(proposal.masked_fill(~valid,1.)/x.masked_fill(~valid,1.)).log()
    cut=-log_ratio[:,None].expand_as(flow)
    amount=-delta[:,None].expand_as(flow)
    mask=valid[:,None].expand_as(flow)
    u,v=(z[:,None].expand_as(flow) for z in ends.unbind(1))
    upstream,downstream=torch.where(flow>0,u,v),torch.where(flow>0,v,u)
    mu=margin.gather(2,upstream)
    mv=margin.gather(2,downstream)
    # Storage direction is arbitrary. Ignore zero-flow ties for directed effects.
    live=mask & (flow!=0)
    user=free[:,None].expand_as(margin).gather(2,downstream) & live
    q=flow.abs().masked_fill(~mask,0.)
    q=q/q.sum(2,keepdim=True).clamp_min(1e-14)
    incoming=torch.zeros_like(margin).scatter_add_(2,downstream,q)
    share=q/incoming.gather(2,downstream).clamp_min(1e-14)
    leak=dh.abs()*torch.expm1(cut*(HW_KAPPA/exponent))
    leak=leak.masked_fill(~live,0.)
    pressure=mv.hypot(torch.full_like(mv,.02))
    upstream_scale=mu.hypot(torch.full_like(mu,.02))
    rel=leak/pressure
    bundle=torch.stack((amount,cut,amount*q,cut*q,cut*dh.abs(),amount*dh.abs(),
                        cut*share,leak,leak*q,leak*share,
                        (cut/pressure)*user,rel*user,rel*share*user,
                        (amount/pressure)*user,leak/upstream_scale,
                        cut*(mv-mu)*live,((mv-leak)*user), (cut*mv)*live),-1)
    # Local approximation at receiving nodes. Never solve or update the flow here.
    weighted=torch.zeros_like(margin).scatter_add_(2,downstream,share*leak)
    available=free[:,None].expand_as(margin)
    low=(margin-weighted).masked_fill(~available,torch.inf).flatten(1).amin(1)
    total=delta.abs().sum(1)/2
    local=torch.cat((pool(bundle,mask),low[:,None],total[:,None]),1)
    signed=prior*delta[...,None]
    memory=torch.cat((signed.sum(1),
                      signed.masked_fill(~valid[...,None],-torch.inf).amax(1),
                      signed.masked_fill(~valid[...,None],torch.inf).amin(1),
                      (prior*(-delta).relu()[...,None]).sum(1)),1)
    return torch.cat((summary,local,memory),1)


def observe_features(st,obs,x,proposal,hidden,verify=False):
    g=st.g
    mask=st.top.edge_mask
    H,flow,margin=obs.service_state
    _,dh=obs.hydraulic_pair
    hi=g.effective_res_heads().masked_fill(~st.top.fixed,-torch.inf).amax(1)
    lo=g.effective_h_min().masked_fill(~st.top.free,torch.inf).amin(1)
    scale=(hi-lo).abs().clamp_min(1e-6)
    dh=dh/scale[:,None,None]
    summary=service_features(obs.service_margin,st.top.free)
    past=(x.new_zeros((*x.shape,32)) if hidden is None else hidden[...,32:64])
    m=obs.service_margin.masked_fill(~st.top.free,torch.inf).amin(1)
    ends=st.top.edge_index
    z=features(summary,flow,dh,margin,ends,mask,st.top.free,x,proposal,st.co.exponent,past)
    assert z.shape==(len(x),188) and z.isfinite().all()
    if verify:
        ud,paths=signals(obs.service_state,st.top,'both')
        assert not ud[m>=.02].any() and not paths[m>=.02].any()
        rev=features(summary,-flow,-dh,margin,ends.flip(1),mask,st.top.free,x,proposal,st.co.exponent,past)
        torch.testing.assert_close(z,rev,rtol=1e-10,atol=1e-12)
        idx=torch.arange(x.shape[1]-1,-1,-1)
        perm=features(summary,flow[:,:,idx],dh[:,:,idx],margin,ends[:,:,idx],mask[:,idx],
                      st.top.free,x[:,idx],proposal[:,idx],st.co.exponent,past[:,idx])
        torch.testing.assert_close(z,perm,rtol=1e-10,atol=1e-12)
        assert torch.equal(z[:,:4],summary)
        if hidden is None:
            assert not z[:,60:].any()
        else:
            assert past.size(2)==32
            null=features(summary,flow,dh,margin,ends,mask,st.top.free,x,proposal,
                          st.co.exponent,torch.zeros_like(past))
            assert torch.equal(z[:,:60],null[:,:60]) and not null[:,60:].any()
    return z.float().clone(),m.clone(),past.norm(dim=2).amax(1)


@torch.no_grad()
def rollout(g,x0,keys,s,verify=False):
    st=State(g)
    m=model('shared',s)
    policy=m.bind_graph(g,st.top)
    x,h=x0,None
    history=[]
    for t in range(15):
        obs,sol=st.observe(x)
        events=[]
        m.sink=events.append
        try:
            act,next_h=policy(obs,st.top,h,st.co,x,x0)
        finally:
            m.sink=None
        log,=events
        proposal=a.propose(x,log['base'],st.co)
        with track_gga_calls() as counter:
            z,minimum,past=observe_features(st,obs,x,proposal,h,verify)
        assert counter.total_calls==0 and torch.equal(minimum,log['m'])
        if t==0:
            levels=x.new_tensor([k[1] for k in keys])
            torch.testing.assert_close(minimum,levels,rtol=0,atol=1e-12)
        # The target evaluation begins only once all three nested feature arrays exist.
        sol_B=st.solve(proposal)
        d,_=gap(st,sol_B)
        depth=d.amax(1)
        use=(minimum>0)&(depth<=TOL)
        history.append((z,minimum,past,depth))
        x=torch.where(use[:,None],proposal,a.propose(x,act,st.co))
        h=next_h
    return {k:torch.stack(seq,1).numpy() for k,seq in
            zip(('X','m','past','depth'),zip(*history),strict=True)}

def extract(job,verify=False):
    i,j=job
    dest=FOLDER/f'{i}_{j}.npz'
    if dest.exists() and not verify:
        with np.load(dest) as cache:
            assert str(cache['code'])==digest(Path(__file__)) and str(cache['seal'])==SEAL
        return
    tic=time.monotonic()
    g,x,keys=load_batch(i,j)
    with track_gga_calls() as calls:
        data=[rollout(g,x,keys,s,verify) for s in (0,1)]
    assert calls.nominal_calls==60 and calls.other_calls==30 and not calls.n1_calls
    packed={k:np.stack([r[k] for r in data]) for k in data[0]}
    if verify:
        assert (packed['m']>=.02).any()
        assert (packed['past'][:, :, 1]>0).all()
        assert np.isfinite(packed['X']).all() and np.isfinite(packed['depth']).all()
        print('gate',job,packed['X'].shape,calls.to_dict(),flush=True)
        return
    tmp=dest.with_suffix('.tmp.npz')
    np.savez(tmp,**packed,keys=np.array([k[0] for k in keys]),level=np.array([k[1] for k in keys]),
             code=digest(Path(__file__)),seal=SEAL,scenarios=calls.total_batch_scenarios)
    tmp.replace(dest)
    print('finished',i,j,round(time.monotonic()-tic,2),flush=True)


if __name__=='__main__':
    setup()
    FOLDER.mkdir(exist_ok=True)
    if sys.argv[1]=='gate':
        for job in ((0,0),(1,0)):
            extract(job,True)
        write_result(ROOT/'gate.json',dict(verified=True,code=digest(Path(__file__)),seal=SEAL))
    elif sys.argv[1]=='all':
        gate=e.read(ROOT/'gate.json')
        assert gate['verified'] and gate['code']==digest(Path(__file__)) and gate['seal']==SEAL
        with get_context('fork').Pool(16) as pool:
            pool.map(extract,JOBS,chunksize=1)
        assert len(list(FOLDER.glob('*.npz')))==len(JOBS)==300
        print('EXTRACTED')
