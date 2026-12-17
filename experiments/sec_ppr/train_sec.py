"""Use the exact archived O continuation optimizer, schedule and lock routine."""
from dataclasses import replace
from pathlib import Path
import sys

import torch
from torch import nn
import torch.nn.functional as F

import genfp_sec_ppr as sec
import train_single_o_pair as trial
from train_single_o_pair import (a,c,e,u,params,digest,write_result,track_gga_calls,setup)
from genfp_single_preview import candidate

ROOT = Path(__file__).resolve().parent
NAME = 'GENFP_SEC_PPR_2026-12-14'
ARMS = ('plain','sec')
base_sources = trial.sources


def make(mode,s,device='cpu'):
    with torch.random.fork_rng(devices=[]):
        original = c.historical('both',s).eval()
        torch.random.default_generator.manual_seed(1300+s)
        m = sec.SecWater(original,mode).double().to(device)
    assert sum(isinstance(k,nn.GRUCell) for k in m.modules())==1
    assert sum(p.numel() for p in m.parameters())==26929
    return m


def sources():
    extra = [Path(__file__),Path(sec.__file__),Path(sys.modules['src.genfp_global_service'].__file__)]
    return {**base_sources(),**{str(p):digest(p) for p in extra}}


# The flat lab bundle gets its own output directory, architecture and hash manifest.
trial.ROOT,trial.NAME,trial.ARMS = ROOT,NAME,ARMS
trial.make,trial.sources = make,sources


def gate(device):
    a.enable_strict_determinism(31)
    ids = torch.arange(2)
    batch = u.twins(a.blocks('train')[1],ids,ids,'wide',device)
    _,g,_,x = batch
    co = a.ADAPTER.coordinates(g)
    top = a.prepare_topology(g)
    obs = a.fields(g,co,top,x)
    p,q,margin = obs.service_state
    m,b = make('sec',0,device),make('plain',0,device)
    assert params(m)==params(b)
    act,_ = m.body.bind_graph(g,top)(obs,top,None,co,x,x)
    x0 = x.detach().requires_grad_(True)

    def slots(obs,action,top=top,g=g,co=co,x=x0):
        logs = []
        z = sec.read_slots('sec',obs,top,g,co,x,action,logs.append)
        assert z.size(-1)==14 and torch.isfinite(z).all() and not z.requires_grad
        return z,logs[0]

    z,st = slots(obs,act)
    assert st['dp'].abs().max()>0 and not st['dq'].requires_grad
    assert (st['dq']@top.incidence(x.dtype)).abs().max()<1e-9
    base = sec.read_slots('plain',obs,top,g,co,x0,act)
    torch.testing.assert_close(z[...,:5],base[...,:5])
    assert (z[...,0:2]!=0).any() and not base.requires_grad
    assert (z[...,5:]!=base[...,5:]).any()
    # Compare to an independently assembled free-node solve with the same pipe law.
    lhs,rhs,B,slope,offset,move = sec.assembly(g,top,co,x,st['y'],q)
    for i,live in enumerate(top.free):
        A = B[i,0,:,live]
        K = A.T@(slope[i,:,:,None]*A)
        ref = torch.linalg.solve(K,-(offset[i]@A)[...,None]).squeeze(-1)
        torch.testing.assert_close(ref,st['dp'][i,:,live],atol=1e-7,rtol=1e-7)
    for flow in (q,torch.zeros_like(q)):
        for y in (x,st['y']):
            left,right,_,s,u0,_ = sec.assembly(g,top,co,x,y,flow)
            assert torch.isfinite(s).all() and (s.masked_select(top.edge_mask[:,None])>0).all()
            assert torch.isfinite(torch.linalg.solve(left,right)).all()
            if y is x or not flow.any():
                assert not u0.any() and not right.any()
    zero = replace(obs,service_state=(p,torch.zeros_like(q),margin),
                   hydraulic_pair=(torch.zeros_like(q),torch.zeros_like(q)))
    _,still = slots(zero,act)
    assert not still['dp'].any() and not still['dq'].any()
    # Reversing storage and permuting all pipes must commute with the readout.
    perm = torch.arange(x.size(1)-1,-1,-1,device=x.device)
    tp = replace(top,edge_index=top.edge_index.flip(1)[:,:,perm],edge_mask=top.edge_mask[:,perm])
    cp = replace(co,lengths=co.lengths[:,perm],edge_mask=tp.edge_mask)
    gp = replace(g,lengths=g.lengths[:,perm],roughness=g.roughness[:,perm],edge_mask=tp.edge_mask,
                 edge_index=tp.edge_index)
    flipped = replace(obs,service_state=(p,-q[:,:,perm],margin),
                      hydraulic_pair=tuple(-v[:,:,perm] for v in obs.hydraulic_pair))
    flip,_ = slots(flipped,act[:,perm],tp,gp,cp,x[:,perm])
    torch.testing.assert_close(flip,z[:,perm],atol=1.e-7,rtol=1.e-7)
    pad = lambda v:F.pad(v,(0,1))
    tp = replace(top,edge_index=pad(top.edge_index),edge_mask=pad(top.edge_mask))
    cp = replace(co,lengths=pad(co.lengths),edge_mask=tp.edge_mask)
    gp = replace(g,lengths=pad(g.lengths),roughness=pad(g.roughness),edge_mask=tp.edge_mask,
                 edge_index=tp.edge_index)
    op = replace(obs,service_state=(p,pad(q),margin),hydraulic_pair=tuple(pad(v) for v in obs.hydraulic_pair))
    zp,_ = slots(op,pad(act),tp,gp,cp,pad(x))
    assert not zp[:,-1].any()
    torch.testing.assert_close(zp[:,:-1],z,atol=1.e-7,rtol=1.e-7)
    # Two non-overlapping impulses at the same user must not cancel in the two slots.
    stim = torch.zeros_like(p)
    stim[0,:,int(top.free[0].nonzero()[0])] = .01
    paths = sec.paired_routes([stim,stim,2*stim],q,p,top)
    assert paths[...,:2].max()>0
    torch.testing.assert_close(paths[...,:2],paths[...,2:4])
    assert (paths[...,4:]>=paths[...,2:4]-1.e-12).all()

    ledgers = []
    records = []
    m.monitor = records.append
    with torch.no_grad():
        for model in (m.body,b,m):
            with track_gga_calls() as calls:
                path = u.t.steps(model,'path',*batch)[0]
            ledgers.append(calls.to_dict())
            if model is m.body:
                refpath = path
            else:
                assert all(torch.equal(v,r) for v,r in zip(path,refpath,strict=True))
    assert ledgers[0]==ledgers[1]==ledgers[2] and len(records)==20
    anti = sum(int(d['anti'].sum()) for d in records)
    assert anti>0
    for k in (b,m):
        with torch.no_grad():
            k.head.net[-1].weight.fill_(.01)
        y = x0
        h = None
        bound = k.bind_graph(g,top)
        for _ in range(3):
            fields = a.fields(g,co,top,y)
            final,h = bound(fields,top,h,co,y,x)
            assert torch.isfinite(final).all() and final.abs().max()<=3.
            y = candidate(y,final,co)
            co.require_feasible(y)
        val = a.water_score(y,co,g,a.ADAPTER)['nom_diss_kw'].log().mean()
        gr = torch.autograd.grad(val,(k.body.readout.weight,k.body.memory.weight_ih,
                                      k.head.net[0].weight,k.head.net[-1].weight,x0))
        assert all(torch.isfinite(t).all() and t.norm()>0 for t in gr)
        if k is m:
            norms = [float(t.norm()) for t in gr]
    assert any(int(v['anti'].sum())>0 for v in records[20:])
    hashes = [params(make('plain',s)) for s in (0,1)]
    assert hashes==[params(make('sec',s)) for s in (0,1)]
    info = dict(device=device,verified=True,hashes=sources(),cost=ledgers[0],norms=norms,
                anti=anti,seed_hashes=hashes,gradient='detached slots; real three-step dissipation')
    write_result(ROOT/f'gate_{device}.json',info)
    print('PASS',device,norms,anti,ledgers[0])


if __name__=='__main__':
    setup()
    command = sys.argv[1]
    if command=='gate':
        gate(sys.argv[2])
    elif command=='train':
        trial.train(sys.argv[2],int(sys.argv[3]))
    elif command=='lock':
        trial.lock()
    else:
        raise ValueError(command)
