"""Closed-loop synthetic evaluation and separate counterfactuals on original Sec states."""
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
import sys

import numpy as np
import torch

from frozen import (ROOT,SEC,SEAL,c,e,u,params,setup,write_result,digest,solve_hazen_williams,
                    track_gga_calls,load)
from train import ARMS,a,net,TOL,model,valid,verified

OUT = ROOT/'eval'
LOCK = ROOT/'locked.json'
REFERENCE = SEC/'evaluated.json'
assert digest(REFERENCE)=='73dc31c8bd5969e426862d7ac1a98b2bb6e80c70e0aef1ca03453300847597f9'


def load_all():
    meta = e.read(LOCK)
    assert verified()==meta['gates']
    branches = {}
    for name,rec in meta['trials'].items():
        f = ROOT/name/'e12.pt'
        assert digest(f)==rec['file']
        m = model(name[:-1],int(name[-1]))
        m.load_state_dict(torch.load(f,weights_only=True))
        assert params(m)==rec['state']
        branches[name] = m.requires_grad_(False).eval()
    return [load(s) for s in (0,1)],branches


def physical(graph,x):
    co = a.ADAPTER.coordinates(graph)
    co.require_feasible(x,atol=1.e-9)
    sol = solve_hazen_williams(co.to_native(x),graph)
    return (sol['H'].amin(1)-graph.effective_h_min()).masked_fill(
        ~(graph.node_mask&~graph.effective_res_mask()),0.),sol['mean_diss_kw']


def probe(graph,ids,values):
    flat = values.flatten(0,1)
    pairs = [physical(graph.slice(idx),x) for idx,x in zip(ids.split(64),flat.split(64),strict=True)]
    return tuple(torch.cat([p[j] for p in pairs]).unflatten(0,(values.shape[0],-1)) for j in (0,1))


def candidates(g,features,q,n):
    # Two eligible, non-donor incoming pipes at the same mixing node on the user's upstream paths.
    path = features['routes'][:n,0].numpy()
    stim = features['stim'][:n].numpy()
    quality = path*stim[...,None]
    cap = features['hi'][:n].numpy()
    lower = features['lo'][:n].numpy()
    flow = q[:n].numpy()
    edges = g.edge_index[:n].numpy()
    offers = []
    for b in np.flatnonzero(stim.max((1,2))>0):
        best = None
        for s in range(q.shape[1]):
            into = np.where(flow[b,s]>0,edges[b,1],edges[b,0])
            feasible = ((cap[b]-lower[b])>1.e-8)&(cap[b].sum()-cap[b]+lower[b]>=1.+1.e-9)
            for j in np.flatnonzero(feasible & (quality[b,s].max(0)>1.e-9)):
                others = np.flatnonzero(feasible & (into==into[j]) & (np.arange(len(into))!=j))
                for k in others[others>j]:
                    weight = np.minimum(quality[b,s,:,j],quality[b,s,:,k])
                    i = int(weight.argmax())
                    if weight[i]<1.e-9:
                        continue
                    # Reserve the larger offered route, then clamp that same route in both arms.
                    first,second = (j,k) if path[b,s,i,j]>=path[b,s,i,k] else (k,j)
                    entry = (float(weight[i]),int(b),s,i,int(first),int(second))
                    if best is None or entry[0]>best[0]:
                        best = entry
        if best is not None:
            offers.append(best)
    return offers


def split_root(g,features,q,seed,n,step):
    options = candidates(g,features,q,n)
    if not options:
        return []
    ids = torch.tensor([i[1] for i in options])
    sel = torch.arange(len(ids))
    col = torch.tensor([i[4] for i in options])
    alt = torch.tensor([i[5] for i in options])
    fixed = {k:v[ids] for k,v in features.items()}
    hi = fixed['hi'].clone()
    hi[sel,col] = fixed['lo'][sel,col]
    local = fixed['features'].clone()
    local[sel,col,53] = hi[sel,col]
    assert torch.equal(local[sel,alt],fixed['features'][sel,alt])
    mix,point = net.messages(fixed['routes'].unbind(1),fixed['stim'],hi)
    changed = dict(fixed,features=local,mix=mix,hi=hi,point=point)
    co = a.ADAPTER.coordinates(g.slice(ids))
    results = []
    for arm in ARMS:
        m = branches[arm+str(seed)]
        f0,f1 = m.preference(fixed),m.preference(changed)
        def assign(score):
            p = net._Simplex.apply(changed['orig']+score,changed['lo'],changed['hi'])
            return changed['base']+changed['amount']*p
        mechanical = assign(f0)
        response = assign(f1)
        for v in (mechanical,response):
            valid(co,fixed,v)
            assert ((v[sel,col]-changed['base'][sel,col])<=changed['amount'][:,0]*hi[sel,col]+1.e-10).all()
        if arm=='point':
            assert (f1-f0)[sel,alt].abs().max()<1.e-10
            torch.testing.assert_close(response,mechanical,atol=1.e-10,rtol=0)
        pr,kw = physical(g.slice(ids),response)
        ref,p0 = physical(g.slice(ids),mechanical)
        for j,(_,b,s,i,remove,k) in enumerate(options):
            results.append(dict(arm=arm,offset=b,t=step,scenario=s,user=i,blocked=remove,partner=k,
                amount=float(fixed['amount'][j]),delta_score=float(f1[j,k]-f0[j,k]),
                delta_share=float(response[j,k]-mechanical[j,k]),tv=float(a.tv(response,mechanical)[j]),
                partner_signal=float(fixed['routes'][j,0,s,i,k]),need=float(fixed['stim'][j,s,i]),
                before=float(ref[j,i]),after=float(pr[j,i]),power=float(kw[j]),baseline=float(p0[j]),
                ok=bool(pr[j].min()>=-TOL),old_ok=bool(ref[j].min()>=-TOL)))
    return results


@torch.no_grad()
def run(batch,seed,reference):
    old,graph,x0,init,_ = batch
    n = len(init)
    ids = torch.arange(n).repeat(3)
    g = graph.slice(ids)
    top,co = a.prepare_topology(g),a.ADAPTER.coordinates(g)
    backbone = parents[seed]
    decision = backbone.bind_graph(g,top)
    initial = init[ids]
    x = initial
    records,obs_log,previews = [],[],[]
    backbone.observer = lambda *args:obs_log.append(args)
    backbone.monitor = previews.append
    trace,split = [],[]
    timer = 0.
    with track_gga_calls() as phase:
        h = a.prefix(backbone,old.slice(ids),x0[ids],x,co,top) if old is not None else None
    for t in range(15):
        previews.clear()
        obs_log.clear()
        with track_gga_calls() as meter:
            fields = a.fields(g,co,top,x)
            _,h = decision(fields,top,h,co,x,initial)
        assert meter.nominal_calls==1 and meter.other_calls==int(decision.reads_load_probe)
        assert meter.n1_calls==0
        records.append(meter.to_dict())
        (_,_,b,f,slots), = obs_log
        rec, = previews
        raw = dict(x=x,z=a.propose(x,f,co),y=rec['y'],pressure=fields.service_state[0],
                   flow=fields.service_state[1],margin=fields.service_state[2],dp=rec['dp'],
                   slots=slots,a0=b,action=f,phys=fields.edge[...,:5],hidden=h)
        start = perf_counter()
        feature = net.frozen_features(g,top,co,raw,store_routes=True)
        options = [branches[k+str(seed)](feature) for k in ARMS]
        timer += perf_counter()-start
        for proposal in options:
            valid(co,feature,proposal)
            silent = feature['gate'][:,0]==0
            assert torch.equal(proposal[silent],raw['z'][silent])
        nxt = torch.cat([raw['z'][:n],options[0][n:2*n],options[1][2*n:]])
        pressure = raw['pressure'].amin(1)-g.effective_h_min()
        power = (fields.hydraulic_pair[0]*fields.hydraulic_pair[1]).sum(2).mean(1)
        trace.append(dict(x=x,y=raw['y'],prior=raw['z'],next=nxt,gate=feature['gate'][:,0],
            room=pressure.masked_fill(~top.free,0.),power=power,amount=feature['amount'][:,0],
            fixed=torch.stack([v[:n] for v in options])))
        split.extend(split_root(g,feature,raw['flow'],seed,n,t+1))
        x = nxt
    backbone.monitor = backbone.observer = None
    with track_gga_calls() as finish:
        room,kw = physical(g,x)
    data = {key:torch.stack([w[key] for w in trace]) for key in trace[0]}
    data['room'] = torch.cat([data['room'],room[None]])
    from src.hanoi_hydraulics import WATER_GAMMA_KW
    data['power'] = torch.cat([data['power']*WATER_GAMMA_KW,kw[None]])
    for k in ('x','y','prior','next','gate','room','power','amount'):
        data[k] = data[k].unflatten(1,(3,n))
    assert (data['x'][0]-data['x'][0,0:1]).abs().max()==0.
    assert (data['fixed'][0]-data['next'][0,1:]).abs().max()<1.e-10
    if reference is not None:
        live = top.free[:n]
        for k,v in [('x',data['x'][:,0]),('actual',data['next'][:,0]),('base',data['y'][:,0]),
                    ('actual_kw',data['power'][1:,0]),('actual_room',data['room'][1:,0])]:
            ref = torch.tensor(reference[k])
            if 'room' in k:
                ref = ref.masked_fill(~live[None],0.)
            torch.testing.assert_close(v,ref,atol=2.e-7 if 'actual_' in k else 1.e-9,rtol=1.e-9)
    data['target'] = top.free[:n]
    with track_gga_calls() as counter:
        for j,k in enumerate(ARMS):
            gap,cost = probe(graph,torch.arange(n).repeat(15),data['fixed'][:,j])
            data[k+'_room'] = gap
            data[k+'_power'] = cost
    assert all(torch.isfinite(z).all() for z in data.values())
    return ({k:v.numpy() for k,v in data.items()},split,
            dict(history=phase.to_dict(),policy=records,terminal=finish.to_dict(),fixed=counter.to_dict(),
                 branch_pair_seconds=timer,split_cases=len(split)//2))


def panel(i):
    dest = OUT/f'{i}.json'
    if dest.exists():
        meta = e.read(dest)
        assert meta['stamp']==mark and all(digest(OUT/z['file'])==z['sha'] for z in meta['rows'])
        return
    header = SEC/'eval'/f'{i}.json'
    assert digest(header)==prior['files'][str(i)]
    source = e.read(header)
    rows = []
    cases = c.inputs(i)
    for r in source['rows']:
        if r['arm']!='sec':
            continue
        file = SEC/'eval'/r['file']
        assert digest(file)==r['sha']
        with np.load(file) as data:
            state,split,cost = run(cases[r['task']],r['seed'],data)
        path = OUT/file.name
        np.savez_compressed(path,**state)
        rows.append(dict(task=r['task'],seed=r['seed'],file=path.name,sha=digest(path),split=split,
                         w1=r['w1'],ref=r['sha'],cost=cost))
    assert all(params(v)==SEAL['runs'][f'sec{s}']['state'] for s,v in enumerate(parents))
    assert all(params(v)==locked['trials'][k]['state'] for k,v in branches.items())
    write_result(dest,dict(stamp=mark,rows=rows,keys=source['keys'],head=source['head'],
                           tag=source['tag'],part=source['split'],panel=i))
    print(i,len(rows),flush=True)


if __name__=='__main__':
    setup()
    parents,branches = load_all()
    prior,locked = e.read(REFERENCE),e.read(LOCK)
    mark = dict(code=digest(Path(__file__)),ref=digest(REFERENCE),lock=digest(LOCK))
    if sys.argv[1]=='gate':
        for mode in ('wide','tight'):
            batch = a.case(a.blocks('train')[1],torch.arange(4),mode)
            z,split,_ = run((*batch,None),0,None)
            print(mode,z['room'].shape,len(split))
        write_result(ROOT/'assessment_gate.json',mark)
    elif sys.argv[1]=='score':
        assert e.read(ROOT/'assessment_gate.json')==mark
        OUT.mkdir(exist_ok=True)
        with get_context('fork').Pool(int(sys.argv[2])) as pool:
            pool.map(panel,range(100),chunksize=1)
        write_result(ROOT/'evaluated.json',dict(stamp=mark,files={str(i):digest(OUT/f'{i}.json') for i in range(100)}))
        print('VERIFIED 100')
