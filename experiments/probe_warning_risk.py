"""Frozen physical counterfactual: what if we could check W1's proposed action?"""
from multiprocessing import get_context
from pathlib import Path
import sys
import time

import torch

from confirm_warning_recovery import (ROOT,DATA,SPECS,EDGE,CHECK,c,State,a,e,gap,rolled,
                                       model,digest,get_batch,write_result,setup,TOL,LOCK,track_gga_calls)

SEAL=digest(DATA/'seal.json')
assert SEAL=='f1d22bac96ea935090423aae7f122948592d8192c106e71bbc6259db271be3b2'
assert digest(ROOT/'confirm_warning_recovery.py')==e.read(DATA/'seal.json')['code']


def branch(m,g,x,levels,inspect,*,history=None):
    st=State(g)
    bound=(m if inspect else m.base).bind_graph(g,st.top)
    depth,power,moved,risks,signals=[],[],[],[],[]
    alarms=[]
    novel=[]
    current=x
    logs=[]
    if inspect:
        m.sink=logs.append
    try:
        for t in range(15):
            obs,sol=st.observe(current)
            if t==0:
                initial_bad=gap(st,sol)[0]>TOL
                actual=obs.service_margin.masked_fill(~st.top.free,torch.inf).amin(1)
                if levels is None:
                    assert history is not None and (actual<0).all()
                else:
                    torch.testing.assert_close(actual,x.new_tensor(levels),rtol=0,atol=1e-12)
            else:
                d,p=gap(st,sol)
                novel.append(((d>TOL)&~initial_bad).any(1))
                depth.append(d.amax(1))
                power.append(p)
            act,history=bound(obs,st.top,history,st.co,current,x)
            nxt=a.propose(current,act,st.co)
            if inspect:
                # Reuse only the memory written before projection. The extra solve
                # here is an information intervention and not a network feature.
                proposal=a.propose(current,logs[-1]['base'],st.co)
                d,_=gap(st,st.solve(proposal))
                hazard=d.amax(1)>TOL
                eligible=logs[-1]['m']>0
                use=eligible & ~hazard
                nxt=torch.where(use[:,None],proposal,nxt)
                risks.append(hazard)
                signals.append(logs[-1]['gate'])
                alarms.append(logs[-1]['alpha'])
            moved.append(a.tv(current,nxt))
            current=nxt
    finally:
        m.sink=None
    d,p=gap(st,st.solve(current))
    novel.append(((d>TOL)&~initial_bad).any(1))
    depth.append(d.amax(1))
    power.append(p)
    depth=torch.stack(depth,1)
    power=torch.stack(power,1)
    assert (power>0).all() and torch.isfinite(power).all() and torch.isfinite(depth).all()
    vals=[]
    for j in range(len(x)):
        good=depth[j]<=TOL
        item=dict(ok=bool(good[-1]),clean=bool(good[-1] and not any(v[j] for v in novel)),lost=bool(not good.all()),
                  peak=float(depth[j].max()),power=power[j].tolist(),path=depth[j].tolist(),
                  tv=[float(v[j]) for v in moved])
        if inspect:
            item.update(risk=[bool(v[j]) for v in risks],gate=[float(v[j]) for v in signals],
                        stimulus=[float(v[j]) for v in alarms])
        vals.append(item)
    return vals


@torch.no_grad()
def run(job):
    tag,i,offset=job
    dest=ROOT/f'probe_{tag}_{i}_{offset}.json'
    if dest.exists():
        z=e.read(dest)
        assert z['seal']==SEAL and z['code']==digest(Path(__file__))
        return
    tic=time.monotonic()
    g,x,keys=get_batch(tag,i,offset)
    levels=[v[1] for v in keys]
    rows=[]
    counters=[]
    for s in (0,1):
        m=model('shared',s)
        if tag=='prior':
            old=e.read(ROOT/f'audit_{i}.json')
            assert old['lock']==LOCK
            earlier={(r['key'],r['level']):r['out'] for r in old['rows'] if r['seed']==s}
            measured=[earlier[k] for k in keys]
        else:
            with track_gga_calls() as calls:
                measured=rolled(m,(None,g,x,x,None),True)
            counters.append(('factor',calls.to_dict()))
        with track_gga_calls() as calls:
            normal=branch(m,g,x,levels,False)
        assert calls.nominal_calls==16 and calls.other_calls==15
        counters.append(('base',calls.to_dict()))
        with track_gga_calls() as calls:
            diag=branch(m,g,x,levels,True)
        assert calls.nominal_calls==31 and calls.other_calls==15
        counters.append(('probe',calls.to_dict()))
        for j,(key,level) in enumerate(keys):
            out=measured[j]
            if tag=='prior':
                assert abs(out['w1']['diss']/normal[j]['power'][-1]-1)<1e-8
                assert out['w1']['lost']==normal[j]['lost']
            out.update(w1=normal[j],probe=diag[j])
            if not normal[j]['lost']:
                assert not diag[j]['lost']
                assert abs(diag[j]['power'][-1]/normal[j]['power'][-1]-1)<1e-8
            rows.append(dict(key=key,seed=s,level=level,out=out))
    write_result(dest,dict(tag=tag,shard=i,offset=offset,rows=rows,lock=LOCK,seal=SEAL,
                           code=digest(Path(__file__)),calls=counters))
    print(dest.name,len(rows),round(time.monotonic()-tic,1),flush=True)


if __name__=='__main__':
    setup()
    fresh=[('new',i,j) for i,spec in enumerate(SPECS) for j in range(0,spec[0],8)]
    prior=[('prior',i,0) for i in EDGE]
    with get_context('fork').Pool(16) as pool:
        pool.map(run,fresh+prior,chunksize=1)
