"""Load physical witnesses, common prefixes and pre-action strata before new model evaluation."""
from collections import Counter
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from audit_frozen_paths import State, PANELS, policies, e, a, setup, shard, step, write_result
from audit_reverse_service import EVIDENCE, prepare, trace_flow
from seal_service_witness import HOLD
from src.hanoi_hydraulics import track_gga_calls


def cases(i,s):
    if i<80:
        raw,keys,b = shard(i)
        meta = [EVIDENCE[f'{i}_{s}.json',j,t] for j in range(8) for t in range(15)
                if (f'{i}_{s}.json',j,t) in EVIDENCE and 'cut' in EVIDENCE[f'{i}_{s}.json',j,t]['tags']]
        return b['wide'],keys,meta,None
    split,h,j = e.JOBS[i-80]
    src = Path(f'physics/{i-80}_{s}.json')
    assert e.digest(src)==e.read(Path('physics/seal.json'))[str(src)]
    pack = e.read(src)
    assert pack['history']==e.digest(src.with_suffix('.pt'))
    path = torch.load(src.with_suffix('.pt'),weights_only=True)
    keys = e.read(HOLD/'seal.json')[split]['keys'][j:j+8]
    return e.inputs(split,h,j,True,folder=HOLD)['wide'],keys,pack['rows'],path


def strata(g,x,sol,top,j,p):
    users = top.free[j].numpy()
    valid = top.edge_mask[j].numpy()
    edges = top.edge_index[j].numpy()
    scenario = int(sol['H'][j,:,p].argmin())
    head,flow = (sol[k][j,scenario].numpy() for k in ('H','Q'))
    _,up,down,dh,live,incoming,*_ = trace_flow(edges,users,head,flow,valid)
    # A downstream bridge isolated from all reservoirs carries fixed demand.
    bridge = ~top.admissible_closure[j].numpy() & valid
    branch = live & (up==p) & bridge
    outgoing = live & (up==p)
    reach = trace_flow(edges,users,-head,-flow,valid)[0][:,p]
    cross = float(reach[~users[down]].sum())
    low = abs(flow)<=np.median(abs(flow[valid]))
    high = abs(dh)>=np.median(abs(dh[valid]))
    return dict(scenario=scenario,n_in=len(incoming[p]),n_out=int(outgoing.sum()),
                branch=bool(branch.any()),branch_ids=np.flatnonzero(branch).tolist(),
                cross=cross,low_high=bool((live & (down==p) & low & high).any()))


@torch.no_grad()
def prepare_job(job):
    i,s=job
    dest = Path(f'common/{i}_{s}.json')
    if dest.exists():
        return
    (old,g,x0,x,_),keys,meta,history = cases(i,s)
    assert len(meta)==len(keys)==8
    with track_gga_calls() as count:
        st=State(g)
        if history is None:
            m=policies(s)[1]
            bound=m.bind_graph(g,st.top)
            h=a.prefix(m,old,x0,x,st.co,st.top)
            states=[x]
            for t in range(15):
                obs,_=st.observe(x)
                x,h=step(bound,st,obs,h,x)
                states.append(x)
            history=torch.stack(states,1)
            ref=e.read(Path(f'ref/eval/{i}.json'))['outputs']['wide'][f'converged{s}']
            torch.testing.assert_close(history[:,-1],x.new_tensor([r['final'] for r in ref]),atol=1e-10,rtol=1e-8)
        live=history[torch.arange(8),[r['time'] for r in meta]]
        sol=st.solve(live)
        rows=[]
        for j,row in enumerate(meta):
            assert row['key']==keys[j] and row['index']==j
            p=row['p']
            assert abs(float(sol['H'][j,:,p].min()-g.effective_h_min()[j,p])-row['room'])<1e-7
            items=[]
            for w in row['pairs']:
                if not w['flags'][2]:
                    continue
                A,B,C,D=w['service']
                assert min(A+e.TOL,-e.TOL-B,-e.TOL-C,D+e.TOL)>=0
                q=w['q']
                items.append(dict(w,swapped=strata(g,live,sol,st.top,j,q),
                                  slack=min(A+e.TOL,-e.TOL-B,-e.TOL-C,D+e.TOL)))
            chosen=max(items,key=lambda w:w['slack'])['q'] if items else None
            if i<80 and items:
                assert chosen==row['chosen']['q']
            rows.append(dict(key=keys[j],index=j,head=row['head'],seed=s,relost=row['relost'],
                             p=p,time=row['time'],chosen=chosen,room=row['room'],pairs=items,
                             original=strata(g,live,sol,st.top,j,p)))
    torch.save(history,dest.with_suffix('.pt'))
    write_result(dest,dict(rows=rows,history=e.digest(dest.with_suffix('.pt')),calls=count.to_dict()))


if __name__=='__main__':
    setup()
    prepare()
    jobs=[(i,s) for i in range(90) if i%20<10 for s in range(2)]
    with get_context('fork').Pool(12) as pool:
        pool.map(prepare_job,jobs,chunksize=1)
    seal={}
    for old in (True,False):
        files=[Path(f'common/{i}_{s}.json') for i,s in jobs if (i<80)==old]
        seal.update({str(f):e.digest(f) for f in files})
        rows=[r for f in files for r in e.read(f)['rows']]
        found=[r for r in rows if r['pairs']]
        counts=(len(rows),len(found),sum(len(r['pairs']) for r in rows),sum(r['relost'] for r in found))
        if old:
            assert counts==(640,127,1455,74)
        else:
            assert counts[:3]==(160,21,287)
        print('old',old,counts,'graphs',len({r['key'] for r in found}),
              'inlets',Counter(r['original']['n_in'] for r in found),
              'tree',sum(r['original']['branch'] for r in found),
              'cross',sum(r['original']['cross']>0 for r in found))
    write_result(Path('common/seal.json'),seal)
