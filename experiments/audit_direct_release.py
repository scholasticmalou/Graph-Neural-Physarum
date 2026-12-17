"""Post-hoc, one-decision counterfactuals at D's own first recovered states."""
from multiprocessing import get_context
from pathlib import Path
import csv
import json
import math

import torch
from evaluate_direct_service import c, e, a, digest, deficit
from summarize_service_pair import paired
from src.hanoi_hydraulics import track_gga_calls


@torch.no_grad()
def replay(i):
    target=Path(f'scores/full{i}.json')
    assert e.read(target)['lock']==digest(Path('locked.json'))
    rows=e.read(target)['rows']
    output=[]
    with track_gga_calls() as calls:
        batches=c.inputs(i)
        for s in (0,1):
            m=c.load('direct',s)
            for task in ('tight','wide'):
                refs=[z for z in rows if z['task']==task and z['seed']==s]
                old,g,x0,x,_=batches[task]
                st=c.State(g)
                h=a.prefix(m,old,x0,x,st.co,st.top)
                bound=m.bind_graph(g,st.top)
                act,h1=bound(st.observe(x)[0],st.top,h,st.co,x,x)
                assert (h1[:,0,-1]==1).all()
                y=a.propose(x,act,st.co)
                for req,graph in [('same',g),('relaxed',old)]:
                    env=c.State(graph)
                    o,sol=env.observe(y)
                    start=deficit(env,sol).amax(1)
                    logs=[]
                    m.sink=logs.append
                    try:
                        z= m.bind_graph(graph,env.top)(o,env.top,h1,env.co,y,x)[0]
                    finally:
                        m.sink=None
                    event,=logs
                    service=(3*event['raw'].tanh()).masked_fill(~env.top.edge_mask,0.)
                    arms={}
                    for name,action in [('mix',z),('service',service),('base',event['base'])]:
                        end=a.propose(y,action,env.co)
                        phy=env.solve(end)
                        gap=deficit(env,phy).amax(1)
                        arms[name]=dict(gap=gap,ok=gap<=e.TOL,tv=a.tv(y,end),diss=phy['mean_diss_kw'])
                    for j,ref in enumerate(refs):
                        v=ref['out']['direct']
                        if req=='same':
                            assert abs(float(start[j])-v['path'][1])<1e-8
                            assert abs(float(arms['mix']['gap'][j])-v['path'][2])<1e-8
                            assert abs(float(arms['mix']['tv'][j])-v['moves'][1])<1e-10
                        if not v['first']:
                            continue
                        assert start[j]<=e.TOL
                        output.append(dict(key=ref['key'],seed=s,tag=ref['tag'],head=ref['head'],
                              task=task,req=req,**{k:float(event[k][j]) for k in ('alpha','l','rho','m')},
                              **{name+'_'+k:arr[j].item() for name,values in arms.items() for k,arr in values.items()}))
    return output,calls.to_dict()


def summarize(rows):
    res=dict(n=len(rows),graphs=len({z['key'] for z in rows}))
    for key in ('alpha','l','rho'):
        res[key]=sum(r[key] for r in rows)/len(rows)
    for a in ('base','mix','service'):
        res[a]=dict(fail=sum(not r[a+'_ok'] for r in rows),
                    mean_tv=sum(r[a+'_tv'] for r in rows)/len(rows))
    for a,b in [('service','mix'),('service','base'),('mix','base')]:
        def power(r):
            if r[a+'_ok'] and r[b+'_ok']:
                return math.log(r[a+'_diss']/r[b+'_diss'])
        res[a+'-'+b]=dict(rescued=sum(r[a+'_ok'] and not r[b+'_ok'] for r in rows),
                          lost=sum(r[b+'_ok'] and not r[a+'_ok'] for r in rows),
                          diff=paired(rows,lambda r:r[a+'_ok']-r[b+'_ok']),power=paired(rows,power,True))
    return res


if __name__=='__main__':
    c.setup()
    with get_context('fork').Pool(12) as pool:
        data=pool.map(replay,[i for i in range(100) if i%20<10],chunksize=1)
    rows=[r for group,calls in data for r in group]
    groups={}
    for task in ('tight','wide'):
        for goal in ('same','relaxed'):
            for tag in ('all','holdout','prior4','inside','outside'):
                subset=[r for r in rows if r['task']==task and r['req']==goal and
                        (tag=='all' or r['tag']==tag or (tag=='prior4' and r['tag']!='holdout') or
                         (tag=='inside' and r['alpha']>0) or (tag=='outside' and r['alpha']==0))]
                if subset:
                    groups[task+'/'+goal+'/'+tag]=summarize(subset)
    name='GENFP_DIRECT_RELEASE_2026-12-13'
    report=dict(lock=digest(Path('locked.json')),code=digest(Path(__file__)),groups=groups,
                calls=sum(z['total_calls'] for _,z in data))
    Path(name+'.json').write_text(json.dumps(report,allow_nan=False))
    with Path(name+'.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows),'verified')
