"""Seal seven physically feasible threshold settings and measure pre-training coverage."""
from multiprocessing import get_context
from pathlib import Path
from dataclasses import replace
import torch
from evaluate_service_pair import inputs,setup
from train_conditional_helpers import make, schedule, coverage, a, e, u, write_result, digest
from audit_frozen_paths import State

LEVELS=(.021,.020,.019,.015,.010,.005,.001)
NORMAL=[i for i in range(100) if i%20>=10]


def edge_batch(i):
    _,g,_,x,_=inputs(i)['nominal']
    item=torch.load(f'edge/{i}.pt',weights_only=True)
    ids=item['ids'].repeat_interleave(len(LEVELS))
    if not len(ids):
        return None
    g=replace(g.slice(ids),h_min_node=item['b'])
    return (None,g,x[ids],x[ids],None),ids


@torch.no_grad()
def seal(i):
    _,g,_,x,_=inputs(i)['nominal']
    st=State(g)
    obs,sol=st.observe(x)
    H=sol['H'].amin(1)
    b=g.effective_h_min()
    anchor=b.masked_fill(~st.top.free,torch.inf).argmin(1)
    hi=g.effective_res_heads().masked_fill(~st.top.fixed,-torch.inf).amax(1)
    ids,targets,bounds,excluded=[],[],[],{}
    for j in range(8):
        m=obs.service_margin[j].masked_fill(~st.top.free[j],torch.inf)
        scale=(hi[j]-b[j,anchor[j]]).abs().clamp_min(1e-6)
        for p in m.argsort(stable=True).tolist():
            if p==anchor[j] or not st.top.free[j,p] or m.min()<.021:
                continue
            v=H[j,p]-scale*x.new_tensor(LEVELS)
            floor=0. if g.elevations is None else g.elevations[j,p]
            if v.min()<max(floor,b[j,p]) or v.max()>hi[j]:
                continue
            z=b[j].repeat(7,1)
            z[:,p]=v
            bounds.append(z)
            targets.append(p)
            ids.append(j)
            break
        else:
            excluded[j]='original margin' if m.min()<.021 else 'no legal non-anchor'
    path=Path(f'edge/{i}.pt')
    torch.save(dict(ids=torch.tensor(ids,dtype=torch.long),b=torch.cat(bounds) if ids else None),path)
    if ids:
        batch,_=edge_batch(i)
        o,_=State(batch[1]).observe(batch[3])
        minima=o.service_margin.masked_fill(~st.top.free[ids].repeat_interleave(7,0),torch.inf).amin(1)
        torch.testing.assert_close(minima,x.new_tensor(LEVELS).repeat(len(ids)),rtol=0,atol=1e-12)
    return dict(ids=ids,targets=targets,excluded=excluded,sha=digest(path))


@torch.no_grad()
def pre(job):
    s,task,h=job
    m=make('both',s)
    logs=[]
    m.sink=logs.append
    block=a.blocks('train')[h]
    rows=[]
    for t,ids,_,head in schedule(s):
        if task==t and head==h:
            u.run_pair(m,u.twins(block,ids,ids,task))
            rows.append(coverage(logs))
            logs.clear()
            if len(rows)==8:
                break
    assert len(rows)==8
    return rows


if __name__=='__main__':
    setup()
    jobs=[(s,t,h) for s in (0,1) for t in ('tight','wide') for h in (0,1)]
    with get_context('fork').Pool(8) as pool:
        edge=dict(zip(NORMAL,pool.map(seal,NORMAL)))
        print('eligible',sum(len(r['ids']) for r in edge.values()))
        write_result(Path('edge/lock.json'),dict(verified=True,groups=edge))
        data=pool.map(pre,jobs)
    for k in (0,1):
        print(k,{f:sum(r[k][f] for group in data for r in group)
                 for f in ('n','active','prefix','exits','exited','after','eligible')})
    write_result(Path('coverage.json'),dict(verified=True,jobs=jobs,rows=data))
