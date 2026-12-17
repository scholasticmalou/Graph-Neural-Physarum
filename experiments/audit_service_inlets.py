"""On the same archived states, measure transfers to the limiting user's actual pipes."""
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path
import sys

import torch

from audit_frozen_paths import State, a, e, setup, write_result
from audit_service_pair import history_hidden
from evaluate_service_pair import ARMS, inputs, load
from src.genfp_service_paths import signals
from src.hanoi_hydraulics import track_gga_calls


@torch.no_grad()
def run(job):
    i,s=job
    src=Path(f'common/{i}_{s}.json')
    dest=Path(f'inlets/{i}_{s}.json')
    lock=e.read(Path('locked.json'))
    if dest.exists():
        assert e.read(dest)['lock']==e.digest(Path('locked.json'))
        return
    assert e.digest(src)==e.read(Path('common/seal.json'))[str(src)]
    pack=e.read(src)
    assert e.digest(src.with_suffix('.pt'))==pack['history']
    rows=pack['rows']
    old,g,x0,_,_=inputs(i)['wide']
    history=torch.load(src.with_suffix('.pt'),weights_only=True)
    idx=torch.arange(8)
    x=history[idx,[r['time'] for r in rows]]
    with track_gga_calls() as count:
        st=State(g)
        obs,sol=st.observe(x)
        top=st.top
        p=torch.tensor([r['p'] for r in rows])
        sc=torch.tensor([r['original']['scenario'] for r in rows])
        q=sol['Q'][idx,sc]
        dh=sol['dH'][idx,sc]
        head=sol['H'][idx,sc,p]
        u,v=top.edge_index.unbind(1)
        up,down=torch.where(q>0,u,v),torch.where(q>0,v,u)
        valid=(q*dh>0)&top.edge_mask
        incoming=(down==p[:,None])&valid
        outgoing=(up==p[:,None])&valid
        branch=outgoing & ~top.admissible_closure
        small=q.abs()<=torch.nanquantile(q.abs().masked_fill(~top.edge_mask,torch.nan),.5,dim=1,keepdim=True)
        large=dh.abs()>=torch.nanquantile(dh.abs().masked_fill(~top.edge_mask,torch.nan),.5,dim=1,keepdim=True)
        low=small & large & incoming
        node,pipe=signals(obs.service_state,top,'both')
        records=[]
        for j,r in enumerate(rows):
            assert int(incoming[j].sum())==r['original']['n_in']
            assert bool(low[j].any())==r['original']['low_high']
            assert bool(branch[j].any())==r['original']['branch']
            records.append(dict(key=r['key'],index=j,head=r['head'],seed=s,time=r['time'],room=r['room'],
                                witness=bool(r['pairs']),relost=r['relost'],source=float(node[j,p[j],0]),
                                cross=r['original']['cross'],outputs={}))
        for arm in ARMS:
            m=load(arm,s,lock)
            states=history_hidden(m,g,old,x0,history,rows)
            h=torch.stack([states[r['time']][j] for j,r in enumerate(rows)])
            bound=m.bind_graph(g,top)
            scores,_=bound(obs,top,h,st.co,x,x)
            y=a.propose(x,scores,st.co)
            post=st.solve(y)
            gain=post['H'][idx,sc,p]-head
            room=st.stats(post)['room']
            # Direct effect of removing only the downstream input, same weights, same memory.
            tests=[(arm,y,gain,room)]
            if arm=='both':
                m.service_paths.arm='up'
                masked=a.propose(x,bound(obs,top,h,st.co,x,x)[0],st.co)
                alt=st.solve(masked)
                tests.append(('masked',masked,alt['H'][idx,sc,p]-head,st.stats(alt)['room']))
            for label,z,change,end in tests:
                for j,r in enumerate(records):
                    out=dict(gain=float(change[j]),room=float(end[j]),ok=bool(end[j]>=-e.TOL))
                    for k,group in (('in',incoming),('out',outgoing),('low',low),('tree',branch)):
                        ids=group[j].nonzero().flatten()
                        out[k]=[dict(edge=int(f),x=float(x[j,f]),delta=float(z[j,f]-x[j,f]),
                                     U=float(pipe[j,f,0]),D=float(pipe[j,f,1])) for f in ids]
                    r['outputs'][label]=out
    write_result(dest,dict(shard=i,seed=s,rows=records,lock=e.digest(Path('locked.json')),calls=count.to_dict()))
    print(dest,flush=True)


def summarize():
    from statistics import fmean
    from summarize_service_pair import paired
    groups=defaultdict(list)
    files={}
    for f in sorted(Path('inlets').glob('*.json')):
        d=e.read(f)
        assert d['lock']==e.digest(Path('locked.json'))
        files[f.name]=e.digest(f)
        tag='prior4' if d['shard']<80 else 'holdout'
        for r in d['rows']:
            ctrl=r['outputs']['control']
            n=len(ctrl['in'])
            labels={'all':True,'single':n==1,'multi':n>1,'single_low':n==1 and bool(ctrl['low']),
                    'low':bool(ctrl['low']),'tree':bool(ctrl['tree']),'cross':r['cross']>0,
                    'relost':r['relost'],'relost_witness':r['relost'] and r['witness'],
                    'relost_no_witness':r['relost'] and not r['witness'],'source':r['source']>0,
                    'silent':r['source']==0,'outflow':bool(ctrl['out'])}
            for label,accept in labels.items():
                if accept:
                    groups[tag+'/'+label].append(r)
    assert len(groups['prior4/all'])==640 and len(groups['holdout/all'])==160
    result={}
    for name,rows in groups.items():
        d=dict(n=len(rows),graphs=len(set(r['key'] for r in rows)))
        for k in (*ARMS,'masked'):
            data=[r['outputs'][k] for r in rows]
            rec=dict(ok=sum(v['ok'] for v in data),improved=sum(v['gain']>1e-8 for v in data),
                     mean_m=fmean(v['gain'] for v in data))
            for field in ('in','low','out','tree'):
                shifts=[pipe['delta'] for v in data for pipe in v[field]]
                rec[field]=dict(n=len(shifts),increased=sum(t>1e-10 for t in shifts),
                                decreased=sum(t< -1e-10 for t in shifts),mean=fmean(shifts) if shifts else None)
            d[k]=rec
        for x,y in (('both','up'),('both','masked'),('up','local'),('both','control')):
            d[f'{x}-{y}']={f:paired(rows,lambda r:r['outputs'][x][f]-r['outputs'][y][f]) for f in ('gain','ok')}
        result[name]=d
        print(name,len(rows),'T+1',*[d[k]['ok'] for k in (*ARMS,'masked')])
    write_result(Path('inlets.json'),dict(files=files,groups=result))


if __name__=='__main__':
    setup()
    if sys.argv[1]=='run':
        jobs=[(i,s) for i in range(90) if i%20<10 for s in (0,1)]
        with get_context('fork').Pool(10) as pool:
            pool.map(run,jobs,chunksize=1)
    summarize()
