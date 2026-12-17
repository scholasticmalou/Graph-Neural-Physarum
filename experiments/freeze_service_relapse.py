"""Lock original decision states and first return-to-failure events for N352 unequal heads."""
from pathlib import Path
from dataclasses import replace
from multiprocessing import get_context
import csv
import sys
import time

import torch
from evaluate_service_gates import a, c, e, model, State, setup, digest, write_result, track_gga_calls
from src.hanoi_hydraulics import WaterNetworkBatch
from src.genfp_global_service import service_features

ROOT=Path(__file__).resolve().parent
REF=Path('/mnt/data01/Zhangxuheng/bioai_resolution_20261213_GpjGut')
NAME='GENFP_SERVICE_RELAPSE_2026-12-13'
SEAL=ROOT/'events.json'
DATA=ROOT/'states'
JOBS=[(j,r,s) for j in range(4) for r in (2,4) for s in (0,1)]
TOL=e.TOL
FILES={'scale_lock.json':'2a28a28bf1ab4ab44bba391a71fe5cd091154fe07c200729590193eb79a4af5e',
       'scale_done.json':'29994b547e44d8ec9644443b5a29fb083e018b06a9d8bd51284d022a3c313b09',
       'GENFP_SERVICE_RESOLUTION_2026-12-13_users.csv':'a332a10e65ba8c99c0060e05e5595d09f514c4cce6831180549b7f91789fc7c7'}
for path,h in FILES.items():
    assert digest(REF/path)==h
LOCK=e.read(REF/'scale_lock.json')
DONE=e.read(REF/'scale_done.json')
assert LOCK['stamp']['shared']==digest(Path('locked.json'))
STAMP=dict(code=digest(Path(__file__)),plan=digest(ROOT/(NAME+'.md')),shared=LOCK['stamp']['shared'])
with (REF/'GENFP_SERVICE_RESOLUTION_2026-12-13_users.csv').open() as f:
    USERS={(r['key'],int(r['reservoirs']),int(r['seed']),int(r['step'])):r
           for r in csv.DictReader(f) if r['n']=='352' and r['head']=='1'}
assert len(USERS)==1024


def inputs(j,r,s):
    p=REF/'geometries'/f'352_{j}.pt'
    assert digest(p)==LOCK['records'][p.name]['sha']
    data=torch.load(p,weights_only=True)
    panel=data['packs'][r,1]
    old=WaterNetworkBatch(**panel['graph'])
    prev=REF/'scale'/f'352_{j}_{r}_1.json'
    assert digest(prev)==DONE['files'][prev.name]
    refs=e.read(prev)['rows']
    assert all(panel['valid'][t].all() for t in ('tight','wide'))
    m=model('shared',s)
    assert a.sha256_tensors(m.state_dict())==LOCK['weights'][str(s)]
    return m,old,panel,data['keys'],refs


def file(job):
    return DATA/('%d_%d_%d.pt'%job)


def observed(m,g,x0,x,old,store):
    st=State(g)
    actor=m.bind_graph(g,st.top)
    h=a.prefix(m,old,x0,x,st.co,st.top)
    users=st.top.free
    z=x
    states=[]
    for t in range(16):
        if t==15:
            sol=st.solve(z)
        else:
            obs,sol=st.observe(z)
        row=dict(H=sol['H'],Q=sol['Q'],x=z,kw=sol['mean_diss_kw'],
                 room=(sol['H'].amin(1)-g.effective_h_min()).masked_fill(~users,0.))
        if t<15:
            slots=actor.load.physical_slots(obs,st.co,z)
            logs=[]
            m.sink=logs.append
            try:
                act,h1=m(obs,st.top,h,slots,actor.load.base)
            finally:
                m.sink=None
            event,=logs
            row.update(gate=event['gate'],G=service_features(obs.service_margin,users),
                       alpha=event['alpha'],rho=event['rho'],act=act,base=event['base'])
            if store and t>=5:
                row.update(hidden=h,slots=slots,node=obs.node,edge=obs.edge)
            z=a.propose(z,act,st.co)
            h=h1
        states.append(row)
    return states,users


def event_table(series,users):
    room=torch.stack([z['room'] for z in series])
    bad=(room < -TOL)&users[None]
    crosses=bad[1:]&~bad[:-1]
    hit=crosses.any(0)
    onset=crosses.long().argmax(0)
    relapsed=hit&bad[-1]
    never=bad.all(0)
    assert torch.equal(bad[-1],relapsed|never) and (bad[0]|~bad[-1]).all()
    return dict(bad=bad,onset=onset,case=relapsed,never=never,
                transient=hit&~bad[-1],first_saved=(~bad[1])&bad[-1])


@torch.no_grad()
def freeze(job):
    tic=time.monotonic()
    j,r,s=job
    path=file(job)
    if path.exists():
        cache=torch.load(path,weights_only=True)
        assert cache['stamp']==STAMP
        return dict(sha=digest(path),counts=cache['counts'],calls=cache['calls'])
    m,old,panel,keys,prior=inputs(j,r,s)
    data={}
    counts={}
    with track_gga_calls() as cost:
        for task in ('tight','wide'):
            g=replace(old,h_min_node=panel[task])
            seq,users=observed(m,g,panel['start'],panel['x'],old,task=='wide')
            refs=[v for v in prior if v['seed']==s and v['task']==task]
            assert [v['key'] for v in refs]==keys
            for t,z in enumerate(seq):
                room=z['room'].masked_fill(~users,torch.inf).amin(1)
                for b,key in enumerate(keys):
                    ref=refs[b]['out']
                    assert abs(float(room[b])-ref['room'][t])<1e-7
                    assert abs(float(z['kw'][b])/ref['power'][t]-1)<1e-8
                    if t<15:
                        assert abs(float(z['gate'][b])-ref['gate'][t])<1e-10
                        assert abs(float(a.tv(z['x'],seq[t+1]['x'])[b])-ref['moves'][t])<1e-9
                    if task=='wide':
                        obs=USERS[key,r,s,t]
                        assert int((z['room'][b]<-TOL).sum())==int(obs['unserved'])
            if task=='wide':
                tab=event_table(seq,users)
                counts={k:int(tab[k].sum()) for k in ('case','never','first_saved','transient')}
                counts['failed']=int(tab['bad'][-1].any(1).sum())
                for b,key in enumerate(keys):
                    obs=USERS[key,r,s,15]
                    assert int(tab['case'][b].sum())==int(obs['relapsed'])
                    assert int(tab['never'][b].sum())==int(obs['never_met'])
                data.update(wide=seq,tab=tab)
            else:
                assert all(v['out']['room'][-1]>=-TOL for v in refs)
                data.update(tight=seq[:2])
        assert torch.equal(data['tight'][0]['H'],data['wide'][0]['H'])
    packed=dict(**data,keys=keys,counts=counts,calls=cost.to_dict(),stamp=STAMP)
    tmp=path.with_suffix('.part')
    torch.save(packed,tmp)
    tmp.replace(path)
    print('locked',job,counts,round(time.monotonic()-tic,1),flush=True)
    return dict(sha=digest(path),counts=counts,calls=cost.to_dict())


if __name__=='__main__':
    setup()
    DATA.mkdir(exist_ok=True)
    with get_context('fork').Pool(12) as pool:
        parts=pool.map(freeze,JOBS,chunksize=1)
    counts={k:sum(v['counts'][k] for v in parts) for k in parts[0]['counts']}
    assert [counts[k] for k in ('case','never','first_saved','failed')]==[306,47,298,60]
    write_result(SEAL,dict(files={file(j).name:v for j,v in zip(JOBS,parts)},
                         counts=counts,stamp=STAMP,archive=FILES))
    print('FROZEN',counts,digest(SEAL))
