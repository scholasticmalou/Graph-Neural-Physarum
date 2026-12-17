"""Frozen transfer of two T1-trained gates, no change to service or nominal experts."""
from dataclasses import replace
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
import sys

import torch

import evaluate_conditional as c
from train_service_gates import (start,first,frozen_stamp,ARMS,STEPS,REF,INDEX,State,
                                 a,e,setup,write_result,digest,order,track_gga_calls)

MODELS=('direct',*ARMS)


def lock():
    checks={}
    for s in (0,1):
        d=start(s,'direct')
        for arm in ARMS:
            root=Path('out',f'{arm}{s}')
            meta=e.read(root/'manifest.json')
            assert meta['arm']==arm and meta['seed']==s and meta['updates']==STEPS
            assert meta['frozen']==frozen_stamp(d)
            for f,name in [('weights','e8.pt'),('initial','e0.pt'),('log','history.json')]:
                assert digest(root/name)==meta[f]
            initial=torch.load(root/'e0.pt',weights_only=True)
            assert a.sha256_tensors(initial)==a.sha256_tensors(start(s,arm).state_dict())
            log=e.read(root/'history.json')
            for step,plan in zip(log,order(s),strict=True):
                ep,h,t,ids=plan
                assert (step['epoch'],step['head'],step['task'],step['ids'])==(ep,h,t,ids.tolist())
            if arm=='shared':
                reference=log
                refcalls=meta['calls']
            else:
                assert log[0]['loss']==reference[0]['loss']
                assert all(r['lr']==u['lr'] for r,u in zip(log,reference,strict=True))
                for k in ('nominal_calls','other_calls','n1_calls','total_batch_scenarios'):
                    assert meta['calls'][k]==refcalls[k]
            checks[arm+str(s)]=meta
    write_result(Path('locked.json'),dict(trials=checks,source=INDEX['lock'],train=digest(Path('train.sha256'))))
    print('LOCKED',digest(Path('locked.json')))


@lru_cache(None)
def model(arm,s):
    m=start(s,arm)
    if arm!='direct':
        meta=e.read(Path('locked.json'))['trials'][arm+str(s)]
        name=Path('out',arm+str(s),'e8.pt')
        assert digest(name)==meta['weights']
        m.load_state_dict(torch.load(name,weights_only=True))
        assert frozen_stamp(m)==meta['frozen']
    return m.eval().requires_grad_(False)


def old_rows(i,edge):
    path=Path('scores',('edge' if edge else 'full')+str(i)+'.json')
    assert digest(REF/path)==INDEX['files'][path.name]
    data=e.read(REF/path)
    assert data['lock']==INDEX['lock']
    return path,data['rows']


def replay(m,batch,src):
    old,g,x0,x,_=batch
    n=len(x)
    y,h=first(m,old,g,x0,x)
    assert (h[:,0,-1]==1).all()
    ref=e.score(g,a.ADAPTER.coordinates(g),x)[0]
    twin=g.slice(list(range(n))*2)
    twin=replace(twin,h_min_node=torch.cat((g.effective_h_min(),old.effective_h_min())))
    st=State(twin)
    graph=m.bind_graph(twin,st.top)
    z,h=y.repeat(2,1),h.repeat(2,1,1)
    initial=x.repeat(2,1)
    observations=[]
    events=[]
    m.sink=events.append
    moves=[a.tv(x,y)]
    try:
        for j in range(1,16):
            if j==15:
                sol=st.solve(z)
            else:
                obs,sol=st.observe(z)
            deficit=(twin.effective_h_min()-sol['H'].amin(1)).relu().masked_fill(~st.top.free,0.)
            observations.append((deficit,sol['mean_diss_kw']))
            if j==15:
                break
            act,h=graph(obs,st.top,h,st.co,z,initial)
            nxt=a.propose(z,act,st.co)
            moves.append(a.tv(z,nxt))
            z=nxt
    finally:
        m.sink=None
    assert len(events)==14
    trace={k:torch.stack([v[k] for v in events],1) for k in ('alpha','m','rho','l','q','gate','last')}
    alpha,prev,gate=trace['alpha'],trace['last'],trace['gate']
    assert (prev[:,0]==1).all() and torch.equal(trace['l'][:,:-1],prev[:,1:])
    assert (gate[alpha==1]==1).all() and (gate>=alpha).all()
    assert (gate<=alpha+(1-alpha)*prev+1e-14).all()
    if m.authority is None:
        assert torch.equal(gate,trace['l'])
    levels=torch.stack([v[0] for v in observations],1)
    power=torch.stack([v[1] for v in observations],1)
    assert torch.isfinite(levels).all() and torch.isfinite(power).all() and (power>0).all()
    depth=levels.amax(-1)
    good=depth<=e.TOL
    new=((levels[:n]>e.TOL)&(ref[:,None]<=e.TOL)).any(-1)
    assert good[n:,0].all()
    out=[]
    for j,r in enumerate(src):
        direct=r['out']['direct']
        assert abs(float(moves[0][j])-direct['first_tv'])<1e-10
        assert abs(float(depth[j,0])-direct['path'][1])<1e-8
        flag=good[j].tolist()
        record=dict(first=flag[0],second=flag[1],first_lost=flag[0] and not flag[1],
                    ok=flag[-1],ever=any(flag),relost=any(flag) and not flag[-1],
                    clean=flag[-1] and not bool(new[j].any()),new=bool(new[j].any()),
                    stable=all(flag),area=float(depth[j].sum()),path=depth[j].tolist(),
                    power=power[j].tolist(),diss=float(power[j,-1]),
                    first_tv=float(moves[0][j]),second_tv=float(moves[1][j]),
                    loose=depth[j+n].tolist(),loose_power=power[j+n].tolist(),
                    loose_second_tv=float(moves[1][j+n]))
        for label,t in [('tight',j),('release',j+n)]:
            record[label]={k:v[t].tolist() for k,v in trace.items()}
        out.append(record)
    return out


def score_challenge(src,batch,s):
    outputs={k:replay(model(k,s),batch,src) for k in MODELS}
    result=[]
    for j,r in enumerate(src):
        ref=r['out']['direct']
        vals={k:outputs[k][j] for k in MODELS}
        d=vals['direct']
        assert all(d[f]==ref[f] for f in ('ok','first','clean','relost'))
        assert max(abs(v-w) for v,w in zip(d['path'],ref['path'][1:],strict=True))<1e-7
        assert abs(d['diss']/ref['diss']-1)<1e-8
        for k in ('path','replay','both','cboth'):
            z=r['out'][k]
            vals[k]=dict(first=z['first'],second=z['path'][2]<=e.TOL,
                         first_lost=z['first'] and z['path'][2]>e.TOL,
                         stable=max(z['path'][1:])<=e.TOL,second_tv=z['moves'][1],
                         **{f:z[f] for f in ('ok','first_tv','new','clean','relost','area','diss')})
        result.append(dict(**{k:v for k,v in r.items() if k not in ('out','pulse')},out=vals))
    return result


def score_normal(src,batch,s):
    ref=c.run(model('direct',s).base,batch)
    outputs={}
    for k in ARMS:
        current=c.run(model(k,s),batch)
        c.annotate(current,ref,batch)
        outputs[k]=current[0]
    result=[]
    for j,r in enumerate(src):
        assert torch.equal(torch.tensor(ref[0][j]['final'],dtype=torch.double),
                           torch.tensor(r['out']['w1']['final'],dtype=torch.double))
        vals={k:v[j] for k,v in outputs.items()}
        vals.update({k:r['out'][k] for k in ('direct','w1')})
        result.append(dict(**{k:v for k,v in r.items() if k not in ('out','pulse')},out=vals))
    return result


@torch.no_grad()
def run(job):
    i,edge=job
    dest,previous=old_rows(i,edge)
    key=digest(Path('locked.json'))
    if dest.exists():
        prior=e.read(dest)
        assert prior['lock']==key and prior['code']==digest(Path(__file__))
        return
    items,ids=c.trial_inputs(i,edge)
    rows=[]
    with track_gga_calls() as count:
        for task,batch in items.items():
            if task=='loose':
                continue
            for s in (0,1):
                src=[v for v in previous if v['task']==task and v['seed']==s]
                assert [z['index'] for z in src]==ids
                compute=score_challenge if task in ('tight','wide') else score_normal
                rows.extend(compute(src,batch,s))
    write_result(dest,dict(lock=key,code=digest(Path(__file__)),rows=rows,outer_counter=count.to_dict()))
    print(dest,len(rows),flush=True)


if __name__=='__main__':
    setup()
    if sys.argv[1]=='lock':
        lock()
    elif sys.argv[1]=='smoke':
        run((89,False))
        run((99,True))
    elif sys.argv[1]=='all':
        jobs=[(i,False) for i in range(100)]+[(i,True) for i in range(100) if i%20>=10]
        with get_context('fork').Pool(18) as pool:
            pool.map(run,jobs,chunksize=1)
