"""One direct UD readout, compared to the two archived bidirectional policies."""
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
import sys
import time

import torch

import evaluate_conditional as c
from train_conditional_helpers import make, schedule, a, e, u, write_result, digest

PREV=Path('cond')
CROSS=Path('cross')
BASELINE=PREV/'GENFP_CONDITIONAL_SERVICE_2026-12-13.json'
FIRST=CROSS/'GENFP_UD_FIRST_CROSS_2026-12-13.json'
SECOND=CROSS/'GENFP_UD_FIRST_CROSS_2026-12-13_cut.json'
assert digest(BASELINE)=='a9230a85fea38116811a767db39127b961653e31782c18a914581574138c59ac'
assert digest(FIRST)=='dfaf68d5bec4e8796a97a285514b510f948eb3df9f8a06a2aa4fa9883b4e1d94'
assert digest(SECOND)=='7b34ad19de57d41ed44bc93bc67041588751193b224a794bccb0b652e990444c'
N=e.read(BASELINE)
X=e.read(FIRST)
CUT=e.read(SECOND)
assert digest(PREV/'locked.json')==N['lock']
assert digest(Path('edge/lock.json'))==e.read(PREV/'locked.json')['edge']


def lock():
    data={}
    for s in (0,1):
        trial='direct'+str(s)
        original='both'+str(s)
        root=Path('out',trial)
        meta=e.read(root/'manifest.json')
        assert meta['seed']==s and meta['arm']=='direct'
        for k,p in [('history','history.json'),('initial','e0.pt'),('weights','e24.pt')]:
            assert digest(root/p)==meta[k]
        old=N['training'][original]['metadata']
        assert old['base']==meta['base']
        for k in ('nominal_calls','other_calls','total_batch_scenarios','n1_calls'):
            assert meta['calls'][k]==old['calls'][k]
        before=torch.load(root/'e0.pt',weights_only=True)
        assert a.sha256_tensors(make('direct',s).state_dict())==a.sha256_tensors(before)
        ref=PREV/'out'/original
        assert digest(ref/'e0.pt')==old['initial']
        for key,value in torch.load(ref/'e0.pt',weights_only=True).items():
            if not key.startswith('output.'):
                assert torch.equal(before[key],value)
        assert digest(ref/'history.json')==old['history']
        records=e.read(root/'history.json')
        assert len(records)==384
        for j,(v,w,plan) in enumerate(zip(records,e.read(ref/'history.json'),schedule(s),strict=True)):
            assert all(v[k]==w[k] for k in ('ids','nom','task','head','lr'))
            assert (v['task'],v['ids'],v['nom'],v['head'])==(plan[0],plan[1].tolist(),plan[2].tolist(),plan[3])
            assert v['lr']==c.rate(j)
        data[trial]=meta
    write_result(Path('locked.json'),dict(trials=data,source=digest(BASELINE),cross=digest(FIRST),
            second=digest(SECOND),inputs=digest(Path('train.sha256')),common=digest(Path('common/seal.json')),
            edge=digest(Path('edge/lock.json'))))
    print('LOCKED',digest(Path('locked.json')))


def pulse_series(records):
    """Check memory against its unrolled source kernel, including repeated alarms."""
    alpha,rho,l=[torch.stack([r[k] for r in records]) for k in ('alpha','rho','l')]
    decay=(1-alpha)*rho
    contributions=[]
    for t in range(len(records)):
        contributions=[z*decay[t] for z in contributions]+[alpha[t]]
        torch.testing.assert_close(sum(contributions),l[t],rtol=0,atol=2e-14)
    return [{k:y[-15:,i].tolist() for k,y in [('alpha',alpha),('rho',rho),('l',l)]}
            for i in range(l.shape[1])]


def deficit(st,sol):
    return (st.g.effective_h_min()-sol['H'].amin(1)).relu().masked_fill(~st.top.free,0.)


def read_cuts(i):
    f=CROSS/f'cross_{i}.json'
    assert digest(f)==X['files'][str(i)]
    second=CROSS/f'stress_{i}.json'
    assert digest(second)==CUT['files'][second.name]
    rows=e.read(f)['rows']
    cuts=e.read(second)['rows']
    return ({(z['task'],z['seed'],z['index']):z for z in rows},
            {(z['task'],z['seed'],z['key'],z['cut']):z for z in cuts})


def cut_scores(m,batch,history,first,reference,task,s):
    """Do not advance any of these decisions. Compare on identical archived T1 materials."""
    old,g,_,x,_=batch
    st=c.State(g)
    free=st.top.edge_mask
    bound=m.bind_graph(g,st.top)
    rows=[]
    for mark in ('OO','NO'):
        raw=x.new_tensor([r['vectors'][mark[0]] for r in first])
        coeff=x.new_tensor([r['cells'][mark].get('scale',1.) for r in first])
        y=a.propose(x,raw*coeff[:,None],st.co)
        obs,sol=st.observe(y)
        start=deficit(st,sol).amax(1)
        logs=[]
        m.sink=logs.append
        try:
            act=bound(obs,st.top,history,st.co,y,x)[0]
        finally:
            m.sink=None
        log,=logs
        assert (history[:,0,-1]==1).all()
        service=(3*log['raw'].tanh()).masked_fill(~free,0.)
        b=log['base']
        l=log['l'][:,None]
        torch.testing.assert_close((1-l)*b+l*service,act,atol=1e-12,rtol=0)
        reset=history.clone()
        reset[...,32:64]=0
        no_h=bound(obs,st.top,reset,st.co,y,x)[0]
        reset[...,64:]=0
        no_both=bound(obs,st.top,reset,st.co,y,x)[0]
        arms={}
        for name,v in [('direct',act),('service',service),('base',b),('zero_h',no_h),('reset',no_both)]:
            z=a.propose(y,v,st.co)
            nxt=st.solve(z)
            gap=deficit(st,nxt).amax(1)
            arms[name]=dict(gap=gap,tv=a.tv(y,z),ok=gap<=e.TOL,diss=nxt['mean_diss_kw'])
        for j,r in enumerate(first):
            ref=reference[task,s,r['key'],mark]
            assert ref['first']==bool(start[j]<=e.TOL)
            assert abs(r['cells'][mark]['gap']-float(start[j]))<1e-8
            assert abs(ref['arms']['B']['gap']-float(arms['base']['gap'][j]))<1e-8
            assert abs(ref['m']-float(log['m'][j]))<1e-10
            result={k:{f:v[j].item() for f,v in group.items()} for k,group in arms.items()}
            result.update({k:ref['arms'][k] for k in ('O','N','open','blend')})
            rows.append(dict(task=task,seed=s,cut=mark,key=r['key'],head=r['head'],tag=r['tag'],
                             first=ref['first'],both=ref['both'],original_l=ref['l'],arms=result,
                             **{k:float(log[k][j]) for k in ('l','alpha','rho','m')}))
    return rows

def evaluate_job(i, edge, smoke):
    filename=('edge' if edge else 'full')+str(i)+'.json'
    prev=PREV/'scores'/filename
    assert digest(prev)==N['delivery']['files'][filename]
    original=e.read(prev)
    assert original['lock']==N['lock']
    dest=Path('scores')/filename
    lock='smoke' if smoke else digest(Path('locked.json'))
    if not smoke and dest.exists():
        assert e.read(dest)['lock']==lock
        return
    batches,ids=c.trial_inputs(i,edge)
    baseline=original['rows']
    cuts,branches,rows=[],[],[]
    rollout_calls=[]
    if 'wide' in batches:
        first,refs=read_cuts(i)
    for s in (0,1):
        m=c.load('direct',s,smoke)
        for task,batch in batches.items():
            src=[p for p in baseline if p['task']==task and p['seed']==s]
            assert len(src)==len(ids)
            w1=c.run(m.base,batch)
            cur=c.run(m,batch)
            # e.evaluate asserts and counts policy solves in its own nested counter.
            steps = 15 + 5 * int(batch[0] is not None)
            graph=batch[1]
            bound=m.bind_graph(graph,a.prepare_topology(graph))
            rollout_calls.append(dict(task=task,seed=s,steps=steps,
                full=steps,empty=steps*int(bound.reads_load_probe),
                scenarios=steps*graph.demands.shape[1]*(graph.batch_size+len(bound.load.ids)),
                seconds=cur[-1],ref_seconds=w1[-1]))
            c.annotate(cur,w1,batch)
            res,states,path,logs,_=cur
            assert all(torch.isfinite(y[0]).all() and y[0].abs().max()<=3+1e-12 for y in states)
            series=pulse_series(logs)
            challenge=task in ('tight','wide')
            if challenge:
                prevs=[first[task,s,j] for j in ids]
                assert len(states)==20 and (states[5][1][:,0,-1]==1).all()
                assert not states[4][1][...,32:].any()
                cuts.extend(cut_scores(m,batch,states[5][1],prevs,refs,task,s))
                for f in c.forks(m,batch,cur):
                    k=f['j']
                    f.update(seed=s,task=task,head=src[k]['head'],key=src[k]['key'],tag=src[k]['tag'])
                    branches.append(f)
                g=batch[1]
                co=a.ADAPTER.coordinates(g)
                d0=e.score(g,co,path[0])[0]
                d1=e.score(g,co,path[1])[0]
            for j,(row,before) in enumerate(zip(res,src,strict=True)):
                assert ids[j]==before['index']
                assert w1[0][j]['final']==before['out']['w1']['final']
                if challenge:
                    assert prevs[j]['key']==before['key']
                    risk=d0[j]>e.TOL
                    row.update(new1=bool(((d1[j]>e.TOL)&~risk).any()),
                               cured=bool(((d1[j]<=e.TOL)|~risk).all()))
                    assert row['first']==(row['cured'] and not row['new1'])
                    if smoke:
                        cold=prevs[j]['probes']['M0']
                        assert abs(cold['tv']-row['first_tv'])<1e-10
                        assert abs(cold['gap']-row['path'][1])<1e-8
                out={k:v for k,v in before['out'].items()
                     if k in ('w1','both','cboth','path','replay','margin')}
                if challenge:
                    for arm,cell in [('both','OO'),('cboth','NN')]:
                        v=prevs[j]['cells'][cell]
                        out[arm].update(cured=v['cured'],new1=v['new1'])
                out['direct']=row
                rec={k:v for k,v in before.items() if k!='out'}
                rows.append(dict(**rec,out=out,pulse=series[j]))
    return dest,dict(lock=lock,rows=rows,cuts=cuts,branches=branches,per_policy=rollout_calls)


@torch.no_grad()
def run(job):
    i,edge,smoke=job
    start=time.monotonic()
    with c.track_gga_calls() as calls:
        result=evaluate_job(i,edge,smoke)
    if result is not None:
        path,record=result
        record.update(seconds=time.monotonic()-start,offline=calls.to_dict(),code=digest(Path(__file__)))
        if not smoke:
            write_result(path,record)
        print(path,len(record['rows']),len(record['cuts']),round(record['seconds'],2),flush=True)


if __name__=='__main__':
    c.setup()
    if sys.argv[1]=='lock':
        lock()
    elif sys.argv[1]=='smoke':
        run((89,False,True))
        run((99,True,True))
    elif sys.argv[1]=='full':
        jobs=[(i,False,False) for i in range(100)]+[(i,True,False) for i in range(100) if i%20>=10]
        with get_context('fork').Pool(16) as pool:
            pool.map(run,jobs,chunksize=1)
