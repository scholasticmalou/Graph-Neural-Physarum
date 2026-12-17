"""Two-factor closed-loop replay on the frozen gates. Only writes in this study."""
from multiprocessing import get_context
from pathlib import Path
import sys
import time

import torch

from evaluate_service_gates import (a,c,e,digest,State,model,setup,track_gga_calls,write_result)

ROOT=Path(__file__).resolve().parent
REPORT=Path('GENFP_RETAIN_AUTHORITY_2026-12-13.json')
assert digest(REPORT)=='515db6392c2c7665fde08882af3c5a906a1ce06f067d3779899ec1e4471600da'
OLD=e.read(REPORT)
LOCK=digest(Path('locked.json'))
assert LOCK==OLD['lock']
TOL=e.TOL
EDGE=[i for i in range(100) if 10<=i%20 and e.JOBS[i%20][1]==1]
TIGHT=[i for i in range(100) if i%20<10]


def gap(st,sol):
    d=(st.g.effective_h_min()-sol['H'].amin(1)).relu().masked_fill(~st.top.free,0.)
    return d,sol['mean_diss_kw']


def rolled(m, batch, edge):
    old,g,x0,x,_=batch
    st=State(g)
    h=None if old is None else a.prefix(m,old,x0,x,st.co,st.top)
    obs,sol=st.observe(x)
    before,_=gap(st,sol)
    logs=[]
    m.sink=logs.append
    try:
        act,h1=m.bind_graph(g,st.top)(obs,st.top,h,st.co,x,x)
    finally:
        m.sink=None
    info,=logs
    assert not info['last'].any()
    assert torch.equal(info['alpha'],info['gate'])
    if edge:
        assert not before.any()
    else:
        assert (before.amax(1)>TOL).all()
    base=a.propose(x,info['base'],st.co)
    mix=a.propose(x,act,st.co)
    labels=('11','10','01','00','clear2') if edge else ('11','10','clear2')
    n,b=len(x),len(labels)
    full=g.slice(list(range(n))*b)
    env=State(full)
    policy=m.bind_graph(full,env.top)
    y=torch.cat([base if key.startswith('0') else mix for key in labels])
    hidden=h1.repeat(b,1,1)
    for k,label in enumerate(labels):
        if label.endswith('0'):
            hidden[k*n:(k+1)*n,:,32:]=0
    last_init=x.repeat(b,1)
    depths,power,unserved=[],[],[]
    moves=[a.tv(last_init,y)]
    hist=[]
    m.sink=hist.append
    try:
        for t in range(1,16):
            if t==15:
                sol=env.solve(y)
            else:
                fields,sol=env.observe(y)
            ds,p=gap(env,sol)
            depths.append(ds.amax(1))
            power.append(p)
            unserved.append(((ds>TOL)&(before.repeat(b,1)<=TOL)).any(1))
            if t==15:
                break
            if t==2:
                hidden[-n:,:,32:]=0
            action,hidden=policy(fields,env.top,hidden,env.co,y,last_init)
            z=a.propose(y,action,env.co)
            moves.append(a.tv(y,z))
            y=z
    finally:
        m.sink=None
    d=torch.stack(depths,1)
    p=torch.stack(power,1)
    tv=torch.stack(moves,1)
    novel=torch.stack(unserved,1)
    assert d.isfinite().all() and p.isfinite().all() and (p>0).all()
    for lhs,rhs in [(d[:n,0],d[n:2*n,0]),(d[:n,:2],d[-n:,:2])]:
        print("paired pre-cut max m",float((lhs-rhs).abs().max()),flush=True)
        torch.testing.assert_close(lhs,rhs,atol=1e-10,rtol=0.)
        assert torch.equal(lhs<=TOL,rhs<=TOL)
    assert not hist[0]['last'][n:2*n].any() and not hist[1]['last'][-n:].any()
    result=[]
    for i in range(n):
        data={}
        for j,label in enumerate(labels):
            ix=i+j*n
            good=d[ix]<=TOL
            data[label]=dict(ok=bool(good[-1]),clean=bool(good[-1] and not novel[ix].any()),
                stable=bool(good.all()),lost=bool(not good.all()),peak=float(d[ix].max()),
                area=float(d[ix].sum()),power=p[ix].tolist(),path=d[ix].tolist(),
                tv=tv[ix].tolist(),gate=[float(info['gate'][i]) if label[0]!='0' else 0.]+
                    [float(r['gate'][ix]) for r in hist],
                stimulus=[float(info['alpha'][i])]+[float(r['alpha'][ix]) for r in hist])
        result.append(data)
    return result


@torch.no_grad()
def run(i,trial=False):
    edge=i in EDGE
    p=Path('scores')/f"{'edge' if edge else 'full'}{i}.json"
    assert digest(p)==OLD['files'][p.name]
    data=e.read(p)
    assert data['lock']==LOCK
    dest=ROOT/f'audit_{i}.json'
    if dest.exists() and not trial:
        # The initial run required bitwise-identical pre-cut deficits on both copies.
        assert e.read(dest)['code'] in (digest(Path(__file__)),
            '80104f662ff146e811957970b86936386b61c7ae9fac26ca5cc1f35f38b6aaba')
        return
    cases,ids=c.trial_inputs(i,edge)
    start=time.monotonic()
    out=[]
    with track_gga_calls() as calls:
        for task,batch in cases.items():
            if task=='loose':
                continue
            for seed in (0,1):
                source=[v for v in data['rows'] if v['task']==task and v['seed']==seed]
                assert [z['index'] for z in source]==ids
                values=rolled(model('shared',seed),batch,edge)
                for z,result in zip(source,values,strict=True):
                    ref=z['out']['shared']
                    trace=ref['path'][1:] if edge else ref['path']
                    assert max(abs(q-u) for q,u in zip(result['11']['path'],trace,strict=True))<1e-7
                    assert abs(result['11']['power'][-1]/ref['diss']-1)<1e-8
                    assert ref['clean']==result['11']['clean']
                    if edge:
                        w=z['out']['w1']
                        assert abs(w['first_tv']-result['00']['tv'][0])<1e-9
                        assert abs(w['diss1']/result['00']['power'][0]-1)<1e-8
                        result['w1']=dict(lost=max(w['path'])>TOL,ok=w['ok'],diss=w['diss'],
                            peak=max(w['path']),path=w['path'][1:],tv=w['moves'])
                    out.append(dict(**{k:v for k,v in z.items() if k!='out'},out=result))
    if not trial:
        write_result(dest,dict(code=digest(Path(__file__)),lock=LOCK,calls=calls.to_dict(),rows=out))
    print(i,len(out),round(time.monotonic()-start,1),flush=True)


if __name__=='__main__':
    setup()
    if sys.argv[1]=='smoke':
        run(89,True)
        run(99,True)
    else:
        with get_context('fork').Pool(16) as pool:
            pool.map(run,EDGE+TIGHT,chunksize=1)
