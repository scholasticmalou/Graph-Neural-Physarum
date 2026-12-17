"""Fixed-epoch synthetic evaluation and counterfactual release from identical states."""
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
import sys
import time
import torch

from audit_frozen_paths import State,setup
from train_conditional_helpers import make,schedule,a,e,u,digest,write_result
from train_global_convergence import rate
from evaluate_service_pair import inputs, TAGS
from prepare_conditional import LEVELS,edge_batch
from src.hanoi_hydraulics import track_gga_calls

OLD=Path('prev/GENFP_SERVICE_PAIR_2026-12-13.json')
assert digest(OLD)=='1cc5f78f3f9ef3c77fdf0e1a22019c96817c84243f766c647b5b21adf539a4f0'
INDEX=e.read(OLD)
ARMS=('up','both')


def locked():
    return e.read(Path('locked.json'))


def load(arm,s,smoke=False):
    m=make(arm,s)
    if not smoke:
        path=Path(f'out/{arm}{s}/e24.pt')
        assert digest(path)==locked()['trials'][arm+str(s)]['weights']
        m.load_state_dict(torch.load(path,weights_only=True))
        assert a.sha256_tensors(m.base.state_dict())==locked()['trials'][arm+str(s)]['base']
    return m.requires_grad_(False).eval()


def lock():
    trials={}
    for s in (0,1):
        origin=None
        for arm in ARMS:
            label=arm+str(s)
            root=Path('out')/label
            rec=e.read(root/'manifest.json')
            assert rec['arm']==arm and rec['seed']==s
            for k,f in (('weights','e24.pt'),('history','history.json'),('initial','e0.pt')):
                assert rec[k]==digest(root/f)
            start=a.sha256_tensors(torch.load(root/'e0.pt',weights_only=True))
            assert start==a.sha256_tensors(make(arm,s).state_dict())
            assert origin is None or origin==start
            origin=start
            log=e.read(root/'history.json')
            assert len(log)==384
            for i,((task,ids,nom,h),r) in enumerate(zip(schedule(s),log,strict=True)):
                assert (task,h,ids.tolist(),nom.tolist(),rate(i))==(r['task'],r['head'],r['ids'],r['nom'],r['lr'])
            trials[label]=rec
    write_result(Path('locked.json'),dict(trials=trials,inputs=digest(Path('train.sha256')),
        edge=digest(Path('edge/lock.json')),common=digest(Path('common/seal.json')),source=digest(OLD)))
    print('locked',digest(Path('locked.json')))


def capacity(rec,j,x,co):
    valid=co.edge_mask[j] & (x[j]>co.lower[j]+1e-8) & (x[j]<co.upper[j]-1e-8)
    b=rec['base'][j,valid]
    i,k=torch.triu_indices(len(b),len(b),1)
    gap=(b[i]-b[k]).abs()
    level=rec['l'][j]
    bound=6*level-(1-level)*gap
    return dict(n=len(gap),limited=int((bound<=1e-8).sum()),l=float(level),m=float(rec['m'][j]),
                alpha=float(rec['alpha'][j]),rho=float(rec['rho'][j]),max_delta=float(rec['delta'][j].abs().max()))


def run(m,batch):
    obs=[]
    states=[]
    traces=[]
    def hook(mod,args,output):
        states.append(output)
    handle=m.register_forward_hook(hook)
    if hasattr(m,'sink'):
        m.sink=obs.append
    try:
        start=time.monotonic()
        rows=e.evaluate(m,'path',batch,None,trace_sink=lambda x,z:traces.append((x,z)))
        seconds=time.monotonic()-start
    finally:
        handle.remove()
        if hasattr(m,'sink'):
            m.sink=None
    path,sol=traces[0]
    for j,r in enumerate(rows):
        t=r['first_service']
        r.update(reopened=t is not None and max(r['path'][t:])>e.TOL,
                 diss1=float(sol[1][1][j]),start_diss=float(sol[0][1][j]))
    return rows,states,path,obs,seconds


def annotate(current,ref,batch):
    rows,states,path,obs,_=current
    co=a.ADAPTER.coordinates(batch[1])
    for j,r in enumerate(rows):
        flags=[float(z['alpha'][j])>0 for z in obs]
        r['silent']=not any(flags)
        r['exit']=next((t for t in range(1,15) if flags[t-16] and not flags[t-15]),None)
        cross=next((t for t in range(15) if r['path'][t]<=e.TOL<r['path'][t+1]),None)
        r['cross']=cross
        r['first_cap']=capacity(obs[-15],j,path[0],co)
        if cross is not None:
            r['cross_cap']=capacity(obs[cross-15],j,path[cross],co)
            r['cross_silent']=not any(flags[:len(flags)-14+cross])
        if r['silent']:
            for (act,h),(b,hb) in zip(states,ref[1],strict=True):
                assert torch.equal(act[j],b[j]) and torch.equal(h[j,:,:32],hb[j])
                assert not h[j,:,32:].any()
            assert all(torch.equal(x[j],y[j]) for x,y in zip(path,ref[2],strict=True))
            assert r['obj']==ref[0][j]['obj'] and r['diss']==ref[0][j]['diss']


def forks(m,batch,current):
    """Batch all first exits, keeping each branch's remaining horizon unchanged."""
    rows,states,path,obs,_=current
    ids=[j for j,r in enumerate(rows) if r['exit'] is not None]
    if not ids:
        return []
    old,g,_,_,_=batch
    cuts=[rows[j]['exit'] for j in ids]
    z=torch.stack([path[t][j] for j,t in zip(ids,cuts)])
    h=torch.stack([states[t-16][1][j] for j,t in zip(ids,cuts)])
    assert (h[:,0,-1]>0).all()
    n=len(ids)
    repeated=g.slice(ids*4)
    b=repeated.effective_h_min().clone()
    b[2*n:]=old.effective_h_min()[ids*2]
    st=State(replace(repeated,h_min_node=b))
    policy=m.bind_graph(st.g,st.top)
    z,h=z.repeat(4,1),h.repeat(4,1,1)
    h[n:2*n,:,32:]=0
    h[3*n:,:,32:]=0
    logs=[]
    m.sink=logs.append
    rooms=[]
    powers=[]
    for k in range(15-min(cuts)):
        o,sol=st.observe(z)
        stats=st.stats(sol)
        rooms.append(stats['room'])
        powers.append(stats['power'])
        act,h=policy(o,st.top,h,st.co,z,z)
        active=(torch.tensor(cuts*4)+k<15)[:,None]
        z=torch.where(active,a.propose(z,act,st.co),z)
    m.sink=None
    end=st.stats(st.solve(z))
    rooms.append(end['room'])
    powers.append(end['power'])
    records=[]
    for j,(idx,t) in enumerate(zip(ids,cuts)):
        r=dict(j=idx,t=t)
        for label,k in zip(('keep','reset','loose','loose_reset'),range(j,j+4*n,n)):
            y=[float(v[k]) for v in rooms[:16-t]]
            # Compute terminal energy at the correct step for each member below.
            r[label]=dict(room=y,ok=y[-1]>=-e.TOL,first=y[1]>=-e.TOL,
                          stable=min(y[1:])>=-e.TOL,l=float(logs[0]['l'][k]),
                          rho=float(logs[0]['rho'][k]),diss=float(powers[15-t][k]),
                          residual=[float(v['delta'][k].abs().max()) for v in logs[:15-t]])
        assert r['keep']['ok']==rows[idx]['ok']
        assert abs(r['keep']['diss']/rows[idx]['diss']-1)<1e-7
        records.append(r)
    return records


def trial_inputs(i,edge):
    if not edge:
        return inputs(i),list(range(8))
    assert e.read(Path('edge/lock.json'))['groups'][str(i)]['sha']==digest(Path(f'edge/{i}.pt'))
    case=edge_batch(i)
    if not case:
        return {},[]
    batch,ids=case
    return {'edge':batch},ids.tolist()


def historical(arm,s):
    from train_service_pair import model
    m=model(arm,s,0)
    m.load_state_dict(torch.load(f'prev/out/{arm}{s}/e24.pt',weights_only=True))
    assert a.sha256_tensors(m.state_dict())==INDEX['training']['weights'][arm+str(s)]
    return m


@torch.no_grad()
def score(job):
    i,edge,smoke=job
    cases,ids=trial_inputs(i,edge)
    dest=Path('scores')/f"{'edge' if edge else 'full'}{i}.json"
    key='smoke' if smoke else digest(Path('locked.json'))
    if dest.exists() and not smoke:
        assert e.read(dest)['lock']==key
        return
    prev=Path(f'prev/eval/{i}.json')
    assert digest(prev)==INDEX['delivery']['files'][str(i)]
    prev=e.read(prev)
    keys=e.read(Path(prev['tag'])/'seal.json')[prev['split']]['keys']
    out=[]
    branches=[]
    timings={}
    for task,batch in cases.items():
        for s in (0,1):
            ref=run(u.c.base('w1',s),batch)
            values={'w1':ref[0]}
            for arm in ARMS:
                if edge:
                    values[arm]=run(historical(arm,s),batch)[0]
                else:
                    for name in ('up','both','path','margin','control','replay'):
                        values[name]=prev['outputs'][task][name+str(s)]
                    assert all(v['final']==w['final'] for v,w in zip(ref[0],prev['outputs'][task]['w1'+str(s)]))
                m=load(arm,s,smoke)
                r=run(m,batch)
                annotate(r,ref,batch)
                values['c'+arm]=r[0]
                timings[task+arm+str(s)]=r[-1]
                if task in ('tight','wide'):
                    with track_gga_calls() as calls:
                        forks_out=forks(m,batch,r)
                    for f in forks_out:
                        f.update(arm=arm,task=task,seed=s,key=keys[prev['j']+f['j']],head=prev['head'])
                        branches.append(f)
                    timings[task+arm+str(s)+'_offline']=calls.to_dict()
                if arm=='both' and task!='loose':
                    m.paths.arm='up'
                    values['masked']=run(m,batch)[0]
            for j,idx in enumerate(ids):
                vals={k:v[j] for k,v in values.items()}
                for v in vals.values():
                    first=v['first_service']
                    v['reopened']=first is not None and max(v['path'][first:])>e.TOL
                if edge:
                    m0=LEVELS[j%7]
                    assert abs(vals['cup']['first_cap']['m']-m0)<1e-12
                    if m0>=.02:
                        assert vals['cboth']['first_cap']['max_delta']<1e-18
                out.append(dict(task=task,key=keys[prev['j']+idx],index=idx,seed=s,head=prev['head'],
                                tag=prev['tag'],size=prev['split'].split('_')[-1],
                                level=LEVELS[j%7] if edge else None,out=vals))
    if not smoke:
        write_result(dest,dict(lock=key,rows=out,branches=branches,times=timings))
    print(dest,len(out),len(branches),flush=True)


if __name__=='__main__':
    setup()
    mode=sys.argv[1]
    if mode=='lock':
        lock()
    elif mode=='smoke':
        score((86,False,True))
        score((93,True,True))
    else:
        assert locked()['edge']==digest(Path('edge/lock.json'))
        jobs=[(i,False,False) for i in range(100)]
        jobs.extend((i,True,False) for i in range(100) if i%20>=10)
        with get_context('fork').Pool(20) as pool:
            pool.map(score,jobs,chunksize=1)
