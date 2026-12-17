"""Common-history counterfactuals on sealed opposite transfers. No parameter updates."""
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
import sys

import torch

from audit_frozen_paths import State, a, e, setup, write_result
from evaluate_service_pair import ARMS, inputs, load, model
from src.genfp_global_service import service_features
from src.hanoi_hydraulics import track_gga_calls

EPS=1e-8


def two_sided(A,B):
    b,r=(A+B)/2,(A-B)/2
    margin=r-abs(b)
    assert abs(margin-min(A,-B))<1e-12
    return dict(A=A,B=B,b=b,r=r,margin=margin,changed=abs(A-B)>EPS,right=A-B>EPS,
                correct=min(A,-B)>EPS,same=(A>EPS and B>EPS) or (A<-EPS and B<-EPS))


def call(m,st,x,hidden,obs,bound):
    raw,h=bound(obs,st.top,hidden,st.co,x,x)
    return raw,h,a.propose(x,raw,st.co)


def comparisons(st,x,obs,items):
    z=service_features(obs.service_margin,st.top.free)
    torch.testing.assert_close(z[1:],z[:1].expand_as(z[1:]),atol=1e-10,rtol=1e-9)
    assert (x==x[:1]).all()
    for k,w in enumerate(items,1):
        p,q=w['p'],w['q']
        torch.testing.assert_close(obs.service_margin[k,[p,q]],obs.service_margin[0,[q,p]],atol=1e-10,rtol=1e-9)


def state_series(m,live,z,hidden,items,cut,head):
    st=State(live)
    init=z
    edges=torch.tensor([[w['recv'],w['give']] for w in items])
    bound=m.bind_graph(live,st.top)
    record=[]
    moves=[]
    for t in range(cut,16):
        if t==15:
            sol=st.solve(z)
        else:
            obs,sol=st.observe(z)
        stats=st.stats(sol)
        if head:
            stats.update(st.source(sol))
        record.append(stats)
        moves.append(z)
        if t==15:
            break
        if t==cut:
            comparisons(st,z,obs,items)
            if m.service_paths.arm=='both':
                # Same trained parameters and recurrent input. Remove D on this decision only.
                m.service_paths.arm='up'
                try:
                    no_d=call(m,st,z,hidden,obs,bound)[0]
                finally:
                    m.service_paths.arm='both'
        raw,hidden,z=call(m,st,z,hidden,obs,bound)
        if t==cut:
            first=raw
            inner=(z>st.co.lower+1e-10)&(z<st.co.upper-1e-10)
    def summarize(k):
        room=[float(entry['room'][k]) for entry in record]
        good=[v>=-e.TOL for v in room]
        hit=next((j for j,ok in enumerate(good) if ok),None)
        return dict(room=room,ok=good[-1],immediate=good[1],ever=any(good),
                    hit=None if hit is None else cut+hit,relost=any(good) and not good[-1],
                    reopened=any(a0 and not a1 for a0,a1 in zip(good,good[1:])),
                    diss=float(record[-1]['power'][k]),area=sum(max(0.,-v) for v in room[1:]),
                    backflow=[float(v['low_in'][k]) for v in record] if head else [])
    common=summarize(0)
    path=torch.stack(moves,1)
    result=[]
    for k,(w,(i,j)) in enumerate(zip(items,edges.tolist(),strict=True),1):
        def pair(y):
            delta=y[:,i]-y[:,j]
            return two_sided(float(delta[0]),float(delta[k]))
        def shift(row):
            v=path[row][:,[i,j]]
            return (v-v[0]).tolist()
        score=pair(first)
        proj=pair((moves[1]/init).log())
        interior=bool(inner[[0,k]][:,[i,j]].all())
        if interior:
            assert max(abs(score[c]-proj[c]) for c in ('A','B'))<1e-8
        if m.service_paths.arm in ('control','local'):
            assert not score['changed'],score
        alt=summarize(k)
        main_move,swap_move=shift(0),shift(k)
        def min_move(t):
            return min(main_move[t][0],-main_move[t][1],-swap_move[t][0],swap_move[t][1])
        size=min_move(1)
        rec=dict(score=score,proj=proj,inner=interior,main_move=main_move,swap_move=swap_move,
                 directed=size>1e-10,coverage=max(0.,size)/w['size'],net_directed=min_move(-1)>1e-10,
                 original=common,swapped=alt,immediate=common['immediate'] and alt['immediate'],
                 terminal=common['ok'] and alt['ok'],both_safe=not common['reopened'] and not alt['reopened']
                 and common['ok'] and alt['ok'])
        if m.service_paths.arm=='both':
            rec['masked']=pair(no_d)
        result.append(rec)
    return result


def history_hidden(m,g,old,x0,history,rows):
    st=State(g)
    h=a.prefix(m,old,x0,history[:,0],st.co,st.top)
    bound=m.bind_graph(g,st.top)
    hidden=[]
    last=max(row['time'] for row in rows)
    for t in range(last+1):
        hidden.append(h)
        if t==last:
            break
        x=history[:,t]
        obs,_=st.observe(x)
        _,h=bound(obs,st.top,h,st.co,x,x)
    return hidden


@torch.no_grad()
def audit(job):
    i,s,smoke=job
    path=Path(f'common/{i}_{s}.json')
    dest=Path(f'counter/{i}_{s}.json')
    if not smoke and dest.exists():
        assert e.read(dest)['lock']==e.digest(Path('locked.json'))
        return
    info=e.read(path)
    assert e.digest(path)==e.read(Path('common/seal.json'))[str(path)]
    assert e.digest(path.with_suffix('.pt'))==info['history']
    rows=info['rows']
    records=[]
    for r in rows:
        for item in r['pairs']:
            records.append(dict(index=r['index'],key=r['key'],time=r['time'],head=r['head'],seed=s,
                           selected=item['q']==r['chosen'],relost=r['relost'],original=r['original'],
                           p=r['p'],**item,outputs={}))
    old,g,x0,x,_=inputs(i)['wide']
    history=torch.load(path.with_suffix('.pt'),weights_only=True)
    assert torch.equal(x,history[:,0])
    with track_gga_calls() as calls:
        for arm in ARMS if records else ():
            m=model(arm,s,0) if smoke else load(arm,s,e.read(Path('locked.json')))
            hidden=history_hidden(m,g,old,x0,history,rows)
            for j,row in enumerate(rows):
                items=[r for r in records if r['index']==j]
                if not items:
                    continue
                cut=row['time']
                n=len(items)+1
                live=g.slice([j]*n)
                b=live.effective_h_min().clone()
                for k,w in enumerate(items,1):
                    b[k,[w['p'],w['q']]]=b.new_tensor(w['bb'])
                z=history[j:j+1,cut].repeat(n,1)
                h=hidden[cut][j:j+1].repeat(n,1,1)
                out=state_series(m,replace(live,h_min_node=b),z,h,items,cut,row['head'])
                for r,v in zip(items,out,strict=True):
                    if not smoke and arm=='control':
                        assert abs(v['original']['room'][0]-row['room'])<1e-7
                        if row['relost']:
                            assert not v['original']['ok']
                    r['outputs'][arm]=v
    if smoke:
        print('initial policy replay',i,s,len(records),flush=True)
    else:
        write_result(dest,dict(lock=e.digest(Path('locked.json')),rows=records,shard=i,seed=s,
                               calls=calls.to_dict(),source=e.digest(path)))
        print(dest,len(records),flush=True)


if __name__=='__main__':
    setup()
    if sys.argv[1]=='test':
        audit((86,0,True))
        audit((6,0,True))
    else:
        assert e.digest(Path('common/seal.json'))==e.read(Path('locked.json'))['common']
        jobs=[(i,s,False) for i in range(90) if i%20<10 for s in (0,1)]
        with get_context('fork').Pool(16) as pool:
            pool.map(audit,jobs,chunksize=1)
