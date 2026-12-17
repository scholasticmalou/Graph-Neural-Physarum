"""Exact common-state replays including the directional capacity bound."""
from dataclasses import replace
from types import SimpleNamespace
from multiprocessing import get_context
from pathlib import Path
import sys
import torch
from audit_service_pair import history_hidden,state_series,two_sided
from evaluate_conditional import ARMS,INDEX,load,setup,inputs,locked,digest,e,write_result,track_gga_calls


@torch.no_grad()
def score(job, *, arms=ARMS):
    i,s,smoke=job
    dest=Path(f'swaps/{i}_{s}.json')
    key='smoke' if smoke else digest(Path('locked.json'))
    if dest.exists() and not smoke:
        assert e.read(dest)['lock']==key
        return
    path=Path('common')/dest.name
    assert digest(path)==e.read(Path('common/seal.json'))[str(path)]
    info=e.read(path)
    assert digest(path.with_suffix('.pt'))==info['history']
    history=torch.load(path.with_suffix('.pt'),weights_only=True)
    old,g,x0,x,_=inputs(i)['wide']
    prior=Path('prev/counter')/dest.name
    assert digest(prior)==INDEX['witness']['files'][prior.name]
    records=e.read(prior)['rows']
    with track_gga_calls() as calls:
        for arm in arms if records else ():
            m=load(arm,s,smoke)
            hidden=history_hidden(m,g,old,x0,history,info['rows'])
            for j,row in enumerate(info['rows']):
                items=[r for r in records if r['index']==j]
                if not items:
                    continue
                t=row['time']
                n=len(items)+1
                live=g.slice([j]*n)
                b=live.effective_h_min().clone()
                for k,w in enumerate(items,1):
                    b[k,[w['p'],w['q']]]=b.new_tensor(w['bb'])
                z=history[j:j+1,t].repeat(n,1)
                h=hidden[t][j:j+1].repeat(n,1,1)
                logs=[]
                m.sink=logs.append
                actor=SimpleNamespace(bind_graph=m.bind_graph,service_paths=m.paths)
                out=state_series(actor,replace(live,h_min_node=b),z,h,items,t,row['head'])
                log=logs[int(m.paths.arm=='both')]
                assert float((log['l']-log['l'][0]).abs().max())<1e-9
                for k,(r,v) in enumerate(zip(items,out,strict=True),1):
                    def pair(field):
                        d=log[field][:,r['recv']]-log[field][:,r['give']]
                        return two_sided(float(d[0]),float(d[k]))
                    base,delta=pair('base'),pair('delta')
                    assert not base['changed']
                    l=float(log['l'][0])
                    cap=6*l-(1-l)*abs(base['A'])
                    assert v['score']['margin']<=cap+1e-8
                    assert abs(v['score']['margin']-(base['r']+delta['r']-abs(base['b']+delta['b'])))<1e-10
                    v.update(l=l,cap=cap,limited=cap<=1e-8,base=base,delta=delta)
                    if arm=='direct':
                        alpha=float(log['alpha'][0])
                        rho=float(log['rho'][0])
                        prev=float(h[0,0,-1])
                        assert abs(l-alpha-(1-alpha)*rho*prev)<1e-12
                        assert (log['alpha']-alpha).abs().max()<1e-9
                        v.update(alpha=alpha,prev_l=prev,rho=rho)
                    r['outputs']['direct' if arm=='direct' else 'c'+arm]=v
    if not smoke:
        write_result(dest,dict(lock=key,rows=records,calls=calls.to_dict()))
    print(dest,len(records),flush=True)


if __name__=='__main__':
    setup()
    if sys.argv[1]=='smoke':
        score((86,0,True))
    else:
        assert locked()['common']==digest(Path('common/seal.json'))
        jobs=[(i,s,False) for i in range(90) if i%20<10 for s in (0,1)]
        with get_context('fork').Pool(10) as pool:
            pool.map(score,jobs,chunksize=1)
