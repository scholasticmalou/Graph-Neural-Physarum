"""Verify compensation opportunities on the 63 induced losses, with fixed releases."""
from collections import Counter,defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

from frozen import a,c,e,digest,ROOT,NAME,setup,track_gga_calls
from train import TOL
from summarize import REPAIR,save
sys.path.insert(0,str(REPAIR))
from witness import response,solve_direction
from audit import state


@torch.no_grad()
def verify():
    setup()
    eval_index = e.read(ROOT/'evaluated.json')
    groups = defaultdict(list)
    with (ROOT/(NAME+'_SUBSTITUTE.csv')).open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            if row['induced']=='True':
                groups[int(row['panel']),row['task'],int(row['seed'])].append(row)
    results = []
    for (panel,task,seed),batch in groups.items():
        info = ROOT/'eval'/f'{panel}.json'
        assert digest(info)==eval_index['files'][str(panel)]
        record = next(z for z in e.read(info)['rows'] if z['task']==task and z['seed']==seed)
        path = ROOT/'eval'/record['file']
        assert digest(path)==record['sha']
        raw = dict(np.load(path))
        ids = [int(v['offset']) for v in batch]
        times = [int(v['t'])-1 for v in batch]
        g = c.inputs(panel)[task][1].slice(ids)
        co,top = a.ADAPTER.coordinates(g),a.prepare_topology(g)
        y = torch.tensor(raw['y'][times,0,ids])
        sol,marg,_ = state(g,co,y)
        dp,pk = response(g,co,top,y,sol)
        for j,v in enumerate(batch):
            i,t = ids[j],times[j]
            target,block,k = (int(v[name]) for name in ('user','blocked','partner'))
            idx = np.flatnonzero(top.edge_mask[j].numpy())
            blocked,alt = int(np.where(idx==block)[0][0]),int(np.where(idx==k)[0][0])
            x,Y,z,w = [raw[key][t,mode,i,idx] for key,mode in [('x',0),('y',0),('prior',0),('fixed',1)]]
            lo,hi = co.lower[j].numpy()[idx],co.upper[j].numpy()[idx]
            budget = abs(z-Y).sum()*.5
            assert abs(budget-float(v['amount']))<1.e-10
            floor = np.minimum(Y,z)
            price = max(min(floor/x),max(z/x)*np.exp(-6))
            assert price*x[blocked]<=floor[blocked]+1.e-12 and Y[blocked]==floor[blocked]
            hi = np.minimum(hi,x*price*np.exp(6))
            lo = np.maximum(lo,x*price)
            hi[blocked] = Y[blocked]
            live = top.free[j].numpy()
            current = raw['room'][t,0,i]
            original = raw['coord_room'][t,i]
            assert abs(original[target]-float(v['original']))<1.e-8
            protect = live & (original>=-TOL)
            assert protect[target]
            one = w.copy()
            one[alt] += one[blocked]-Y[blocked]
            one[blocked] = Y[blocked]
            designs = {'partner':one,'original':w}
            for name,users in [('target',np.arange(len(live))==target),('preserve',protect)]:
                J = dp[j].numpy()[:,users,:][:,:,idx].reshape(-1,len(idx))
                val,_,_ = solve_direction(x,Y,z,lo,hi,marg[j].numpy()[:,users].reshape(-1),J,
                                         pk[j].numpy()[idx],budget,'receive')
                if val is not None:
                    designs[name] = val
            row = {**v,'head':e.read(info)['head']}
            for name in ('partner','target','preserve','original'):
                val = designs.get(name)
                ok = val is not None and (name=='original' or (
                    (val<=hi+1.e-10).all() and (val>=lo-1.e-10).all()))
                row[name+'_available'] = bool(ok)
                if not ok:
                    for s in ('safe','protected','whole','gap','kw','earlier'):
                        row[name+'_'+s] = None
                    continue
                if name!='original':
                    assert abs(val[blocked]-Y[blocked])<1.e-10
                assert max(abs(np.minimum(val-Y,0)-np.minimum(z-Y,0)))<1.e-10
                assert abs(abs(val-Y).sum()*.5-budget)<1.e-10
                assert np.ptp(np.log(val/x))<6.+1.e-8
                design = torch.zeros_like(y[j:j+1])
                design[0,idx] = torch.from_numpy(val)
                sub = g.slice([j])
                _,h,pw = state(sub,a.ADAPTER.coordinates(sub),design)
                room = h[0].amin(0).numpy()
                if name=='original':
                    assert abs(room[target]-original[target])<1.e-7
                row.update({name+'_safe':bool(room[target]>=-TOL),
                    name+'_protected':bool((room[protect]>=-TOL).all()),
                    name+'_whole':bool((room[live]>=-TOL).all()),
                    name+'_gap':float(room[target]),name+'_kw':float(pw[0]),
                    name+'_earlier':bool((room[protect|(live&(current>=-TOL))]>=-TOL).all())})
            results.append(row)
    assert len(results)==63
    return results


if __name__=='__main__':
    with track_gga_calls() as count:
        rows = verify()
    stats = {}
    for name in ('partner','target','preserve'):
        stats[name] = {k:sum(bool(q[name+'_'+k]) for q in rows)
                       for k in ('available','safe','protected','earlier','whole')}
    def solved(r):
        return any(r[k+'_protected'] for k in stats)
    kept = [r for r in rows if solved(r)]
    summary = dict(methods=stats,possible=len(kept),graphs=len(set(v['key'] for v in kept)),
                   increased=sum(float(v['after'])>float(v['before'])+1.e-6 for v in kept),
                   power_median=float(np.median([min(float(v[k+'_kw']) for k in stats if v[k+'_protected'])/
                         float(v['baseline'])-1. for v in kept])) if kept else None,
                   calls=count.to_dict(),script=digest(Path(__file__)),table=save('WITNESS',rows))
    (ROOT/(NAME+'_WITNESS.json')).write_text(json.dumps(summary,indent=1))
    print(summary)
