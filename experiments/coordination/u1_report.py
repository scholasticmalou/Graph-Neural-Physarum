"""Cross-check the common actor against archived same-case development panels."""
import csv
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from .wireless_external import sha, PINS
from .c6_report import PANEL,quantities,summarize

ROOT=Path('archive/genfp_unified_20261218')
BASE=ROOT.parent/'genfp_baseline_coverage_20261217'


def radio():
    gate=json.loads((ROOT/'binding.json').read_text())
    assert gate['panel']==PINS['fresh']==sha(PANEL)
    assert gate['sha']==sha(ROOT/'binding.npz')
    batch=np.load(PANEL)
    arrays=np.load(ROOT/'binding.npz')
    model=np.load(ROOT/'wireless.npz')
    report={}
    for i,mode in enumerate(gate['modes']):
        values=[]
        for seed in range(2):
            r=arrays[f'{mode}_{seed}']
            key=('full' if mode=='correct' else mode)+f'_{seed}'
            if key in model:
                np.testing.assert_allclose(r,model[key],rtol=0,atol=1e-9)
            values.append(summarize(quantities(r,batch['stage'],batch['feasible'])))
        info={k:(values[0][k]+values[1][k])/(1 if isinstance(values[0][k],int) else 2)
              for k in values[0]}
        if i:
            v=np.stack([arrays[f'prefix_{j}'][batch['stage']==0,:,i-1] for j in (0,1)])
            info['equal_delta']=(v[:,:,:,0]-v[:,:,:,1]).mean((0,1,2)).tolist()
        report[mode]=info
    return report


def lp(folder):
    ref=np.load(BASE/'lp_solutions.npz')
    report={}
    for task in ('packing','covering'):
        sign=1 if task=='packing' else -1
        for name,points in np.load(folder/(task+'.npz')).items():
            gaps=[]
            for j,x in enumerate(points):
                tag=f'{task}/{j:03d}'
                a=ref[tag+'/A']
                opt=ref[tag+'/x'].sum()
                assert x.min()>=0 and not x[:,a.shape[1]:].any()
                assert (sign*(x[:,:a.shape[1]]@a.T-1)).max()<1.e-7
                gaps.append(sign*(1-x.sum(1)/opt))
            g=np.array(gaps)
            assert g.shape==(100,16) and g.min()>=-1.e-7
            report[task+'_'+name]=dict(mean=float(g.min(1).mean()),last=float(g[:,-1].mean()),
                within10=int((g.min(1)<=.1).sum()),within5=int((g.min(1)<=.05).sum()))
    return report


def transport(folder,kinds=('power','function','micro')):
    lookup={}
    with (BASE/'ledger.csv').open() as f:
        for row in csv.DictReader(f):
            if row['phase']=='public' and row['cap']=='16':
                lookup[row['case'],row['method'],row['seed']]=row
    result=defaultdict(list)
    for seed in (0,1):
        for kind in kinds:
            name=f'{kind}_{seed}'
            meta=json.loads((folder/(name+'.json')).read_text())
            assert sha(folder/(name+'.pt'))==meta['sha']
            with np.load(folder/(name+'.npz')) as data:
                for key in data.files:
                    if not key.endswith('/j'):
                        continue
                    group,block,mode,_=key.split('/')
                    j,m,success,x=[data[key[:-1]+f] for f in ('j','m','success','x')]
                    assert j.shape[1]==16 and np.isfinite(j).all() and np.isfinite(m).all()
                    assert np.isfinite(x).all() and np.max(np.abs(x.sum(2)-1))<=1e-9
                    for i in range(len(j)):
                        case=f'{group}/{block}/{i}'
                        row=lookup[case,'shared-v1',str(seed)]
                        task=row['task']
                        good=m[i]>=0
                        assert bool(good[0])==(row['initial']=='True')
                        val=j[i,good].min() if good.any() else None
                        result[task,mode,seed].append((case,good.any(),success[i].any(),val,success[i,-1],
                            int(np.argmax(success[i])) if success[i].any() else -1))
    summary={}
    for (task,mode,seed),items in result.items():
        assert len(set(r[0] for r in items))==len(items)
        item=dict(n=len(items),ok=sum(int(t[1]) for t in items),success=sum(int(t[2]) for t in items),
                  last=sum(int(t[4]) for t in items))
        for method in ('MD','shared-v1','FSNet','PDL','BT','elastic-SQP'):
            diffs=[]
            wins=[]
            for case,ok,_,v,*rest in items:
                r=lookup.get((case,method,str(seed)),lookup.get((case,method,'-')))
                if r is None:
                    continue
                wins.append(r['success']=='True')
                if ok and r['ok']=='True':
                    cost=float(r['cost'])
                    diffs.append(v-cost if task.startswith('L-function') else v/cost-1.)
            if wins:
                assert len(wins)==len(items)
                item[method]=[sum(wins),len(diffs),float(np.mean(diffs)) if diffs else None,
                              sum(int(t<0) for t in diffs)]
        summary[f'{task}_{mode}_{seed}']=item
    return summary


if __name__=='__main__':
    results=dict(wireless=radio(),lp=lp(ROOT),transport=transport(ROOT))
    (ROOT/'summary.json').write_text(json.dumps(results,indent=2,allow_nan=False))
    for name,row in results['transport'].items():
        if 'full' in name:
            print(name,row['success'],row['n'],row.get('MD'),row.get('shared-v1'))
