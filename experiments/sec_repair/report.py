"""Recompute all intervention counts without loading the neural or hydraulic solver."""
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

NAME = 'GENFP_SEC_REPAIR_2026-12-14'
ROOT = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
TOL = 1.e-4


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(name,rows):
    out = ROOT/(NAME+'_'+name+('.csv.gz' if name=='TRIALS' else '.csv'))
    with (gzip.open if name=='TRIALS' else open)(out,'wt',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return sha(out)


def gather():
    store = {}
    ledger = Counter()
    stamps = {}
    hist = Counter()
    for src,sub in [('finished','shards'),('located','location'),('priced','floor')]:
        header = ROOT/(src+'.json')
        stamps[src] = sha(header)
        seal = read(header)
        if sub=='shards':
            assert read(ROOT/'gate.json')['stamp']==seal['stamp']
            for k in ('audit.py','witness.py',NAME+'.md'):
                assert sha(ROOT/k)==seal['stamp'][k]
        else:
            assert sha(ROOT/(sub+'.py'))==seal['code']
        for panel,expected in seal['files'].items():
            f = ROOT/sub/(panel+'.json')
            assert sha(f)==expected
            raw = read(f)
            blob = f.with_suffix('.npz')
            assert sha(blob)==raw['data']
            if sub=='shards':
                assert raw['stamp']==seal['stamp']
            else:
                assert raw['source']==sha(ROOT/('shards' if sub=='location' else 'location')/f.name)
            ledger.update(raw.get('calls',raw.get('ledger',{})))
            z = dict(np.load(blob))
            n = 0
            for j,g in enumerate(raw['cases']):
                idx = g['id']
                if sub=='shards':
                    assert idx not in store
                    store[idx] = {**g,'results':[]}
                case = store[idx]
                if sub in ('location','floor') and not g['initial_ok']:
                    k = 'profile' if sub=='location' else 'floor'
                    case[k] = g[k]
                for v in g['results']:
                    n += 1
                    hist[v['arm']] += 1
                    w,room = z['w'][v['index']],z['room'][v['index']]
                    need = z['users'][j] & (np.maximum.reduce([z[k][j] for k in
                           ('current_room','base_room','actual_room')])>=-TOL)
                    assert np.flatnonzero(need).tolist()==case['protected']
                    assert v['guard']==bool((room[need]>=-TOL).all())
                    assert v['ok']==bool((room[z['users'][j]]>=-TOL).all())
                    assert np.allclose(v['target'],room[case['users']],atol=1.e-9,rtol=0)
                    x,y,w0 = [z[k][j] for k in ('x','base','actual')]
                    assert abs(abs(w-y).sum()*.5-v['amount'])<1.e-10
                    assert abs(abs(w-x).sum()*.5-v['travel'])<1.e-10
                    assert abs(w.sum()-1.)<1.e-10
                    assert abs(z['kw'][v['index']]-v['kw'])<1.e-8
                    if v['arm']!='score':
                        assert abs(v['amount']-case['radius']*v['k'])<2.e-10
                    if v['arm']=='receive' or sub!='shards':
                        assert max(abs(np.minimum(w-y,0.)-np.minimum(w0-y,0.)))<2.e-10
                    if v['arm']=='release':
                        assert max(abs(np.maximum(w-y,0.)-np.maximum(w0-y,0.)))<2.e-10
                    if v['arm']=='ray':
                        assert max(abs(w-y-v['k']*(w0-y)))<2.e-10
                    if v['arm'] in ('limited','power'):
                        assert v['travel']<=case['whole']+2.e-10
                    v.update(sub=sub,pct=100*(v['kw']/case['power']-1),
                             matches=bool(v['travel']<=case['whole']+2.e-10))
                    case['results'].append(v)
            if z:
                assert n==len(z['w'])
    assert len(store)==458 and sum(len(r['users']) for r in store.values())==537
    assert ledger['total_batch_scenarios']==2*(sum(hist.values())+4*458)
    return list(store.values()),dict(hashes=stamps,counts=hist,ledger=ledger)


MODES = ['actual','shrink','boost','ray','score','receive','release','both','limited','power',
         'rank_only','model_order','visible','same_set','exclude_floor','reset',
         'half','double','quad','eight','up_to_one','up_to_two','up_to_four','up_to_eight']


def choose(r,mode):
    h = r['results']
    scales = dict(half=.5,double=2.,quad=4.,eight=8.,both=1.)
    caps = dict(up_to_one=1.,up_to_two=2.,up_to_four=4.,up_to_eight=8.)
    if mode in scales:
        return [v for v in h if v['arm']=='both' and v['k']==scales[mode]]
    if mode in caps:
        return [v for v in h if v['arm']=='both' and v['k']<=caps[mode]]
    if mode in ('shrink','boost'):
        return [v for v in h if v['arm']=='ray' and (v['k']<1 if mode=='shrink' else v['k']>1)]
    return [v for v in h if v['arm']==mode]


def summarize(sub,mode):
    counts = Counter()
    graph = set()
    cost = []
    for r in sub:
        v = choose(r,mode)
        good = [t for t in v if t['guard']]
        counts.update(n=1,eligible=int(bool(v)),target=int(any(min(t['target'])>=-TOL for t in v)),
                      guard=int(bool(good)),whole_ok=int(any(t['ok'] for t in v)),
                      same_move=int(any(t['matches'] for t in good)),
                      power_ok=int(any(t['pct']<=1.e-8 for t in good)),
                      both_ok=int(any(t['matches'] and t['pct']<=1.e-8 for t in good)),
                      power_01=int(any(t['pct']<=.1+1.e-8 for t in good)),
                      power_2=int(any(t['pct']<=2.+1.e-8 for t in good)))
        if good:
            counts['rescued'] += sum(q<-TOL for q in r['actual_gap'])
            graph.add(r['key'])
            cost.append(min(t['pct'] for t in good))
    if cost:
        counts['cost_pct'] = np.quantile(cost,[.1,.5,.9,1.]).tolist()
    return dict(counts,graphs=len(graph))


def win(r,mode):
    return any(z['guard'] for z in choose(r,mode))


def paired(sub,first,second):
    keys = sorted(set(r['key'] for r in sub))
    groups = np.zeros((len(keys),2))
    counts = [0,0,0,0]
    for r in sub:
        a,b = int(win(r,first)),int(win(r,second))
        counts[2*a+b]+=1
        groups[keys.index(r['key'])] += [a-b,1]
    b = np.random.default_rng(1214).choice(len(keys),(5000,len(keys)))
    effects,totals = groups[b].sum(1).T
    return dict(neither=counts[0],second_only=counts[1],first_only=counts[2],both=counts[3],
                pp=100*(counts[2]-counts[1])/len(sub),ci=np.quantile(100*effects/totals,[.025,.975]).tolist())


def main():
    allrows,stats = gather()
    sub = [r for r in allrows if not win(r,'actual')]
    rec = [r for r in sub if win(r,'receive')]
    empty = [r for r in rec if r['profile']['learnt_at_peak']<1.e-9]
    assert len(sub)==390
    assert sum(len(r['users']) for r in rec)>=sum(sum(v<-TOL for v in r['actual_gap']) for r in rec)
    stages = dict(unresolved=sub,all=allrows,initial=[r for r in allrows if win(r,'actual')],
                  receive_success=rec,zero_at_peak=empty)
    for name,attr in [('seed',lambda r:r['seed']),('head',lambda r:r['head']),
                      ('tag',lambda r:r['tag']),('period',lambda r:1 if r['step']==1 else 2 if r['step']<=5 else 3)]:
        for key in sorted({attr(r) for r in sub}):
            stages[name+'_'+str(key)] = [r for r in sub if attr(r)==key]
    stats['groups'] = {name:{k:summarize(g,k) for k in MODES} for name,g in stages.items()}
    stats['compares'] = {a+'_'+b:paired(sub,a,b) for a,b in (
        ('both','ray'),('limited','ray'),('receive','release'),('receive','ray'),
        ('rank_only','model_order'),('receive','rank_only'),('visible','same_set'))}
    failures = np.array([[b,a,z] for r in allrows
                         for b,a,z in zip(r['base_gap'],r['first_order'],r['actual_gap'])])
    b,a,z = failures.T
    stats['direction'] = dict(n=len(z),restored=int((z>=-TOL).sum()),
        first_and_true_better=int(((a>b+1.e-8)&(z>b+1.e-8)).sum()),
        first_and_true_worse=int(((a<b-1.e-8)&(z<b-1.e-8)).sum()),
        different=int(((a-b)*(z-b)<0).sum()))
    stats['availability'] = dict(no_increase=sum(r['limit']<=1.000001 for r in sub),
                     under_two=sum(r['limit']<2.-1e-8 for r in sub),
                     radius_pct=np.quantile([r['radius']*100 for r in sub],[.25,.5,.75]).tolist())
    stats['floor'] = dict(visible=sum(r['profile']['signal'] for r in rec),
          peak_missing=len(empty),at_floor=sum(r['floor']['pinned'] for r in empty),
          positive=sum(r['floor']['relative']>0 for r in empty),
          activated=sum(r['floor']['reset_share']>1.e-9 for r in empty),
          activated_positive=sum(r['floor']['reset_share']>1.e-9 and r['floor']['relative']>0 for r in empty),
          rescued_positive=sum(win(r,'reset') and r['floor']['relative']>0 for r in empty),
          median_slack=float(np.median([r['floor']['slack'] for r in empty])),
          peak_right=sum(r['profile']['rank']==1 for r in rec),
          raw_top=sum(r['floor']['rank']==1 for r in rec),
          medians={k:float(np.median([r['profile'][k] for r in rec]))
                   for k in ('rank','learnt_peak','ref_peak','overlap')})
    cases,targets,steps = [],[],[]
    for r in allrows:
        base = {k:r[k] for k in ('id','key','seed','head','panel','offset','step','tag','radius','whole',
                                   'limit','power','base_power','initial_power')}
        case = dict(**base,targets=len(r['users']),remaining=sum(v<-TOL for v in r['actual_gap']))
        for name in MODES:
            cand = choose(r,name)
            case[name] = int(win(r,name)) if cand else None
        for k in ('profile','floor'):
            for label in sub[0][k]:
                case[k+'_'+label] = r.get(k,{}).get(label)
        cases.append(case)
        for i,j in enumerate(r['users']):
            targets.append(dict(**base,user=j,**{k:r[k][i] for k in ('base_gap','first_order','actual_gap','est_gap','before')}))
        for v in r['results']:
            steps.append(dict(**base,**{k:t for k,t in v.items() if k!='target'},target_min=min(v['target'])))
    stats['tables'] = {name:save(name,data) for name,data in [('CASES',cases),('USERS',targets),('TRIALS',steps)]}
    stats['script'] = sha(Path(__file__))
    (ROOT/(NAME+'.json')).write_text(json.dumps(stats,indent=1,allow_nan=False))
    print('VERIFIED',len(allrows),len(targets),len(steps),stats['direction'],stats['floor'])
    print(stats['compares'])


if __name__=='__main__':
    main()
