"""One result ledger for representation changes and native-size runs."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median, fmean
import math
import csv
import json
import numpy as np

ROOT=Path(__file__).resolve().parent
NAME='GENFP_SERVICE_RESOLUTION_2026-12-13'
TOL=1e-4


def sha(p):
    import hashlib
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def table(tag,rows):
    p=ROOT/(NAME+'_'+tag+'.csv')
    keys=list(dict.fromkeys(k for v in rows for k in v))
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    return sha(p)


def cluster(rows,field,log=False):
    d=defaultdict(list)
    for v in rows:
        x=v[field]
        if x is not None:
            d[v['key']].append(x)
    if not d:
        return None
    values=np.array([fmean(z) for z in d.values()])
    draws=np.random.default_rng(191276).choice(values,(5000,len(d))).mean(1)
    q=np.quantile(draws,[.025,.975])
    point=values.mean()
    if log:
        point=100*math.expm1(point)
        q=100*np.expm1(q)
    return dict(estimate=float(point),ci=q.tolist(),graphs=len(d))


def stats(z):
    ok=[v>=-TOL for v in z['room'][1:]]
    hit=next((i+1 for i,v in enumerate(ok) if v),None)
    best=min((v for v,b in zip(z['power'][1:],ok) if b),default=None)
    up=any(v>0 for v in z['gate'])
    last=z['power'][-1]
    rebound=100*(last/best-1) if best and ok[-1] else None
    info=dict(first=ok[0],t5=ok[4],ok=ok[-1],ever=hit is not None,
              clean=ok[-1] and not any(z['new']),new=any(z['new']),active=up,hit=hit,
              relost=any(ok) and not ok[-1],reopened=any(i and not j for i,j in zip(ok,ok[1:])),
              gap0=max(-z['room'][0],0.),gap15=max(-z['room'][-1],0.),
              area=sum(max(0.,-v) for v in z['room'][1:]),initial=z['power'][0],last=last,
              best=best,rebound=rebound,ratio=last/z['power'][0],total=sum(z['moves']),
              worst=min(z['room'][1:]),finish=z['room'][-1],net=z['net'])
    for kind in ('room','power','gate','moves'):
        info.update({kind+str(i):q for i,q in enumerate(z[kind])})
    info.update({k:v for k,v in z.items() if not isinstance(v,list)})
    return info


def summary(rows):
    out=dict(n=len(rows),graphs=len({r['key'] for r in rows}))
    for k in ('first','t5','ok','ever','clean','new','relost','reopened','active'):
        out[k]=sum(v[k] for v in rows)
    for k in ('area','gap0','gap15','total','net','initial','last','finish','first_delta','drift',
              'own','same_h','same_demand','segment_score_range','resistance_mean','resistance_max',
              'initial_bad','pipes','branches','loops','max_hops','mean_hops','users','rebound'):
        data=[v[k] for v in rows if v.get(k) is not None]
        if data:
            out[k]=dict(mean=fmean(data),median=median(data),p90=float(np.quantile(data,.9)),max=max(data))
    ratios=[v['ratio'] for v in rows if v['ok']]
    if ratios:
        out['ratio']=dict(geomean=math.exp(fmean(map(math.log,ratios))),median=median(ratios))
    out['rebound2']=sum(v['rebound'] is not None and v['rebound']>2 for v in rows)
    out['curve']=[sum(v['room'+str(i)]>=-TOL for v in rows) for i in range(1,16)]
    if 'paired_ok' in rows[0]:
        out.update(gain=sum(v['paired_ok']>0 for v in rows),lost=sum(v['paired_ok']<0 for v in rows),
                   common=sum(v['log_ratio'] is not None for v in rows),
                   over2=sum(v['log_ratio'] is not None and math.expm1(v['log_ratio'])>.02 for v in rows),
                   under2=sum(v['log_ratio'] is not None and math.expm1(v['log_ratio'])<-.02 for v in rows),
                   median_pct=median([100*math.expm1(v['log_ratio']) for v in rows if v['log_ratio'] is not None] or [0.]))
        for k in ('paired_ok','paired_clean','paired_area','log_ratio','flat_ratio','within_ratio','flat_ok'):
            if k in rows[0]:
                out[k]=cluster(rows,k,k.endswith('ratio'))
    return out


def resolution():
    header=read(ROOT/'resolution_done.json')
    assert header['stamp']['code']==sha(ROOT/'audit_service_resolution.py')
    assert header['stamp']['plan']==sha(ROOT/(NAME+'.md'))
    combined=[]
    tests=Counter()
    calls=Counter()
    groups=defaultdict(list)
    for name,value in sorted(header['files'].items()):
        path=ROOT/'resolution'/name
        assert sha(path)==value
        block=read(path)
        assert block['stamp']==header['stamp']
        tests |= Counter(block['checks'])
        calls.update(block['calls'])
        for v in block['rows']:
            tag=v['task']
            meta={k:w for k,w in v.items() if k!='arms'}
            base=stats(v['arms']['base'])
            for arm,z in v['arms'].items():
                out=stats(z)
                good=out['ok'] and base['ok']
                out.update(arm=arm,paired_ok=out['ok']-base['ok'],paired_clean=out['clean']-base['clean'],
                           log_ratio=math.log(out['last']/base['last']) if good else None,
                           paired_area=out['area']-base['area'],**meta)
                if arm.startswith('free'):
                    both=good and z['flat_room']>=-TOL
                    out.update(flat_ok=int(z['flat_room']>=-TOL)-out['ok'],
                        flat_ratio=math.log(z['flat_power']/base['last']) if both else None,
                        within_ratio=math.log(out['last']/z['flat_power']) if both else None)
                combined.append(out)
                for label in ('all','head'+str(v['head']),v['size'],'seed'+str(v['seed'])):
                    groups[tag+'/'+label+'/'+arm].append(out)
    assert len(combined)==2400
    return dict(checks=tests,calls=calls,groups={k:summary(v) for k,v in groups.items()},
                table=table('split',combined),seal=sha(ROOT/'resolution_done.json'))


def sizes():
    finished=read(ROOT/'scale_done.json')
    index=read(ROOT/'scale_lock.json')
    assert finished['seal']==sha(ROOT/'scale_lock.json') and index['code']==sha(ROOT/'screen_service_scale.py')
    assert index['prior']==sha(ROOT/'resolution_done.json')
    groups=defaultdict(list)
    records=[]
    calls=Counter()
    for key,value in sorted(finished['files'].items()):
        p=ROOT/'scale'/key
        block=read(p)
        assert sha(p)==value and block['lock']==finished['seal']
        calls.update(block['calls'])
        for v in block['rows']:
            z=stats(v.pop('out'))
            z.update(v)
            z['log_cost']=math.log(z['ratio']) if z['ok'] else None
            records.append(z)
            labels=['all','R'+str(v['reservoirs']),'H'+str(v['head']),'seed'+str(v['seed']),
                    f"R{v['reservoirs']}H{v['head']}"]
            if v['task']=='wide' and v['initial_bad']>=.8:
                labels.append('wide80')
            for tag in labels:
                groups[f"{v['nodes']}/{v['task']}/{tag}"].append(z)
    assert len({r['key'] for r in records})==80
    assert sum(r['task']=='nominal' for r in records)==640
    for n in [22,42,80,160,352]:
        for task in ('nominal','tight','wide'):
            expected=sum(16 if task=='nominal' else v['counts'][task] for v in index['records'].values()
                         if v['path'].startswith(str(n)+'_'))*2
            assert len(groups[f'{n}/{task}/all'])==expected
    stats_by_group={}
    for k,rows in groups.items():
        if rows:
            rec=summary(rows)
            rec['paired']={f:cluster(rows,f) for f in ('ok','clean','new','area')}
            rec['log_cost']=cluster(rows,'log_cost')
            stats_by_group[k]=rec
    return dict(calls=calls,groups=stats_by_group,table=table('size',records),
                seal=sha(ROOT/'scale_done.json'),counts=Counter(v['task'] for v in records))


if __name__=='__main__':
    import sys
    data=dict(code=sha(Path(__file__)),split=resolution())
    if sys.argv[1]=='full':
        data['size']=sizes()
    p=ROOT/(NAME+'.json')
    p.write_text(json.dumps(data,allow_nan=False))
    print('CHECKED',list(data),sha(p))
