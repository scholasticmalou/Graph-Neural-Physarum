"""Keep separate denominators for shared actions, target users and their downstream signals."""
from pathlib import Path
from statistics import fmean,median
from collections import defaultdict,Counter
import csv
import hashlib
import json
import numpy as np

ROOT=Path(__file__).resolve().parent
NAME='GENFP_OFFPATH_TRANSFER_2026-12-13'
TOL=1e-4
ARMS=('base','random','direct')


def read(path):
    return json.loads(path.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def table(name,rows):
    path=ROOT/(NAME+'_'+name+'.csv')
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return sha(path)


def cluster(rows,fn):
    vals=defaultdict(list)
    for v in rows:
        vals[v['key']].append(fn(v))
    x=[fmean(z) for z in vals.values()]
    sample=np.random.default_rng(191276).choice(x,(5000,len(x))).mean(1)
    return dict(n=len(x),mean=fmean(x),ci=np.quantile(sample,[.025,.975]).tolist())


def overlap(users):
    result={}
    for k in ('count','outside','harm','added','moved'):
        result[k]=sum(v[k] for v in users)
    z=[v for v in users if v['count']]
    for tag in ('reach','stim','visible'):
        row={}
        for k,m in [('n','count'),('all','outside'),('harm','harm'),('add','added'),('move','moved')]:
            den=result[m]
            row[k]=sum(v[tag+'_'+k] for v in users)/den if den else None
        row['any']=sum(v[tag+'_n']>0 for v in z)
        row['peak']=sum(v[tag+'_peak'] for v in z)
        row['mean_share']=fmean(v[tag+'_harm']/v['harm'] for v in z) if z else None
        result[tag]=row
    result['with_harm']=len(z)
    result['silent']=sum(v['source']==0 for v in users)
    return result


def describe(rows,users,full=False):
    if not rows:
        return None
    res=dict(n=len(rows),users=len(users),graphs=len(set(r['key'] for r in rows)),
        amount=median(v['amount'] for v in rows),fraction=median(v['fraction'] for v in rows),
        partial=sum(v['partial'] for v in rows),no_harm=sum(v['original']<=1e-13 for v in rows),
        no_receiver=sum(not v['destinations'] for v in rows),changed=sum(v['amount']>0 for v in rows),
        alternative=sum(v['different']>1e-10 for v in rows),D=overlap(users))
    for k in ARMS:
        user=lambda v:v[k+'_margin']>=-TOL
        rescued=[v for v in users if user(v)]
        changes=[v[k+'_margin']-v['base_margin'] for v in users]
        cost=[100*(v[k+'_power']/v['base_power']-1) for v in rows]
        res[k]=dict(rescued=len(rescued),margin_gain=fmean(changes),median_gain=median(changes),
            improved=sum(x>1e-6 for x in changes),worse=sum(x< -1e-6 for x in changes),
            source_down=sum(v[k+'_source']<v['base_source']-1e-9 for v in rows),
            source_no_rise=sum(v[k+'_inj_delta']<=1e-9 for v in rows),
            injection=fmean(v[k+'_inj_delta'] for v in rows),inj_median=median(v[k+'_inj_delta'] for v in rows),
            full_rescue=sum(v[k+'_all_targets'] for v in rows),ok=sum(v[k+'_ok'] for v in rows),
            traded=sum(v[k+'_harm']>0 for v in rows),harm=sum(v[k+'_harm'] for v in rows),
            harm0=sum(v[k+'_harm0'] for v in rows),helped=sum(v[k+'_helped'] for v in rows),
            new=sum(v[k+'_new'] for v in rows),num=sum(v[k+'_short'] for v in rows),
            power=fmean(cost),power_median=median(cost),gap=fmean(v[k+'_gap'] for v in rows),
            loss=fmean(v[k+'_loss'] for v in rows),
            nontrade=sum(v[k+'_all_targets'] and v[k+'_harm']==0 for v in rows),
            win_all=sum(v[k+'_all_targets'] and v[k+'_harm']==0 and dv<=1e-8
                        and v[k+'_source']<v['base_source']-1e-9 for v,dv in zip(rows,cost)))
    if full:
        for key in ('random','base'):
            res['vs_'+key]=dict(
                target=cluster(users,lambda v:int(v['direct_margin']>=-TOL)-int(v[key+'_margin']>=-TOL)),
                margin=cluster(users,lambda v:v['direct_margin']-v[key+'_margin']),
                inj=cluster(rows,lambda v:v['direct_source']-v[key+'_source']),
                cost=cluster(rows,lambda v:100*(v['direct_power']/v[key+'_power']-1)),
                gap=cluster(rows,lambda v:v['direct_gap']-v[key+'_gap']),
                ok=cluster(rows,lambda v:int(v['direct_ok'])-int(v[key+'_ok'])),
                count=cluster(rows,lambda v:v['direct_short']-v[key+'_short']))
    return res


def main():
    meta=read(ROOT/'done.json')
    assert meta['stamp']['code']==sha(ROOT/'audit_offpath_transfer.py')
    assert meta['stamp']['protocol']==sha(ROOT/(NAME+'.md'))
    acts=[]
    users=[]
    calls=Counter()
    err=0.
    for f,h in sorted(meta['files'].items()):
        path=ROOT/'blocks'/f
        data=read(path)
        assert sha(path)==h and sha(path.with_suffix('.pt'))==data['positions']
        assert data['stamp']==meta['stamp']
        acts.extend(data['decisions'])
        users.extend(data['users'])
        calls.update(data['calls'])
        err=max(err,data['dual'])
    assert len(acts)==720 and len(users)==2655
    groups={}
    for phase,n,m in [('first',176,306),('post',544,2349)]:
        a=[r for r in acts if r['phase']==phase]
        b=[r for r in users if r['phase']==phase]
        assert len(a)==n and len(b)==m and sum(v['targets'] for v in a)==m
        for tag,fn in [('all',lambda v:True),('moved',lambda v:v['amount']>0),
                       ('seed0',lambda v:v['seed']==0),('seed1',lambda v:v['seed']==1),
                       ('R2',lambda v:v['res']==2),('R4',lambda v:v['res']==4)]:
            groups[phase+'_'+tag]=describe(list(filter(fn,a)),list(filter(fn,b)),tag in ('all','moved'))
    dest=ROOT/(NAME+'.json')
    result=dict(source=sha(ROOT/'done.json'),stamp=meta['stamp'],summary=sha(Path(__file__)),
         actions=table('actions',acts),users=table('users',users),calls=calls,dual=err,groups=groups)
    dest.write_text(json.dumps(result,allow_nan=False))
    print('SUMMARIZED',sha(dest),err,dict(calls))


if __name__=='__main__':
    main()
