"""Aggregate the frozen S/O diagnostic. Each bootstrap draw resamples entire base graphs."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median
import csv
import hashlib
import json

import numpy as np

ROOT=Path(__file__).resolve().parent
NAME='GENFP_SERVICE_ALLOCATION_2026-12-13'
TOL=1e-4


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def table(suffix, rows):
    with (ROOT/f'{NAME}_{suffix}.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired(rows, value):
    groups=defaultdict(list)
    for r in rows:
        groups[r['key']].append(value(r))
    means=[fmean(values) for values in groups.values()]
    boot=np.random.default_rng(191276).choice(means,(5000,len(means))).mean(1)
    return dict(mean=fmean(means),n=len(means),ci=np.quantile(boot,[.025,.975]).tolist())


def delivery(rows):
    data=dict(n=len(rows),graphs=len({v['key'] for v in rows}),cells={},contrasts={},effects={})
    for key in rows[0]['cells']:
        cells=[v['cells'][key] for v in rows]
        failures=[v['gap'] for v in cells if not v['ok']]
        data['cells'][key]=dict(ok=sum(v['ok'] for v in cells),cured=sum(v['old']<=TOL for v in cells),
            new=sum(v['fresh']>TOL for v in cells),deep=sum(x>=1 for x in failures),
            failure=median(failures) if failures else None,mean=fmean(v['gap'] for v in cells),
            tv=median(v['tv'] for v in cells))
    for left,right in [('OO','SS'),('OO','SO'),('OS','SS'),('O','S'),('SO','SS'),('OS','OO'),
                        ('S','SS'),('Sin','S'),('Sout','S'),('Oin','O'),('Oout','O'),('Sin','Sout'),('smallO','smallS'),('smallS','S'),('smallO','O')]:
        def delta(row):
            return row['cells'][left]['ok']-row['cells'][right]['ok']
        comp=dict(win=sum(delta(v)>0 for v in rows),lose=sum(delta(v)<0 for v in rows),
                  gap_lower=sum(v['cells'][left]['gap']<v['cells'][right]['gap']-1e-6 for v in rows))
        comp['gap_diff']=fmean(v['cells'][left]['gap']-v['cells'][right]['gap'] for v in rows)
        if len(rows)>=150:
            comp['paired']=paired(rows,delta)
            comp['gap_ci']=paired(rows,lambda v:v['cells'][left]['gap']-v['cells'][right]['gap'])
        data['contrasts'][left+'-'+right]=comp
    for side in ('O','S'):
        acc=[v['account'][side] for v in rows]
        data['effects'][side]={k:dict(median=median(z[k] for z in acc),mean=fmean(z[k] for z in acc),
                    pos=sum(z[k]>1e-6 for z in acc),neg=sum(z[k]<-1e-6 for z in acc))
          for k in acc[0] if k not in ('p','scenario','best','worst','error')}
    data['coverage']={k:dict(median=median(v['info'][k] for v in rows),mean=fmean(v['info'][k] for v in rows))
                      for k in ('Sin','Sout','Oin','Oout')}
    return data


def label(r, field):
    a=r[field]
    return 'correct' if a['correct'] else 'bias' if a['right'] else 'other'


def witness(rows):
    if not rows:
        return None
    yes=[v for v in rows if v['score']['correct']]
    res=dict(n=len(rows),graphs=len({r['key'] for r in rows}),states=len({(r['i'],r['index'],r['seed']) for r in rows}),
             right=sum(r['score']['right'] for r in rows),correct=len(yes),bias=median(abs(r['score']['b']) for r in rows),
             response=median(r['score']['r'] for r in rows),margin=median(r['score']['margin'] for r in rows),
             inner=sum(r['inner'] for r in rows),projected=sum(r['projected']['correct'] for r in rows),
             directed=sum(r['directed'] for r in rows),right_missed=sum(label(r,'score')=='bias' for r in rows),
             correct_inner=sum(v['inner'] for v in yes),
             same_sign_move=sum(any(z[0]*z[1]>0 for z in r['moves']) for r in yes),
             two_add=sum(any(min(z)>0 for z in r['moves']) for r in yes),
             two_release=sum(any(max(z)<0 for z in r['moves']) for r in yes))
    if rows[0]['arm']=='S':
        res.update(gate=median(v['gate'] for v in rows),pure=sum(v['pure']['correct'] for v in rows),
                   gate_high=sum(v['gate']>=.99 for v in rows),base_changed=sum(v['base']['changed'] for v in rows))
    for key in ('native','ray'):
        rr=[v[key] for v in rows]
        res[key]={k:sum(v[k] for v in rr) for k in ('user','system','joint','cross')}
        res[key].update(improved=sum(v['joint'] and not v['cross'] for v in rr),
                        harmed=sum(v['cross'] and not v['joint'] for v in rr),
                        dp=median(v['dp'] for v in rr),dq=median(v['dq'] for v in rr),
                        worst=median(min(v['dp'],v['dq']) for v in rr),
                        wrong_pair_user=sum(v[key]['user'] and not v['score']['correct'] for v in rows))
    fixed=[v['ray'] for v in rows if not v['ray']['p_change'] and not v['ray']['q_change'] and v['ray']['user']]
    res['sources']=dict(n=len(fixed))
    for f in ('pair','near','other'):
        if fixed:
            v=[(r['p_'+f]+r['q_'+f])*.5 for r in fixed]
            res['sources'][f]=dict(mean=fmean(v),median=median(v),
                dominant=sum(x>max((r['p_'+k]+r['q_'+k])*.5 for k in ('pair','near','other') if k!=f)
                              for r,x in zip(fixed,v)))
    if len(rows)>100:
        res['paired']={k:paired(rows,lambda r:r['ray'][k]) for k in ('system','user','joint')}
        res['paired']['correct']=paired(rows,lambda r:r['score']['correct'])
        res['paired']['joint_gain']=paired(rows,lambda r:r['ray']['joint']-r['ray']['cross'])
    return res


def main():
    seal=read(ROOT/'cases.json')
    pre={(i,s,j): (key,g) for i,s,j,key,g in seal['cases']}
    code=digest(ROOT/'audit_service_allocation.py')
    lock=digest(ROOT/'cases.json')
    assert read(ROOT/'gate.json')==dict(code=code,seal=lock)
    assert digest(ROOT/(NAME+'.md'))==seal['inputs']['protocol']
    wide=[]
    bypair=[]
    hashes={}
    calls={k:Counter() for k in ('wide_calls','swap_calls')}
    systems=0
    for i in range(90):
        if i%20>=10:
            continue
        path=ROOT/f'block{i}.json'
        raw=read(path)
        assert raw['code']==code and raw['lock']==lock and raw['edges']==digest(path.with_suffix('.pt'))
        hashes[path.name]=digest(path)
        systems+=raw['secant_systems']
        for tag in calls:
            calls[tag].update(raw[tag])
        for v in raw['rows']:
            key,group=pre.pop((i,v['seed'],v['index']))
            assert key==v['key']
            assert (group in ('both','O'))==v['cells']['OO']['ok']
            assert (group in ('both','S'))==v['cells']['SS']['ok']
            v['group']=group
            c=v['cells']
            v['small_O']=c['OO'] if c['OO']['tv']<c['SS']['tv'] else c['OS']
            v['small_S']=c['SO'] if c['OO']['tv']<c['SS']['tv'] else c['SS']
            c.update(smallO=v['small_O'],smallS=v['small_S'])
            wide.append(v)
        bypair+=raw['pairs']
    assert not pre and len(wide)==800 and len(bypair)==3484
    bykey=lambda v: (v['i'],v['seed'],v['key'],v['time'],v['p'],v['q'],v['recv'],v['give'])
    paired_rows={bykey(v):v for v in bypair if v['arm']=='O'}
    assert len(paired_rows)==1742 and set(paired_rows)=={bykey(v) for v in bypair if v['arm']=='S'}
    groups=dict(all=wide)
    for r in wide:
        c=r['cells']
        for tag in (r['group'],'seed'+str(r['seed']),'head'+str(r['head']),r['tag'],r['size'],
                    'ray_'+str(int(c['O']['ok']))+str(int(c['S']['ok']))):
            groups.setdefault(tag,[]).append(r)
    hist={tag:delivery(rows) for tag,rows in groups.items()}
    cross={}
    for part in ('inner','fifth','other'):
        for arm in 'OS':
            rows=[v for v in bypair if v['panel']==part and v['arm']==arm]
            key=part+'_'+arm
            cross[key]=witness(rows)
            for name,subset in [('strict',[v for v in rows if v['strict']]),
                                ('high',[v for v in rows if (v['gate'] or 0)>=.99]),
                                ('seed0',[v for v in rows if v['seed']==0]),
                                ('seed1',[v for v in rows if v['seed']==1])]:
                if subset:
                    cross[key+'_'+name]=witness(subset)
            if arm=='S' and part!='other':
                for field in ['user','joint','system']:
                    cross[key]['difference_'+field]=paired(rows,lambda r:
                        r['ray'][field]-paired_rows[bykey(r)]['ray'][field])
    cells=[]
    for r in wide:
        rec={k:r[k] for k in ('i','seed','head','index','tag','group','key','size')}
        for group in ('cells','account'):
            for arm,stats in r[group].items():
                rec.update({arm+'_'+k:v for k,v in stats.items()})
        rec.update(r['info'])
        cells.append(rec)
    table('first',cells)
    detail=[]
    for r in bypair:
        record={k:r[k] for k in ('i','seed','index','time','key','panel','arm','head','p','q','recv','give',
                                  'strict','inner','directed','gate','size')}
        for field in ('score','projected','ray','native'):
            record.update({field+'_'+k:v for k,v in r[field].items()})
        for field in ('pure','base'):
            for k in ('A','B','r','b','margin','correct'):
                record[field+'_'+k]=(r[field] or {}).get(k)
        for j in (0,1):
            record['tv'+str(j)]=r['tv'][j]
            record['offset'+str(j)]=r['tau_minus_center'][j]
            record['du'+str(j)],record['dv'+str(j)]=r['moves'][j]
        detail.append(record)
    table('swaps',detail)
    err=max(max(v['account'][k]['error'] for v in wide for k in 'OS'),
            max(v['ray'][k+'_error'] for v in bypair for k in 'pq'))
    diff=max(abs(c[a]['tv']-c[b]['tv']) for c in (v['cells'] for v in wide)
             for a,b in [('OO','SO'),('SS','OS'),('O','S'),('O','Oin'),('S','Sin'),('O','Oout'),('S','Sout')])
    report=dict(seal=lock,inputs=seal['inputs'],hashes=hashes,code=code,summary=digest(Path(__file__)),
                tables={k:digest(ROOT/f'{NAME}_{k}.csv') for k in ('first','swaps')},
                systems=systems,calls=calls,max_error=err,max_tv_diff=diff,
                wide=hist,swap=cross)
    out=ROOT/(NAME+'.json')
    out.write_text(json.dumps(report,allow_nan=False))
    print('VERIFIED',len(wide),len(bypair),diff,err,systems,digest(out))


if __name__=='__main__':
    main()
