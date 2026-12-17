"""Read-only joins against the sealed M scores; graph-clustered paired estimates."""
from pathlib import Path
from collections import Counter, defaultdict
from statistics import median, fmean
import csv
import json
import math
import numpy as np

from audit_service_carry_dag import (ROOT, NAME, RNAME, STAMP, TOL, VAL, sa, e, digest, write_result)

ARMS='NTPR'


def table(tag,rows):
    path=ROOT/(NAME+'_'+tag+'.csv')
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return digest(path)


def ratio(a,b):
    return a/b if b else None


def paired(rows,value):
    by=defaultdict(list)
    for v in rows:
        by[v['key']].append(value(v))
    values=[fmean(v) for v in by.values()]
    if not values:
        return None
    draws=np.random.default_rng(191276).choice(values,(5000,len(values))).mean(1)
    return dict(n=len(rows),graphs=len(by),mean=fmean(values),ci=np.quantile(draws,[.025,.975]).tolist())


def augment(v):
    gaps=v['gap']
    ok=[z<=TOL for z in gaps]
    first=next((i+1 for i,k in enumerate(ok) if k),16)
    lost=any(a and not b for a,b in zip(ok,ok[1:]))
    new=max(v['new_series'])>TOL
    return dict(t1=ok[0],t2=ok[1],t5=ok[4],t10=ok[9],t15=ok[14],ever=any(ok),
        first=first,reset=ok[0] and not ok[1],relost=any(ok) and not ok[-1],lost=lost,
        continuous=any(ok) and not lost,clean=ok[-1] and not new,new=new,new1=v['new_series'][0]>TOL,
        area=sum(gaps),late=sum(gaps[1:]),area_new=sum(v['new_series']),steps=sum(ok),tv_total=sum(v['tv']),
        tv_first=v['tv'][0],tv_late=sum(v['tv'][1:]),terminal=v['kw'][-1],gap15=gaps[-1],
        best=min((p for p,b in zip(v['kw'],ok) if b),default=None))


FLAGS='t1 t2 t5 t10 t15 ever reset relost lost continuous clean new new1'.split()
AMOUNTS='area late area_new steps tv_total tv_first tv_late net gap15 first'.split()


def stats(rows):
    out=dict(n=len(rows),graphs=len(set(v['key'] for v in rows)))
    for k in ARMS:
        items=[v[k] for v in rows]
        out[k]={f:sum(t[f] for t in items) for f in FLAGS}
        out[k].update({f:fmean(t[f] for t in items) for f in AMOUNTS})
        out[k].update(curve=[sum(t['gap'][i]<=TOL for t in items) for i in range(15)],
                      depth=[fmean(t['gap'][i] for t in items) for i in range(15)])
    return out


def compare(rows,k,j,full):
    z={}
    common=[r for r in rows if r[k]['t1'] and r[j]['t1']]
    z['common_t1']=dict(n=len(common),**{key:{f:sum(r[key][f] for r in common)
                        for f in ('reset','lost','t15')} for key in (k,j)})
    for f in ['t1','t15','clean','new','area','late','steps','tv_total','relost','lost','continuous']:
        v=paired(rows,lambda r:r[k][f]-r[j][f]) if full or f in ('t15','area') else None
        if f in FLAGS:
            z[f]=dict(win=sum(r[k][f] and not r[j][f] for r in rows),
                      loss=sum(r[j][f] and not r[k][f] for r in rows),paired=v)
        else:
            z[f]=v
    good=[r for r in rows if r[k]['t15'] and r[j]['t15']]
    if good:
        vals=[math.log(r[k]['terminal']/r[j]['terminal']) for r in good]
        z['kw']=dict(n=len(good),ratio=100*math.expm1(fmean(vals)),
            median=100*math.expm1(median(vals)),paired_log=paired(good,lambda r:math.log(r[k]['terminal']/r[j]['terminal'])))
    for kind,a,b in [('gain',k,j),('reverse',j,k)]:
        part=[r for r in rows if r[a]['t1'] and not r[b]['t1']]
        if part:
            z[kind]=dict(n=len(part),final=Counter(str(int(r[k]['t15']))+str(int(r[j]['t15'])) for r in part),
                 **{i:{f:sum(r[i][f] for r in part) for f in ('t2','t5','t15','lost','clean','continuous')} for i in (k,j)})
    return z


def timing(rows):
    assert len(rows)==3200
    raw=defaultdict(dict)
    exports=[]
    labels=defaultdict(list)
    for v in rows:
        token=v['key'],v['head'],v['seed']
        r=raw[token]
        r.update({k:v[k] for k in ('key','seed','head','size','panel','index','i')})
        assert v['arm'] not in r
        v['new_series']=v.pop('new')
        v.update(augment(v))
        r[v['arm']]=v
        record={k:q for k,q in v.items() if not isinstance(q,(list,dict))}
        for k in ('gap','new','kw','tv'):
            series=v[k] if k!='new' else v['new_series']
            for t,m in enumerate(series,1):
                record[k+str(t) if k!='new' else 'newgap'+str(t)]=m
        record.update({'dag_'+k:q for k,q in v['dag'].items()})
        exports.append(record)
    assert len(raw)==800
    for r in raw.values():
        assert all(k in r for k in ARMS)
        assert max(abs(r[k]['tv_first']-r['T']['tv_first']) for k in 'PR')<1e-8
        for t in ('all','head'+str(r['head']),'seed'+str(r['seed']),r['size'],r['panel']):
            labels[t].append(r)
    groups={k:stats(v) for k,v in labels.items()}
    assert [groups['all'][k]['t1'] for k in ARMS]==[395,419,437,431]
    assert [groups['all']['N'][k] for k in ['t15','clean','relost','reset']]==[629,619,118,37]
    tests={}
    for tag,r in labels.items():
        tests[tag]={k+j:compare(r,k,j,tag=='all') for k,j in ('PN','PT','TN','RT')}
    return dict(data=groups,compare=tests),list(raw.values()),table('wide',exports)


def ranking(score,positive):
    pos=int(positive.sum())
    neg=len(score)-pos
    if not pos or not neg:
        return {}
    order=np.argsort(-score,kind='stable')
    accept=np.r_[np.diff(score[order])!=0,True]
    hits=positive[order].cumsum()[accept]
    fp=(~positive[order]).cumsum()[accept]
    ap=np.dot(np.diff(np.r_[0,hits]),hits/(hits+fp))/pos
    return dict(ap=float(ap),at_cap=int(hits[fp<=neg*.002].max(initial=0)),
                min_fp90=int(fp[hits>=pos*.9].min()))


def binary(score,y,alarm):
    pos=int(y.sum())
    neg=len(y)-pos
    hit=int((y&alarm).sum())
    fp=int((~y&alarm).sum())
    return dict(n=len(y),pos=pos,neg=neg,hit=hit,fp=fp,miss=pos-hit,recall=ratio(hit,pos),
        fpr=ratio(fp,neg),ppv=ratio(hit,hit+fp),**ranking(score,y))


def new_loss(rows):
    out={}
    for h in (0,1):
        r=[v for v in rows if v['head']==h and v['N']['dag']['safe_count']>0]
        assert all(len(set(v[k]['dag']['safe_count'] for k in ARMS))==1 for v in r)
        if not r:
            continue
        g=dict(eligible=len(r),missing=max(v[k]['dag']['missing'] for v in r for k in ARMS),
               max_err=max(v[k]['dag']['err'] for v in r for k in ARMS))
        for arm in ARMS:
            z=[v[arm]['dag'] for v in r]
            y=np.array([v['actual']>TOL for v in z])
            assert sum(y)==sum(v[arm]['new1'] for v in r)
            cells={}
            for k in ('L','C'):
                sc=np.array([v[k] for v in z])
                cells[k]=binary(sc,y,sc>TOL)
                cells[k].update(same=sum(v[k+'_same'] for v in z),
                    top=sum(v[k+'_top'] and v[k]>TOL for v in z),
                    worst=sum(v['actual']>TOL and v[k+'_at']>TOL for v in z))
            bad=[v for v in z if v['actual']>TOL]
            if bad:
                cells['on_lost_user']={f:median(v[f] for v in bad) for f in
                    ('prior','drop','fixed','last','redistribution','actual','C_at')}
            for label,group in [('false',[v for v in z if v['actual']<=TOL and v['C']>TOL]),
                                ('miss',[v for v in z if v['actual']>TOL and v['C']<=TOL])]:
                if group:
                    cells[label]={f:median(v[f] for v in group) for f in ('prior','drop','fixed','redistribution','C','actual')}
            g[arm]=cells
        for arm in ('P','R'):
            z=[v for v in r if not v['T']['new1']]
            y=np.array([v[arm]['new1'] for v in z])
            g['exit_'+arm]={}
            for tag in ('L','C'):
                scores=np.array([v[arm]['dag'][tag] for v in z])
                alarms=np.array([v['T']['dag'][tag]<=TOL for v in z])&(scores>TOL)
                difference=scores-np.array([v['T']['dag'][tag] for v in z])
                g['exit_'+arm][tag]=dict(post=binary(scores,y,scores>TOL),
                    switched=int((y&alarms).sum()),fp_switched=int((~y&alarms).sum()),
                    same=sum(v[arm]['dag'][tag+'_same'] for v in z),
                    top=sum(v[arm]['dag'][tag+'_top'] and v[arm]['dag'][tag]>TOL for v in z),
                    relative=binary(difference,y,difference>0))
            if y.any():
                cases=[v for v in z if v[arm]['new1']]
                g['exit_'+arm]['lost_cases']=dict(
                    true_before=median(v['T']['dag']['actual'] for v in cases),
                    true_after=median(v[arm]['dag']['actual'] for v in cases),
                    score_before=median(v['T']['dag']['C'] for v in cases),
                    score_after=median(v[arm]['dag']['C'] for v in cases),
                    reflow=median(v[arm]['dag']['redistribution'] for v in cases),
                    t15_before=sum(v['T']['t15'] for v in cases),t15_after=sum(v[arm]['t15'] for v in cases))
        out[str(h)]=g
    return out


def key(v):
    return v['key'],int(v['seed']),float(v['level']),int(v['step'])


def intervals(rows):
    # Resample topologies, not the many proposals or alerts within each graph.
    ids,ix=np.unique([r['key'] for r in rows],return_inverse=True)
    B=len(ids)
    w=np.random.default_rng(112917).multinomial(B,np.full(B,1/B),2000)
    def res(z):
        return w @ np.bincount(ix.ravel(),weights=z,minlength=B)
    out={}
    for f,eligible in [('first',[r['first'] for r in rows]),('recall',[r['y'] for r in rows]),
                       ('fpr',[not r['y'] for r in rows])]:
        keep=np.array(eligible)
        n=res(keep)
        scores={k:res(keep&np.array([r[k+'_alarm'] for r in rows])) for k in 'CLM'}
        for k,counts in [*scores.items(),('C-M',scores['C']-scores['M']),('C-L',scores['C']-scores['L'])]:
            out[f+'_'+k]=np.quantile(counts[n>0]/n[n>0],[.025,.975]).tolist()
    return out


def pooled(score,y,first):
    order=np.argsort(-score,kind='stable')
    end=np.r_[np.diff(score[order])!=0,True]
    hits=first[order].cumsum()[end]
    fp=(~y[order]).cumsum()[end]
    return dict(first_cap=int(hits[fp<=(~y).sum()*.002].max(initial=0)),
                min_fp_first_90=int(fp[hits>=.90*first.sum()].min()))


def events(rows):
    main=[v for v in rows if v['eligible']]
    y=np.array([v['y'] for v in main])
    first=np.array([v['first'] for v in main])
    depth=np.array([v['d'] for v in main])
    out=np.array([v['m']>=.02 for v in main])
    results=dict(n=len(main),pos=int(y.sum()),first=int(first.sum()),
                 graphs=len({v['key'] for v in main if v['y']}))
    for k in 'CLM':
        pred=np.array([v[k] for v in main])
        alarm=np.array([v[k+'_alarm'] for v in main])
        summary=binary(pred,y,alarm)
        if first.any():
            summary.update(pooled(pred,y,first))
        for label,take in [('outside',out&y),('deep',depth>=1),('severe',depth>=5),('first',first),
                           ('first_out',first&out),('first_deep',first&(depth>=1)),
                           ('first_out_deep',first&out&(depth>=1)),('repeat',y&~first),
                           ('t2',y&np.array([v['step']==2 for v in main]))]:
            summary[label]=[int((take&alarm).sum()),int(take.sum())]
        results[k]=summary
    return results


def risk_scores(rows):
    assert len(rows)==72000
    keyed={key(v):v for v in rows}
    assert len(keyed)==72000
    with RNAME.with_name(RNAME.stem+'_scores.csv').open() as f:
        for s in csv.DictReader(f):
            v=keyed[key(s)]
            assert float(s['m'])==v['m'] and float(s['d'])==v['d']
            v.update(n=int(s['n']),M=float(s['M']),M_alarm=s['M_alarm']=='True',
                     eligible=v['m']>0,y=v['d']>TOL,C_alarm=v['C']>TOL,L_alarm=v['L']>TOL)
            assert v['eligible']==(s['eligible']=='True') and v['y']==(s['y']=='True')
    episodes=defaultdict(list)
    for v in rows:
        episodes[key(v)[:3]].append(v)
    assert len(episodes)==4800
    count=Counter()
    for ep in episodes.values():
        assert [v['step'] for v in ep]==list(range(1,16))
        t=next((v['step'] for v in ep if v['eligible'] and v['y']),16)
        for v in ep:
            v['first']=v['step']==t
        count['safe' if t==16 else 'danger']+=1
        for k in 'CLM':
            alert=next((v['step'] for v in ep if v['eligible'] and v[k+'_alarm']),16)
            count[k+'_safe_fired']+=int(t==16 and alert<16)
            count[k+'_false_before_first']+=int(t<16 and alert<t)
            count[k+'_first_clean']+=int(t<16 and alert==t)
    for v in rows:
        # Positive excess is a lower bound on compensation at the predicted worst node.
        v['compensation_bound']=max(0.,v['C']-v['d'])
    kept=[v for v in rows if v['eligible']]
    results={'all':events(rows),'episodes':count,'uncertainty':intervals(kept)}
    for field in ('level','seed','n','step'):
        for value in sorted({v[field] for v in rows}):
            results[field+str(value)]=events([v for v in rows if v[field]==value])
    for k in ('all','outside','first','first_deep','deep','safe'):
        z=[v for v in kept if {'all':v['y'],'outside':v['y'] and v['m']>=.02,'first':v['first'],
                    'first_deep':v['first'] and v['d']>=1,'deep':v['d']>=1,'safe':not v['y']}[k]]
        results['C_vs_M_'+k]=Counter(str(int(v['C_alarm']))+str(int(v['M_alarm'])) for v in z)
    assert (results['all']['n'],results['all']['pos'],results['all']['first'])==(71978,583,169)
    assert results['all']['M']['first']==[58,169] and results['all']['M']['fp']==122
    bad=[v for v in kept if not v['y'] and v['C_alarm']]
    for k,z in [('fp',bad),('danger',[v for v in kept if v['y']]),('first_danger',[v for v in kept if v['first']])]:
        results[k+'_profile']=dict(n=len(z),graphs=len({v['key'] for v in z}),
            t=Counter(v['step'] for v in z),severe=sum(v['C']>=5 for v in z),
            depth=sum(v['C']>=1 for v in z),outside=sum(v['m']>=.02 for v in z),
            quantiles=np.quantile([v['C'] for v in z],[.1,.5,.9,.99]).tolist(),
            bound=np.quantile([v['compensation_bound'] for v in z],[.1,.5,.9]).tolist())
    return results,table('risk',rows)


def main():
    gate=e.read(ROOT/'gate.json')
    assert gate['stamp']==STAMP
    blocks={}
    results={}
    for name,ids in [('wide',sa.JOBS),('risk',[f'{i}_{j}' for i,j in VAL])]:
        rows=[]
        calls=Counter()
        for i in ids:
            p=ROOT/name/(str(i)+'.json')
            z=e.read(p)
            assert z['stamp']==STAMP
            blocks[str(p.relative_to(ROOT))]=digest(p)
            calls.update(z['calls'])
            rows.extend(z['rows'])
        if name=='wide':
            data,old,timing_hash=timing(rows)
            results['timing']=data
            results['new']=new_loss(old)
            results['wide_hash']=timing_hash
            results['wide_missing']=sum(r['dag']['missing'] for r in rows)
            results['wide_err']=max(r['dag']['err'] for r in rows)
        else:
            results['risk'],results['risk_hash']=risk_scores(rows)
            results['risk_missing']=sum(v['missing'] for v in rows)
            results['risk_no_merge']=sum(v['multi']==0 for v in rows)
        results[name+'_calls']=calls
    output=dict(stamp=STAMP,blocks=blocks,gate=gate,code=digest(Path(__file__)),**results)
    p=ROOT/(NAME+'.json')
    write_result(p,output)
    print('VERIFIED',len(blocks),digest(p),output['wide_err'],output['wide_missing'],output['risk_missing'])


if __name__=='__main__':
    main()
