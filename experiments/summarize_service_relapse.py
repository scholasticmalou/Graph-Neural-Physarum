"""Paired statistics and auditable rows. Reporting only, never loads a learned predictor."""
import csv
import json
import math
import hashlib
from collections import Counter,defaultdict
from pathlib import Path
from statistics import median,fmean

import numpy as np

ROOT=Path(__file__).resolve().parent
NAME='GENFP_SERVICE_RELAPSE_2026-12-13'
TOL=1e-4


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def table(label,rows):
    names=list(dict.fromkeys(k for v in rows for k in v))
    path=ROOT/f'{NAME}_{label}.csv'
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,names)
        writer.writeheader()
        writer.writerows(rows)
    return sha(path)


def state(v):
    return v['key'],v['seed'],v['res']


def case_id(v):
    return state(v)+(v['user'],)


def cluster(rows,fn):
    z=defaultdict(list)
    for v in rows:
        q=fn(v)
        if q is not None:
            z[v['key']].append(q)
    if not z:
        return None
    x=[fmean(a) for a in z.values()]
    samples=np.random.default_rng(191276).choice(x,(5000,len(x))).mean(1)
    return dict(mean=fmean(x),graphs=len(z),ci=np.quantile(samples,[.025,.975]).tolist())


def moments(entries,fields):
    ans={}
    for k in fields.split():
        vals=[v[k] for v in entries if v.get(k) is not None]
        if vals:
            ans[k]=dict(n=len(vals),median=median(vals),mean=fmean(vals),
                        pos=sum(v>1e-10 for v in vals),neg=sum(v< -1e-10 for v in vals))
    return ans


def identity(v,label):
    drop=v['C']+v['Z']+v['switch']
    assert abs(drop-(v['room']-v['room1']))<1e-6
    assert abs(v['cross']+v['loop']-v['Z'])<1e-6
    assert abs(v['on']+v['off']-v['drop'])<1e-6
    assert abs(v['dsource']-v['d_customers']-v['net_cross'])<1e-8
    assert v['stuck']==(v['start_top'] and v['end_top'])
    if label=='onset':
        assert v['room']>=-TOL and v['room1']< -TOL
    if label=='posts':
        assert v['gate']==1 and v['room']< -TOL


def describe(rows):
    if not rows:
        return dict(n=0)
    out=dict(n=len(rows),graphs=len({v['key'] for v in rows}),users=len({case_id(v) for v in rows}),
             trajectories=len({state(v) for v in rows}),decisions=len({state(v)+(v['t'],) for v in rows}),
             times=Counter(v['t'] for v in rows))
    out.update(moments(rows,'room room1 drop net_drop C Z C_near C_far withdrawal addition cross loop on off off_take off_add '
        'mix_delta mix_head dsource high low d_customers net_cross low_before low_after absorbed Klen nearest '
        'supply supply_rel main_dx main_step main_centered main_price tau_gap rank weighted_path flow_weighted weighted_near weighted_far '
        'local direct_raw direct_solo direct_dU direct_dz direct_slope far_raw far_solo far_dU far_dz far_slope path_top peak_height gate'))
    flags=dict(locked=lambda v:v['gate']==1,above=lambda v:v['main_price']>0,high_only=lambda v:v['high']>=1-1e-8,
            price_cut=lambda v:v['main_centered']>0 and v['main_price']<=0 and v['main_dx']<-1e-10,
            own_shift=lambda v:v['dsource']>1e-9,cust_dominant=lambda v:v['d_customers']>abs(v['net_cross']),
            no_transfer=lambda v:abs(v['net_cross'])<1e-9,cross_dominant=lambda v:abs(v['cross'])>abs(v['loop']),
            primary_Z=lambda v:v['worse'] and v['Z']>v['C'],sufficient_Z=lambda v:v['Z']+v['switch']>v['room']+TOL,
            sufficient_C=lambda v:v['C']+v['switch']>v['room']+TOL,
            sufficient_cross=lambda v:v['cross']+v['switch']>v['room']+TOL,
            onpath_up=lambda v:v['supply']>1e-10, onpath_down=lambda v:v['supply']< -1e-10,
            spare_down=lambda v:v['main_dx']<-1e-10 and v['main_centered']<=0,
            near_zero=lambda v:abs(v['supply'])<=1e-10)
    for flag in ('stuck','start_top','end_top','end_bottom','main_inner','direct_all','path_all',
            'path_end_all','restored','improved','worse','mixed','single','extremes','source_changed',
            'watershed','switched'):
        flags[flag]=lambda v,flag=flag:v[flag]
    out['counts']={k:sum(f(v) for v in rows) for k,f in flags.items()}
    if len(rows)>=150:
        out['cluster']={k:cluster(rows,flags[k]) for k in
              ('stuck','path_all','high_only','cust_dominant','cross_dominant','onpath_down','primary_Z')}
        groups=defaultdict(list)
        for v in rows:
            groups[case_id(v)].append(v)
        out['user_mean']={k:fmean(fmean(flags[k](v) for v in group) for group in groups.values())
                          for k in ('stuck','worse','path_all','onpath_down','primary_Z')}
    return out


def matches(rows,k,limit):
    pairs=[v for v in rows if k in v and v[k]['match_distance']<=limit]
    if not pairs:
        return dict(n=0)
    controls=[v[k] for v in pairs]
    out=dict(n=len(pairs),controls=len({state(v)+(v['t'],v[k]['user']) for v in pairs}),
             graphs=len({v['key'] for v in pairs}),distance=median(v['match_distance'] for v in controls))
    for col in ('room','room1','C','Z','drop','supply','nearest','high','mixed','cross','dsource','stuck','path_all'):
        out[col]=dict(case=median(v[col] for v in pairs),reference=median(v[col] for v in controls),
                 paired=cluster(pairs,lambda v:v[col]-v[k][col]))
    out.update(positive_Z=sum(v['Z']>v[k]['Z'] for v in pairs),
               same_head=sum(v['dom_head']==v[k]['dom_head'] for v in pairs),
               high_target=sum(v['high']>1-1e-8 for v in pairs),high_control=sum(v['high']>1-1e-8 for v in controls))
    return out


def t1(z):
    controls={state(v):v for v in z if v['task']=='tight'}
    wide=[v for v in z if v['task']=='wide']
    assert len(controls)==len(wide)==64
    out={}
    for tag,select in [('all',wide),('few',[v for v in wide if v['failed']>0]),('zero',[v for v in wide if not v['failed']])]:
        a=[controls[state(v)] for v in select]
        keys='min p10 median mean zero_one thin tail failed G0 G1 G2 G3 g norm case_H case_room case_threshold'
        out[tag]=dict(n=len(select),tight=moments(a,keys),wide=moments(select,keys))
        out[tag]['delta']={k:cluster(select,lambda v:v[k]-controls[state(v)][k] if k in v and k in controls[state(v)] else None)
                           for k in keys.split()}
    return out


def actions(rows,events):
    result=dict(n=len(rows),graphs=len({v['key'] for v in rows}),changed=sum(v['shift']>1.e-10 for v in rows))
    for side in ('ref_','alt_'):
        result[side]={k:sum(v[side+k] for v in rows) for k in ('ok','new','remain','total')}
    for field in ('gap','affected','power','net_in','remain','new'):
        def change(v):
            a,b=v['alt_'+field],v['ref_'+field]
            return 100*(a/b-1) if field=='power' else a-b
        result[field]=dict(mean=fmean(change(v) for v in rows),median=median(change(v) for v in rows),
                           paired=cluster(rows,change))
    arm=rows[0]['arm']
    case=[v for v in events if arm+'_alt' in v]
    if case:
        d=lambda v:v[arm+'_alt']-v[arm+'_ref']
        result['focus']=dict(n=len(case),recovered=sum(v[arm+'_alt']>=-TOL for v in case),
            orig=sum(v[arm+'_ref']>=-TOL for v in case),mean=fmean(map(d,case)),median=median(map(d,case)),
            paired=cluster(case,d),up=sum(d(v)>1e-6 for v in case),down=sum(d(v)<-1e-6 for v in case),
            alt_in=sum(v[arm+'_altin']< -1.e-10 for v in case),orig_in=sum(v[arm+'_refin']< -1.e-10 for v in case))
    result.update(moments(rows,'shift Gchange native_tv origin_tv rescued'))
    return result


def main():
    shots=read(ROOT/'audit_done.json')
    flow=read(ROOT/'split_done.json')
    balance=read(ROOT/'source_balance.json')
    assert balance['split']==flow['files'] and flow['stage']['input']==sha(ROOT/'audit_done.json')
    assert shots['study']['source']==sha(ROOT/'events.json')
    all_data=defaultdict(list)
    errors=Counter()
    counts=Counter()
    for name,h in sorted(shots['files'].items()):
        p=ROOT/'audit'/name
        q=ROOT/'split'/name
        assert sha(p)==h and sha(q)==flow['files'][name]
        sample,parts=read(p),read(q)
        index={}
        for w,extras in zip(parts['rows'],balance['files'][name]['rows'],strict=True):
            k=(w['b'] if 'b' in w else w['key'],w['t'],w['parent'],w['kind'])
            assert k not in index
            index[k]={('inj_'+f if f in ('high','low') else f):v for f,v in w.items()}
            index[k].update(extras)
        for label in ('onset','posts'):
            for v in sample[label]:
                for col in (label,'recovered','stable') if label=='onset' else (label,):
                    if col!=label and col not in v:
                        continue
                    target=v if col==label else v[col]
                    extra=index.pop((v['key'],v['t'],v['user'],col))
                    assert target['user']==extra['user'] and extra['sc']==target['sc']
                    target.update(extra)
                    identity(target,col)
        assert not index
        for k in ('onset','posts','interventions','positions','states'):
            all_data[k]+=sample[k]
        for k,v in {**parts['error'],'C_Z':sample['error'],'source':balance['files'][name]['err']}.items():
            errors[k]=max(errors[k],v)
        counts.update(sample['calls'])
    first,late,inter,positions,states=(all_data[k] for k in ('onset','posts','interventions','positions','states'))
    assert len(first)==len({case_id(v) for v in first})==306
    cases=[r for r in late if r['group']=='case']
    assert {case_id(v) for v in cases}<={case_id(v) for v in first}
    phases=dict(first=first,after=cases,all=late,worse=[v for v in cases if v['worse']],
                never=[v for v in late if v['group']=='never'],transient=[v for v in late if v['group']=='transient'])
    for tag,rows in [('first',first),('after',cases)]:
        for col in ('seed','res'):
            for key in sorted({v[col] for v in rows}):
                phases[tag+'_'+col+str(key)]=[v for v in rows if v[col]==key]
    results={k:describe(v) for k,v in phases.items()}
    comps={f'{c}_{k}':matches(first,c,lim) for c in ('recovered','stable') for k,lim in
           [('all',math.inf),('close',.25),('one',1.)]}
    spatial={}
    for tag,subset in [('all',positions),('case',[r for r in positions if r['case']]),
                       ('original',[r for r in positions if not r['ever_bad']]),('never',[r for r in positions if r['never']]),
                       ('restored',[r for r in positions if r['ever_bad'] and not r['case'] and not r['never']])]:
        spatial[tag]=dict(n=len(subset),high_pure=sum(v['high']>=1-1.e-8 for v in subset),
                          **moments(subset,'distance geo interface mixed extremes single high low room'))
    shifts={}
    for arm in sorted({v['arm'] for v in inter}):
        samples=[v for v in inter if v['arm']==arm]
        shifts[arm]=actions(samples,cases)
        for tag,col in [('seed0','seed'),('seed1','seed'),('res2','res'),('res4','res')]:
            sub=[v for v in samples if v[col]==int(tag[-1])]
            shifts[arm+'_'+tag]=actions(sub,[v for v in cases if v[col]==int(tag[-1])])
    paired=[]
    for v in first:
        rec={k:q for k,q in v.items() if k not in ('recovered','stable')}
        for col in ('recovered','stable'):
            rec.update({col+'_'+k:q for k,q in v.get(col,{}).items()})
        paired.append(rec)
    all_data['onset']=paired
    tables={k:table(k,rows) for k,rows in all_data.items()}
    report=dict(script=sha(Path(__file__)),source=shots['study'],flow=flow['stage'],balance=balance['code'],
        intervention_calls=counts,errors=errors,tables=tables,groups=results,controls=comps,positions=spatial,
        t1=t1(states),trials=shifts,skips=sum(read(ROOT/'audit'/p)['skips'] for p in shots['files']))
    final=ROOT/(NAME+'.json')
    final.write_text(json.dumps(report,allow_nan=False))
    print('VERIFIED',len(first),len(late),len(inter),dict(errors),sha(final))


if __name__=='__main__':
    main()
