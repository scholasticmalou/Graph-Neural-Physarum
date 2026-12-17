"""Graph-paired outcomes on original panels and the untouched fifth panel."""
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median
import csv
import json
import math
import sys

import numpy as np

import summarize_closedloop as base
from summarize_competition import verify_row
from summarize_genfp_water_d2 import read, digest

ARMS=('control','local','up','both')
POLICIES=('w1','replay','path','margin',*ARMS)
CONTRASTS=(('both','up'),('up','local'),('local','control'),('both','control'),('up','control'))
TAGS=('independent','confirm','final','next','holdout')
REPORT='GENFP_SERVICE_PAIR_2026-12-13'


def table(name,rows):
    with Path(REPORT+name+'.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired(rows,fn,log=False):
    by_graph=defaultdict(list)
    for row in rows:
        val=fn(row)
        if val is not None:
            by_graph[row['key']].append(val)
    if not by_graph:
        return None
    delta=np.array([fmean(vals) for vals in by_graph.values()])
    boot=np.random.default_rng(191276).choice(delta,(5000,len(delta))).mean(1)
    q=np.quantile(boot,[.025,.975])
    est=delta.mean()
    if log:
        q=100*np.expm1(q)
        est=100*math.expm1(est)
    return dict(graphs=len(delta),n=sum(map(len,by_graph.values())),estimate=float(est),
                ci95=q.tolist() if len(delta)>1 else None,positive=int((delta>0).sum()),negative=int((delta<0).sum()))


def comparison(rows,x,y):
    matched=[(r['key'],r['out'][x],r['out'][y]) for r in rows]
    return dict(gain=sum(p['ok'] and not q['ok'] for _,p,q in matched),
                lost=sum(q['ok'] and not p['ok'] for _,p,q in matched),
                **{k:base.cluster(matched,k,log=k=='diss') for k in ('ok','reopened','relost','clean','area','diss')})


def delivery(rows):
    result={}
    for arm in POLICIES:
        vals=[r['out'][arm] for r in rows]
        rec=base.metric(vals)
        rec['reopened']=sum(v['reopened'] for v in vals)
        rec['retained']=rec['ever']-rec['reopened']
        rec['never']=len(vals)-rec['ever']
        rec['recovered_again']=rec['reopened']-rec['relost']
        rec['rate']=rec['relost']/max(1,rec['ever'])
        rec['ok_t']=[sum(v['path'][t]<=1e-4 for v in vals) for t in range(16)]
        rec['cost_all']=100*math.expm1(fmean(math.log(r['out'][arm]['obj']/r['out']['w1']['obj']) for r in rows))
        rec['diss_ok']=fmean(v['diss'] for v in vals if v['ok']) if rec['ok'] else None
        rec['gained']=sum(r['out'][arm]['ok'] and not r['out']['margin']['ok'] for r in rows)
        rec['lost']=sum(r['out']['margin']['ok'] and not r['out'][arm]['ok'] for r in rows)
        if 'joint' in vals[0]:
            rec['joint']=sum(v['joint'] for v in vals)
        result[arm]=rec
    return result


def outcomes(lock):
    groups=defaultdict(list)
    seen=set()
    files={}
    detail=[]
    for i in range(100):
        file=Path(f'eval/{i}.json')
        data=read(file)
        assert data['lock']==lock and data['shard']==i and data['tag']==TAGS[i//20]
        files[str(i)]=digest(file)
        tag=data['tag']
        panel=read(Path(tag)/'seal.json')
        head=data['head']
        split=data['split']
        size=split.split('_')[-1]
        for task,output in data['outputs'].items():
            for s in (0,1):
                for j in range(8):
                    key=panel[split]['keys'][data['j']+j]
                    name=tag,task,s,head,key
                    assert name not in seen
                    seen.add(name)
                    out={k:output[k+str(s)][j] for k in POLICIES}
                    assert len({v['start'] for v in out.values()})==1
                    for k,v in out.items():
                        verify_row(v)
                        first=next((t for t in range(1,16) if v['path'][t]<=1e-4),None)
                        assert first==v['first_service'] and v['relost']==(first is not None and not v['ok'])
                        v['reopened']=first is not None and max(v['path'][first:])>1e-4
                        if task in ('wide','tight') and 'loose' in data['outputs']:
                            loose=data['outputs']['loose']
                            alt=loose[k+str(s)][j]
                            v['joint']=v['ok'] and alt['ok'] and alt['obj']<=1.02*loose[f'w1{s}'][j]['obj']
                        if k in ARMS:
                            fields=('first_service','reopened','relost','ok','clean','new','area','start',
                                    'final_gap','diss','obj','total_tv','net')
                            detail.append(dict(panel=tag,graph=key,split=split,head=head,seed=s,arm=k,task=task,
                                               **{field:v[field] for field in fields},joint=v.get('joint'),
                                               w1_obj=out['w1']['obj'],w1_ok=out['w1']['ok']))
                    for section in ([tag,'prior4'] if i<80 else [tag]):
                        for part in ('all',f'seed{s}',f'head{head}',f'{size}_{head}',f'{size}_{head}_{s}'):
                            groups[f'{section}/{task}/{part}'].append(dict(key=key,out=out))
    assert len(seen)==2720
    metrics={k:delivery(v) for k,v in groups.items()}
    assert metrics['prior4/wide/all']['control']['ok']==421
    assert metrics['prior4/wide/all']['control']['relost']==158
    assert metrics['next/wide/head1']['control']['joint']==42
    checks=base.decide(metrics,panels=TAGS,arms=ARMS,policies=POLICIES)
    contrasts={}
    for k,rows in groups.items():
        tag,task,part=k.split('/')
        if part!='all' and not (tag in ('prior4','holdout') and part in ('seed0','seed1','head0','head1')):
            continue
        if task in ('wide','tight'):
            contrasts[k]={f'{x}-{y}':comparison(rows,x,y) for x,y in CONTRASTS}
    table('_delivery',detail)
    return dict(files=files,groups=metrics,checks=checks,contrasts=contrasts)


def mechanism(rows):
    result=dict(n=len(rows),graphs=len(set(r['key'] for r in rows)))
    if not rows:
        return result
    for k in ARMS:
        vals=[r['outputs'][k] for r in rows]
        scores=[v['score'] for v in vals]
        rec={name:sum(z[name] for z in scores) for name in ('changed','right','correct')}
        rec.update({name:sum(v[name] for v in vals) for name in
                    ('inner','directed','net_directed','immediate','terminal','both_safe')})
        rec.update(projected=sum(v['proj']['correct'] for v in vals),
                   away=sum(z['changed'] and not z['right'] for z in scores),
                   bias_dominates=sum(z['right'] and z['same'] for z in scores),
                   median_margin=median(z['margin'] for z in scores),
                   median_abs_bias=median(abs(z['b']) for z in scores),
                   median_abs_response=median(abs(z['r']) for z in scores),
                   median_correct_coverage=median(v['coverage'] for v in vals if v['score']['correct']) if rec['correct'] else None,
                   correct_directed=sum(v['directed'] and v['score']['correct'] for v in vals),
                   correct_terminal=sum(v['terminal'] and v['score']['correct'] for v in vals),
                   correct_immediate=sum(v['immediate'] and v['score']['correct'] for v in vals),
                   changed_interior=sum(v['inner'] and v['proj']['changed'] for v in vals),
                   retracted=sum(v['directed'] and not v['net_directed'] for v in vals))
        for side in ('original','swapped'):
            rec[side]={f:sum(v[side][f] for v in vals) for f in ('ever','immediate','ok','relost','reopened')}
            rec[side]['median_first']=median(v[side]['hit'] for v in vals if v[side]['ever']) if rec[side]['ever'] else None
        if k=='both':
            rec['masked']={f:sum(v['masked'][f] for v in vals) for f in ('changed','right','correct')}
            rec['mask_gain']=sum(v['score']['correct'] and not v['masked']['correct'] for v in vals)
            rec['mask_loss']=sum(not v['score']['correct'] and v['masked']['correct'] for v in vals)
        result[k]=rec
    for x,y in CONTRASTS:
        delta={}
        for name in ('correct','right','directed','terminal','immediate'):
            def flag(r,k):
                v=r['outputs'][k]
                return v['score'][name] if name in ('correct','right') else v[name]
            delta[name]=dict(gain=sum(flag(r,x) and not flag(r,y) for r in rows),
                             loss=sum(flag(r,y) and not flag(r,x) for r in rows),
                             graph=paired(rows,lambda r:int(flag(r,x))-int(flag(r,y))))
        for side in ('original','swapped'):
            def cost(r):
                a,b=(r['outputs'][k][side] for k in (x,y))
                if a['ok'] and b['ok']:
                    return math.log(a['diss']/b['diss'])
            delta[side]=paired(rows,cost,log=True)
        result[f'{x}-{y}']=delta
    return result


def witnesses(lock):
    parts=defaultdict(list)
    files={}
    detail=[]
    for i in range(90):
        if i%20>=10:
            continue
        tag='prior4' if i<80 else 'holdout'
        for s in (0,1):
            f=Path(f'counter/{i}_{s}.json')
            d=read(f)
            assert d['lock']==lock and d['source']==digest(Path('common')/f.name)
            files[f.name]=digest(f)
            for r in d['rows']:
                v=r['outputs']['control']
                z=r['original']
                for k,w in r['outputs'].items():
                    columns={'B':'A_swap','b':'bias'}
                    scores={columns.get(t,t):value for t,value in w['score'].items()}
                    detail.append(dict(panel=TAGS[i//20],graph=r['key'],arm=k,seed=s,old_inner=v['inner'],
                        **{t:r[t] for t in ('head','time','p','q','recv','give','selected','size','relost')},
                        **scores,inner=w['inner'],projected=w['proj']['correct'],
                        directed=w['directed'],net_directed=w['net_directed'],coverage=w['coverage'],
                        original_t1=w['original']['immediate'],swapped_t1=w['swapped']['immediate'],
                        original_t15=w['original']['ok'],swapped_t15=w['swapped']['ok'],
                        without_D=w.get('masked',{}).get('correct')))
                marks={'all':True,'selected':r['selected'],'inner':v['inner'],'relost':r['relost'] and r['selected'],
                       'single':z['n_in']==1,'multi':z['n_in']>1,'branch':z['branch'],'cross':z['cross']>0,
                       'swap_cross':r['swapped']['cross']>0,'backflow':any(q>1e-10 for q in v['original']['backflow'][:1]),
                       'low_high':z['low_high'],f'seed{s}':True,f"head{r['head']}":True}
                for name,include in marks.items():
                    group=parts[f'{tag}/{name}']
                    if include:
                        group.append(r)
    assert [len(parts[f'prior4/{k}']) for k in ('all','selected','inner','relost')]==[1455,127,1433,74]
    assert [len(parts[f'holdout/{k}']) for k in ('all','selected','relost')]==[287,21,12]
    metrics={k:mechanism(v) for k,v in parts.items()}
    for tag in ('prior4','holdout'):
        for label in ('all','inner','relost'):
            key=tag+'/'+label
            group=metrics[key]
            print(key,group['n'],group['graphs'])
            for k in ARMS:
                print(k,*[group[k][field] for field in ('changed','right','correct','projected','directed','immediate','terminal')])
    table('_witness',detail)
    return dict(files=files,groups=metrics)


if __name__=='__main__':
    lock=digest(Path('locked.json'))
    data=dict(lock=lock,training=read(Path('locked.json')))
    if sys.argv[1] in ('all','full'):
        data['delivery']=outcomes(lock)
    if sys.argv[1] in ('all','counter'):
        data['witness']=witnesses(lock)
    if sys.argv[1]=='all':
        data['inlets']=read(Path('inlets.json'))
        assert len(data['inlets']['files'])==100
        for name,sha in data['inlets']['files'].items():
            assert digest(Path('inlets')/name)==sha
    dest=Path(REPORT+'.json' if sys.argv[1]=='all' else sys.argv[1]+'_stats.json')
    dest.write_text(json.dumps(data,allow_nan=False))
    print('sealed',digest(dest))
