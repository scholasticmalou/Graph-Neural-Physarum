"""Paired direct-readout delivery, fixed-state refilling and memory activation."""
from collections import defaultdict,Counter
from pathlib import Path
from statistics import fmean,median
import csv
import json
import math

from summarize_conditional import retention,stats,training,capacity
from summarize_service_pair import paired,TAGS,verify_row,read,digest,base

NAME='GENFP_DIRECT_SERVICE_2026-12-13'
TRIALS=('both','cboth','direct')
ALL=('w1','path','replay','margin',*TRIALS)
TOL=1e-4


def write_table(name,items):
    with Path(NAME+'_'+name+'.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=items[0].keys())
        w.writeheader()
        w.writerows(items)


def metrics(records):
    result={}
    for k in ALL:
        if k not in records[0]['out']:
            continue
        r=stats(records,k)
        vals=[x['out'][k] for x in records]
        r.update(rebound2=sum(v['first'] and v['path'][2]>TOL for v in vals),
                 gap1=fmean(v['path'][1] for v in vals),
                 first_tv=fmean(v['first_tv'] for v in vals),
                 second_tv=fmean(v['moves'][1] for v in vals),
                 early_safe=sum(v['first'] and not v['reopened'] for v in vals))
        if 'cured' in vals[0]:
            r.update({f:sum(v[f] for v in vals) for f in ('cured','new1')})
        if k=='direct':
            r.update(silent=sum(v['silent'] for v in vals),
                     exited=sum(v['exit'] is not None for v in vals),
                     cross=capacity([v['cross_cap'] for v in vals if v['cross'] is not None]))
        result[k]=r
    return result


def comparisons(records):
    out={}
    for k in ('both','cboth'):
        def values(r):
            return r['out']['direct'],r['out'][k]
        def delta(r,f):
            x,y=values(r)
            if f=='diss':
                return math.log(x[f]/y[f]) if x['ok'] and y['ok'] else None
            if f=='second_loss_common':
                return int(x['path'][2]>TOL)-int(y['path'][2]>TOL) if x['first'] and y['first'] else None
            return x[f]-y[f]
        rec={f:paired(records,lambda r:delta(r,f),f=='diss') for f in
             ('first','new1','cured','ok','clean','area','first_tv','relost','diss','second_loss_common')}
        rec['gain']=sum(x['ok'] and not y['ok'] for x,y in map(values,records))
        rec['loss']=sum(y['ok'] and not x['ok'] for x,y in map(values,records))
        out[k]=rec
    return out


def cut_stats(group,detail):
    res=dict(n=len(group),graphs=len({r['key'] for r in group}),
             mean_l=fmean(r['l'] for r in group), mean_N=fmean(r['original_l'] for r in group),
             mean_rho=fmean(r['rho'] for r in group))
    for k in group[0]['arms']:
        vals=[r['arms'][k] for r in group]
        res[k]=dict(fail=sum(not v['ok'] for v in vals),
                    mean_tv=fmean(v['tv'] for v in vals),gap=fmean(v['gap'] for v in vals))
        if detail and k!='direct':
            def change(r):
                return r['arms']['direct']['ok']-r['arms'][k]['ok']
            res[k]['direct_gain']=paired(group,change)
            res[k]['rescued']=sum(change(r)>0 for r in group)
            res[k]['lost']=sum(change(r)<0 for r in group)
    return res


def pulse_stats(group):
    exits, reentries, boosts, deep, first_exit, outside = [],[],[],[],[],[]
    num_reentry=0
    rising=0
    changes=[]
    for r in group:
        al,rho,l=[r['pulse'][k] for k in ('alpha','rho','l')]
        assert l[0]==al[0]==1
        targets=[i for i in range(1,15) if al[i]==0 and al[i-1]>0]
        starts=[i for i in range(1,15) if al[i]>0 and al[i-1]==0]
        if targets:
            i=targets[0]
            first_exit.append((rho[i],l[i],r['out']['direct']['path'][i+1]>TOL))
        num_reentry+=bool(starts)
        exits.extend(targets)
        reentries.extend(starts)
        for i in range(1,15):
            retained=rho[i]*l[i-1]
            assert abs(l[i]-(retained+al[i]*(1-retained)))<1e-12
            if i in starts:
                boosts.append(l[i]-retained)
                deep.append(al[i]==1)
                changes.append(l[i]-l[i-1])
                rising+=int(l[i]>l[i-1])
                assert l[i]>=retained-1e-14
            if al[i]==0:
                outside.append(rho[i])
    return dict(n=len(group),exits=len(exits),exit_graph_runs=len(first_exit),outside_steps=len(outside),
                rho_out=fmean(outside) if outside else None,
                exit_rho=fmean(x[0] for x in first_exit) if first_exit else None,
                exit_l=fmean(x[1] for x in first_exit) if first_exit else None,
                immediate_loss=sum(x[2] for x in first_exit),
                reentry_graph_runs=num_reentry,reentries=len(reentries),
                reentry_full=sum(deep),rising=rising,
                mean_change=fmean(changes) if changes else None,
                mean_added=fmean(boosts) if boosts else None)


def partition(g,r):
    for tag in [r['tag'],'all']+(['prior4'] if r['tag']!='holdout' else []):
        for part in ('all','seed'+str(r['seed']),'head'+str(r['head']),r['size']+'_'+str(r['head'])):
            g[tag+'/'+r['task']+'/'+part].append(r)


def summarize(rows,cuts,branches):
    groups,ed,mem,cut=(defaultdict(list) for _ in range(4))
    loose={}
    seen=set()
    delivery=[]
    for r in rows:
        tag,task=r['tag'],r['task']
        case=(r['key'],r['seed'],r['head'])
        token=case+(task,r['level'])
        assert token not in seen
        seen.add(token)
        if task=='loose':
            loose[case]=r['out']
        for v in r['out'].values():
            verify_row(v)
        v=r['out']['direct']
        if task=='edge':
            for size in ('all','head'+str(r['head']),r['size']+'_'+str(r['head'])):
                ed[size+'/'+str(r['level'])].append(r)
        else:
            partition(groups,r)
        delivery.append(dict(tag=tag,task=task,level=r['level'],seed=r['seed'],key=r['key'],
              size=r['size'],head=r['head'],**{k:v.get(k) for k in ('first','new1','cured','ok','clean',
              'first_tv','new','total_tv','reopened','relost','exit','area','silent','diss','obj')},
              **{'gap'+str(i):u for i,u in enumerate(v['path'])},
              **{k+str(i):u for k,seq in r['pulse'].items() for i,u in enumerate(seq)}))
    assert len(seen)==8320 and len(cuts)==3200
    write_table('trajectory',delivery)
    results,vs,pulse={},{},{}
    for key,rs in groups.items():
        tag,task,part=key.split('/')
        results[key]=metrics(rs)
        if task in ('tight','wide'):
            if tag in ('next','holdout'):
                for k in ALL:
                    def success(r):
                        ctrl=loose[r['key'],r['seed'],r['head']]
                        return r['out'][k]['ok'] and ctrl[k]['ok'] and ctrl[k]['obj']<=1.02*ctrl['w1']['obj']
                    results[key][k]['joint']=sum(map(success,rs))
            if part=='all':
                pulse[key]=pulse_stats(rs)
                if tag in ('all','holdout','prior4'):
                    vs[key]=comparisons(rs)
    checks=base.decide(results,panels=TAGS,arms=('direct',),policies=TRIALS)
    edge={}
    for key,rs in ed.items():
        rec=metrics(rs)
        for k in rec:
            def cost(r):
                x,y=r['out'][k],r['out']['w1']
                if x['ok'] and y['ok']:
                    return math.log(x['diss']/y['diss'])
            rec[k]['common']=paired(rs,cost,True)
            rec[k]['ever_lost']=sum(any(z>TOL for z in r['out'][k]['path'][1:]) for r in rs)
        edge[key]=rec
    for f in branches:
        for tag in ('all','prior4' if f['tag']!='holdout' else 'holdout'):
            mem[tag+'/'+f['task']].append(f)
    memory={k:retention(group) for k,group in mem.items()}
    for key,rs in mem.items():
        memory[key]['rho_tight_minus_relaxed']=paired(rs,lambda r:r['keep']['rho']-r['loose']['rho'])
        memory[key]['level_tight_minus_relaxed']=paired(rs,lambda r:r['keep']['l']-r['loose']['l'])
    cut_rows=[]
    for r in cuts:
        for arm,v in r['arms'].items():
            cut_rows.append(dict(**{k:z for k,z in r.items() if k!='arms'},arm=arm,
                                 gap=v['gap'],tv=v['tv'],ok=v['ok']))
        if not r['first']:
            continue
        prefix=r['task']+'/'+r['cut']+'/'
        for sub in ('all','inside' if r['alpha']>0 else 'outside',
                    'prior4' if r['tag']!='holdout' else 'holdout','seed'+str(r['seed'])):
            cut[prefix+sub].append(r)
    cut_results={k:cut_stats(rs,k.endswith('/all')) for k,rs in cut.items()}
    write_table('cut',cut_rows)
    assert [(cut_results[k]['n'],cut_results[k]['N']['fail']) for k in
            ('tight/OO/all','tight/NO/all','wide/OO/all','wide/NO/all')]==[(701,306),(641,290),(443,275),(330,209)]
    return dict(groups=results,edge=edge,checks=checks,vs=vs,pulse=pulse,memory=memory,cuts=cut_results)


if __name__=='__main__':
    lock=digest(Path('locked.json'))
    files={}
    rows,cuts,branches=[],[],[]
    per_policy,offline=Counter(),Counter()
    for path in sorted(Path('scores').glob('*.json')):
        record=read(path)
        assert record['lock']==lock
        assert record['code']==digest(Path('experiments/evaluate_direct_service.py'))
        offline.update(record['offline'])
        for item in record['per_policy']:
            per_policy.update({k:item[k] for k in ('steps','full','empty','scenarios','seconds','ref_seconds')})
        files[path.name]=digest(path)
        rows.extend(record['rows'])
        cuts.extend(record['cuts'])
        branches.extend(record['branches'])
    assert len(files)==150
    report=dict(lock=lock,training=training(),files=files,per_policy=dict(per_policy),
                offline=dict(offline),**summarize(rows,cuts,branches))
    dest=Path(NAME+'.json')
    dest.write_text(json.dumps(report,allow_nan=False))
    print('verified',len(rows),len(cuts),len(branches),digest(dest))
