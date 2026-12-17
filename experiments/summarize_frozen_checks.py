"""Aggregate the two frozen synthetic checks. All percent gaps are relative to paired W1."""
from hashlib import sha256
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median, fmean
import tarfile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ARCH = ROOT/'archive/water_global_service'


def files(archive, prefix):
    with tarfile.open(archive) as src:
        return {m.name: json.load(src.extractfile(m)) for m in src
                if m.name.startswith(prefix+'/') and m.name.endswith('.json')}


def pct(z):
    return 100*math.expm1(z)


def gap(a,b):
    return math.log(a['obj']/b['obj'])


def per_step(array):
    return np.median(array,axis=0).tolist()


def early(data):
    return dict(g=per_step([[e['g'] for e in row] for row in data]),
                c=per_step([[e['c'] for e in row] for row in data]),
                norm=per_step([[e['norm'] for e in row] for row in data]),
                critical_dc=per_step([[e['critical_dc'] for e in row] for row in data]),
                critical=sum(any(e['low']<=.02 for e in row) for row in data))


def first_persistent(values, threshold):
    above=[v>threshold for v in values]
    return next((i for i in range(len(above)) if all(above[i:])),None)


def one_path(r):
    d=r['global']
    w=r['w1']
    base=w['base'][-1]
    actual=gap(d['base'][-1],base)
    swapped=[gap(z,base) for z in d['takeover']]
    reverse=[gap(z,base) for z in w['takeover']]
    record=dict(panel=r['panel'],size=r['size'],key=r['key'],seed=r['seed'],index=r['index'],
                x=actual, gap_pct=pct(actual), flat=gap(r['flat'],base), off=gap(r['off'],base),
                k2=first_persistent(swapped,math.log(1.02)), neutral=min(z['room'] for z in d['base']),
                khalf=first_persistent(swapped,actual/2) if actual>0 else None,
                critical=any(e['low']<=.02 for e in d['early']), early=d['early'],
                flat_room=r['flat']['path_room'],off_room=r['off']['path_room'])
    for label,arm in [('global',d),('w1',w)]:
        rec={}
        for end in ('','_final'):
            rec['swap'+end]=[pct(gap(b,a)) for a,b in zip(arm['match'+end],arm['swap'+end],strict=True)]
        rec['cos']=[v['cos'] for v in arm['actions']]
        rec['unmatched']=[v['unmatched'] for v in arm['actions']]
        rec['mass']=[v['mass'] for v in arm['actions']]
        rec['sort_diff']=[v['take']!=v['other_take'] or v['give']!=v['other_give'] for v in arm['actions']]
        rec['receivers']=[(v['take'],v['other_take']) for v in arm['actions']]
        rec['donors']=[(v['give'],v['other_give']) for v in arm['actions']]
        record[label]=rec
    record.update(takeover=list(map(pct,swapped)), reverse=list(map(pct,reverse)))
    for field in ('empty','low_in','high_share','power','room'):
        record[field]=[[z[field] for z in arm['base']] for arm in (w,d)]
    return record


def path_stats(rows):
    out=dict(n=len(rows), gap=pct(fmean(r['x'] for r in rows)),flat=pct(fmean(r['flat'] for r in rows)),
             off=pct(fmean(r['off'] for r in rows)),early=early([r['early'] for r in rows]),
             min_room=min(r['neutral'] for r in rows),flat_fail=sum(r['flat_room'] < -1e-4 for r in rows),
             off_fail=sum(r['off_room'] < -1e-4 for r in rows))
    for label in ('global','w1'):
        out[label]={k:per_step([r[label][k] for r in rows]) for k in ('cos','unmatched','swap','swap_final')}
        out[label]['sort_diff_count']=np.sum([r[label]['sort_diff'] for r in rows],axis=0).tolist()
        out[label]['zero_move']=sum(v<=1e-12 for r in rows for v in r[label]['mass'])
    out['source']={k:[per_step([r[k][j] for r in rows]) for j in (0,1)]
                   for k in ('empty','low_in','high_share')}
    out['k2_counts']={str(k):sum(r['k2']==k for r in rows) for k in [None,*range(16)]}
    return out


def path_summary():
    arch=ARCH/'FROZEN_PATHS_2026-12-13.tar.gz'
    p=files(arch,'paths')
    train=files(arch,'train_start')
    assert (len(p),len(train))==(40,16)
    cases=[one_path(r) for payload in p.values() for r in payload['data']]
    assert len(cases)==len({(r['key'],r['seed']) for r in cases})==320
    clusters=defaultdict(list)
    for r in cases: clusters[r['key']].append(r)
    groups=defaultdict(list)
    for block in clusters.values():
        assert {r['seed'] for r in block}=={0,1}
        groups[str(sum(r['gap_pct']>2 for r in block))].extend(block)
    result={k:path_stats(rows) for k,rows in [('all',cases),*groups.items(),
              ('above',[r for r in cases if r['gap_pct']>2])]}
    result['tail']=[r for r in cases if (r['panel'],r['size'])==('next','normal_ood') and r['index'] in (1,6,11)]
    result['calls']={folder:sum(v['calls']['total_calls'] for v in data.values())
                     for folder,data in [('paths',p),('training',train)]}
    origins={}
    keys={}
    for tag in ('nominal','matched','cold','loose'):
        origins[tag]={}
        for seed in (0,1):
            rows=[r for payload in train.values() for r in payload['data'][tag] if r['seed']==seed]
            assert len(rows)==64 and len({r['key'] for r in rows})==64
            keys[tag,seed]={r['key'] for r in rows}
            origins[tag][str(seed)]={k:pct(fmean(gap(r[k],r['w1']) for r in rows)) for k in ('global','flat','off')}
            origins[tag][str(seed)].update(early=early([r['early'] for r in rows]),
                min_room=min(r['global']['path_room'] for r in rows),
                flat_fail=sum(r['flat']['path_room'] < -1e-4 for r in rows),
                off_fail=sum(r['off']['path_room'] < -1e-4 for r in rows))
    assert keys['matched',0]==keys['cold',1]==keys['loose',0]
    assert not (keys['nominal',0]&keys['loose',0])
    result['training']=origins
    tail_file=ROOT/'results/GENFP_FROZEN_TAIL_ACTIONS_2026-12-13.json'
    extra=json.loads(tail_file.read_text())
    assert len({(r['index'],r['seed'],r['time']) for r in extra['data']})==24
    for r in extra['data']:
        case=next(v for v in result['tail'] if v['index']==r['index'] and v['seed']==r['seed'])
        k=r['time']-1
        if r['dir_mass']=='EE' and r['continue_with']=='E':
            assert abs(r['gap']-case['gap_pct'])<1e-5
        if r['dir_mass']=='WW' and r['continue_with']=='W':
            assert abs(r['gap']-case['takeover'][k])<1e-5
    result['calls']['tail_actions']=extra['calls']['total_calls']
    return result


def location_summary():
    archive=ARCH/'FROZEN_LOCATIONS_2026-12-13.tar.gz'
    ph,act=files(archive,'physics'),files(archive,'actions')
    assert len(ph)==len(act)==80
    with tarfile.open(archive) as src:
        lock=json.load(src.extractfile('control/physics_seal.json'))
        assert set(lock)=={Path(f).name for f in ph}
        for f in ph:
            assert sha256(src.extractfile(f).read()).hexdigest()==lock[Path(f).name]
        witness_files=[json.load(src.extractfile(f)) for f in src if f.name.startswith('control/witness_')]
        assert len(witness_files)==80
    rows=[]
    for name,block in ph.items():
        for r,b in zip(block['data'],act[name.replace('physics','actions')]['data'],strict=True):
            assert all(r[k]==b[k] for k in ('tags','key','seed','head','time','index'))
            assert [q['q'] for q in r['pairs']]==[v['q'] for v in b['responses']]
            rows.append(dict(**r,responses=b['responses']))
    result={}
    for tag in ('cut','t14'):
        block=[r for r in rows if tag in r['tags']]
        assert len(block)==len({(r['key'],r['head'],r['seed']) for r in block})==640
        for name,data in [('all',block),('fail',[r for r in block if not r['ok']]),
                          ('relost',[r for r in block if r['relost']]),('success',[r for r in block if r['ok']]),
                          ('seed0',[r for r in block if r['seed']==0]),('seed1',[r for r in block if r['seed']==1])]:
            pairs=[w for r in data for w in r['pairs']]
            resp=[z for r in data for z in r['responses']]
            counts={k:sum(r['counts'][k] for r in data) for k in ('distinct','admissible','far','screened')}
            counts.update(n=len(data),pairs=len(pairs),covered=sum(bool(r['pairs']) for r in data),
                          no_threshold=sum(not r['counts']['admissible'] for r in data),
                          no_far=sum(bool(r['counts']['admissible']) and not r['counts']['far'] for r in data))
            for j,k in enumerate(('target','system','strict')):
                v=[z for z in resp if z['flags'][j]]
                vv=[z for z in v if z['interior']]
                counts[k]=dict(cases=sum(any(q['flags'][j] for q in r['pairs']) for r in data),
                               topologies=len({r['key'] for r in data if any(q['flags'][j] for q in r['pairs'])}),
                               pairs=len(v),interior=len(vv),score_changes=sum(abs(z['score'])>1e-8 for z in v),
                               ratio_changes=sum(abs(z['ratio'])>1e-8 for z in vv),
                               target_better=sum(z['new_target_benefit_m']>1e-6 for z in v),
                               target_worse=sum(z['new_target_benefit_m']< -1e-6 for z in v),
                               abs_share_changes=sum(z['absolute_share_delta']>1e-8 for z in v),
                               relative_sign_correct=sum(z['old_score_pair']>1e-8 and z['new_score_pair']< -1e-8 for z in v))
            counts['max']={k:max((abs(z[k]) for z in resp),default=None) for k in
                           ('g','c','node1','node2','edge0','edge1','edge2','hidden','score','local_action')}
            counts['mixed_response']=sum(abs(z['threshold_swap_score'])>1e-8 for z in resp)
            counts['local_response']=sum(z['local_action']>1e-8 for z in resp)
            counts['interval_touch']=sum(not z['interior'] for z in resp)
            counts['strict_examples']=[]
            for r in data:
                for z,v in zip(r['pairs'],r['responses'],strict=True):
                    if not z['flags'][2]: continue
                    sv=z['service']
                    assert sv[0]>=-1e-4 and sv[1]<-1e-4 and sv[3]>=-1e-4 and sv[2]<-1e-4
                    if len(counts['strict_examples'])<2:
                        counts['strict_examples'].append(dict(key=r['key'],head=r['head'],size=r['size'],seed=r['seed'],
                            time=r['time'],p=r['p'],witness=z,response=v))
                    break
            counts['strict_both_interior_cases']=sum(any(v['flags'][2] and v['interior'] for v in r['responses']) for r in data)
            result[tag+'/'+name]=counts
    result['calls']={k:sum(z['calls']['total_calls'] for z in d.values()) for k,d in [('physics',ph),('actions',act)]}
    result['calls']['witness']=sum(z['calls']['total_calls'] for z in witness_files)
    rr=[r for f in witness_files for r in f['data']]
    assert len(rr)==result['cut/all']['strict']['cases']
    assert len({(r['key'],r['head'],r['seed']) for r in rr})==len(rr)
    for tag,subset in [('strict',rr),('relost',[r for r in rr if r['relost']]),
                       ('failed',[r for r in rr if not r['ok']]),('passed',[r for r in rr if r['ok']])]:
        for task in ('original','swapped'):
            vals=[r[task] for r in subset]
            metrics=dict(n=len(vals),movable=sum(v['amount']>1e-10 for v in vals))
            for time in ('immediate','terminal'):
                x=np.array([v[time] for v in vals])
                ok=x>=-1e-4
                metrics[time]=dict(ok=ok.sum(0).tolist(),gains=(ok[:,1:] & ~ok[:,0:1]).sum(0).tolist(),
                                   losses=(~ok[:,1:] & ok[:,0:1]).sum(0).tolist(),
                                   forward_high=int((x[:,1]>x[:,2]+1e-6).sum()),
                                   forward_minus_reverse_m=float(np.median(x[:,1]-x[:,2])))
            result['correction/'+tag+'/'+task]=metrics
    return result


if __name__=='__main__':
    import sys
    parts=sys.argv[1:] or ['paths','locations']
    for part in parts:
        data={'paths':path_summary,'locations':location_summary}[part]()
        out=ROOT/f'results/GENFP_FROZEN_{part.upper()}_2026-12-13.json'
        out.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf-8')
        print(out)
