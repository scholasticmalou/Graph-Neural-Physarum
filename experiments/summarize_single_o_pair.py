"""Plain vs preview. Compute frozen synthetic and city results from raw rows."""
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, median

import numpy as np

ROOT=Path(__file__).resolve().parent
NAME='GENFP_SINGLE_O_PAIR_2026-12-14'
OUT=ROOT/'eval'
ARMS=('both','plain','preview')
CITIES=('balerma','zhijiang','modena','pescara','hanoi')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(label,rows):
    path=ROOT/(NAME+'_'+label+'.csv')
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        table=csv.DictWriter(f,fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)
    return sha(path)


def paired(rows,func):
    groups=defaultdict(list)
    for z in rows:
        groups[z['key']].append(func(z))
    values=np.array([fmean(v) for v in groups.values()])
    if len(values)==0:
        return None
    obs=np.random.default_rng(1214).choice(values,(5000,len(values))).mean(1)
    return dict(n=len(values),mean=float(values.mean()),ci=np.quantile(obs,[.025,.975]).tolist())


def summary(rows,arm):
    r=[z['results'][arm] for z in rows]
    common=[z for z in rows if z['results'][arm]['ok'] and z['results']['w1']['ok']]
    ratio=[z['results'][arm]['obj']/z['results']['w1']['obj'] for z in common]
    result=dict(n=len(r),ok=sum(z['ok'] for z in r),clean=sum(z['clean'] for z in r),
                relost=sum(z['relost'] for z in r),first=sum(z['first'] for z in r),
                area=fmean(z['area'] for z in r),gap=fmean(z['final_gap'] for z in r),
                mean_tv=fmean(z['total_tv'] for z in r),common=len(common))
    if ratio:
        result.update(cost_pct=100*math.expm1(fmean(map(math.log,ratio))),tail=sum(q>1.1 for q in ratio),
                      quantiles_pct=(100*(np.quantile(ratio,[.5,.9,.95,1])-1)).tolist())
    return result


def synthetic(stamp):
    pool=[]
    for i in range(100):
        v=read(OUT/f'panel{i}.json')
        assert v['stamp']==stamp and v['i']==i
        pool.extend(v['rows'])
    assert len(pool)==2400
    assert len({(z['task'],z['key'],z['seed'],z['head']) for z in pool})==2400
    compact=[]
    stats={}
    for task in ('nominal','tight','wide'):
        part=[r for r in pool if r['task']==task]
        assert len(part)==800
        sets={task:part}
        if task=='nominal':
            for size in ('id','ood'):
                for h in (0,1):
                    sets[size+str(h)]=[z for z in part if z['size']==size and z['head']==h]
            sets['unequal']=[r for r in part if r['head']==1]
            for tag in sorted({r['tag'] for r in part}):
                sets['unequal_'+tag]=[z for z in sets['unequal'] if z['tag']==tag]
        for r in part:
            for arm in (*ARMS,'w1'):
                v=r['results'][arm]
                compact.append(dict(**{k:z for k,z in r.items() if k!='results'},arm=arm,
                    **{k:v[k] for k in ('obj','diss','ok','first','first_service','relost','clean','new',
                                         'area','final_gap','first_tv','total_tv','net')},
                    vs_w1_pct=100*(v['obj']/r['results']['w1']['obj']-1)))
        for key,rows in sets.items():
            record={'pooled':{m:summary(rows,m) for m in ARMS},
                    'seeds':[{m:summary([z for z in rows if z['seed']==s],m) for m in ARMS} for s in (0,1)]}
            for ref in ('both','plain'):
                def pair(z):
                    return z['results']['preview'],z['results'][ref]
                valid=[r for r in rows if all(v['ok'] for v in pair(r))]
                record['vs_'+ref]=dict(ok=paired(rows,lambda z:int(pair(z)[0]['ok'])-int(pair(z)[1]['ok'])),
                     clean=paired(rows,lambda z:int(pair(z)[0]['clean'])-int(pair(z)[1]['clean'])),
                     log_cost=paired(valid,lambda z:math.log(pair(z)[0]['obj']/pair(z)[1]['obj'])),
                     area=paired(rows,lambda z:pair(z)[0]['area']-pair(z)[1]['area']))
                if task=='nominal':
                    record['vs_'+ref]['tail']=paired(valid,lambda z:
                        int(pair(z)[0]['obj']>1.1*z['results']['w1']['obj'])-
                        int(pair(z)[1]['obj']>1.1*z['results']['w1']['obj']))
            stats[key]=record
    assert stats['tight']['pooled']['both']['ok']==790 and stats['wide']['pooled']['both']['ok']==607
    assert stats['unequal']['pooled']['both']['tail']==81
    return stats,save('SYNTHETIC',compact)


def city_table(stamp):
    trails,ends=[],[]
    for city in CITIES:
        case=read(OUT/f'{city}_cpu.json')
        assert case['stamp']==stamp and case['adapter']['lambda_fail']==0.
        assert len(case['reference'])==2 and len(case['runs'])==4
        start=case['reference'][0]['path'][0]
        for r in case['reference']+case['runs']:
            arm='both' if r['method']=='O' else r['method']
            tag=dict(city=city,arm=arm,seed=r['seed'])
            path=r['path']
            assert len(path)==16 and r['offline_gga']['total_calls']==16
            assert r['calls']['nominal_calls']==15 and r['calls']['n1_calls']==0
            assert r['calls']['other_calls']==(0 if city in ('zhijiang','hanoi') else 15)
            assert r['calls']==r['timing']['calls_per_run']
            assert all(path[0][k]==start[k] for k in ('material','head','g','total'))
            best=min((s for s in path if s['service']),key=lambda v:v['total'],default=None)
            assert (best and best['t'])==r['best_service']
            for t,s in enumerate(path):
                assert s['service']==(not s['bad_ids'])==(s['nom_max_deficit']<=.0001)
                assert abs(math.fsum(s['material'])-1)<1e-10
                assert s['t']==t
                trails.append(dict(**tag,t=t,ok=s['service'],diss=s['nom_diss_kw'],obj=s['total'],
                     gap=s['nom_max_deficit'],users=s['nodes_below'],new=' '.join(s['new_ids']),
                     below=' '.join(s['bad_ids']),worst=s['worst_id'],**{k:s.get(k) for k in
                         ('movement_pct','price','free_span','n_free','tip_rank','tip_advantage','tip_delta_pct')}))
            last=path[-1]
            prev=path[14]
            flip=sum(z['worst_id']!=w['worst_id'] and not z['service'] and not w['service']
                     for z,w in zip(path[5:-1],path[6:],strict=True))
            alternations=sum(not (a['service'] or b['service'] or c['service']) and
                             a['worst_id']==c['worst_id']!=b['worst_id']
                             for a,b,c in zip(path[5:-2],path[6:-1],path[7:],strict=True))
            ends.append(dict(**tag,ok=last['service'],first=r['first_service'],best=r['best_service'],
                     best_cost=best and best['total'],diss=last['nom_diss_kw'],obj=last['total'],
                     gap=last['nom_max_deficit'],below=' '.join(last['bad_ids']),worst=last['worst_id'],
                     crossings=sum(len(p['new_ids']) for p in path[6:]),flips=flip,aba=alternations,
                     area=sum(p['nom_max_deficit'] for p in path[1:]),
                     total_tv_pct=sum(p['movement_pct'] for p in path[:-1]),last_tv_pct=prev['movement_pct'],
                     free_span=prev['free_span'],tip_adv=prev.get('tip_advantage'),tip_rank=prev.get('tip_rank'),
                     tip_delta_pct=prev.get('tip_delta_pct'),gga=r['calls']['total_calls'],
                     offline=r['offline_gga']['total_calls'],cpu_ms=r['timing']['median_ms']))
    assert len(ends)==30 and len(trails)==480
    assert sum(z['crossings'] for z in ends if z['arm']=='both' and z['city'] in ('modena','pescara'))==12
    timing={}
    for device in ('cpu','cuda'):
        case=read(OUT/f'balerma_{device}.json')
        assert case['stamp']==stamp
        for arm in ARMS[1:]:
            matches=[r['timing'] for r in case['runs'] if r['method']==arm]
            assert len(matches)==2
            timing[device+arm]=[median(t[v] for row in matches for t in (row['first'] if k==1 else row,)
                                         for v in ['median_ms']) for k in (1,15)]
    return dict(delivery=ends,timing_seed_medians=timing),dict(city=save('CITIES',ends),traj=save('TRAJECTORIES',trails))


def main():
    stamp=read(OUT/'panel0.json')['stamp']
    assert stamp['lock']==sha(ROOT/'sealed.json') and stamp['code']==sha(ROOT/'evaluate_single_o_pair.py')
    stats,table=synthetic(stamp)
    cities,hashes=city_table(stamp)
    hashes['syn']=table
    for key in ('unequal','tight','wide'):
        print(key,stats[key]['pooled'])
    for arm in ARMS:
        print(arm,[(r['city'],r['ok'],r['gap'],r['crossings']) for r in cities['delivery'] if r['arm']==arm])
    out=dict(stamp=stamp,summary=sha(Path(__file__)),tables=hashes,synthetic=stats,**cities,
             shards={f.name:sha(f) for f in sorted(OUT.glob('*.json'))})
    (ROOT/(NAME+'.json')).write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    main()
