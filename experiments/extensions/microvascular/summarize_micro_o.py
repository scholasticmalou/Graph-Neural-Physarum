"""Microvascular paired transfer tables. Pure post-processing of frozen trajectories."""
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean
import numpy as np

ROOT=Path(__file__).resolve().parent
NAME='GENFP_MICRO_O_2026-12-14'
TAGS=['id_24','ood_42','equal_pressure_24','event_id_24','event_ood_42','anatomy']
N=[24,16,24,47,32,1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text())


def export(label,rows):
    path=ROOT/f'{NAME}_{label}.csv'
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return digest(path)


def stats(rows):
    common=[r for r in rows if r['ok']]
    return dict(n=len(rows),ok=len(common),unmet=sum(r['unmet'] for r in rows),
                targets=sum(r['targets'] for r in rows),mean_gap=fmean(r['gap'] for r in rows),
                mean_power_nW=fmean(r['power'] for r in rows),
                mean_area=fmean(r['area'] for r in rows),lost=sum(r['lost'] for r in rows),
                mean_TV=fmean(r['cumulative'] for r in rows),ever=sum(r['first'] is not None for r in rows),
                served_power=fmean(r['power'] for r in common) if common else None,
                served_obj=fmean(r['obj'] for r in common) if common else None)


def interval(records):
    groups=defaultdict(list)
    for i,v in records:
        groups[i].append(v)
    x=np.asarray([fmean(v) for v in groups.values()])
    if not len(x):
        return None
    means=np.random.default_rng(1214).choice(x,(5000,len(x))).mean(1)
    return dict(graphs=len(x),pairs=len(records),mean=float(x.mean()),ci=np.quantile(means,[.025,.975]).tolist())


def compare(rows,refs):
    matched=list(zip(rows,refs,strict=True))
    assert all(x['graph']==y['graph'] and x['event']==y['event'] for x,y in matched)
    ok=[(x,y) for x,y in matched if x['ok'] and y['ok']]
    return dict(wins=sum(r['ok'] and not t['ok'] for r,t in matched),
                losses=sum(not r['ok'] and t['ok'] for r,t in matched),
                service=interval([(r['graph'],int(r['ok'])-int(t['ok'])) for r,t in matched]),
                logpower=interval([(r['graph'],math.log(r['power']/t['power'])) for r,t in ok]),
                logobj=interval([(r['graph'],math.log(r['obj']/t['obj'])) for r,t in ok]),
                mean_gap=interval([(r['graph'],r['gap']-t['gap']) for r,t in matched]))


def main():
    seal=read(ROOT/'sealed.json')
    stamp=None
    summary={}
    rows=[]
    paths=[]
    for tag,n in zip(TAGS,N,strict=True):
        file=ROOT/'assessment'/f'{tag}.json'
        case=read(file)
        stamp=stamp or case['stamp']
        assert stamp==case['stamp'] and stamp['seal']==digest(ROOT/'sealed.json')
        assert stamp['code']==digest(ROOT/'evaluate_micro_o.py')
        assert case['tag']==tag and len(case['runs'])==7
        byarm={}
        cost={}
        for mode,record in case['runs'].items():
            assert len(record['rows'])==n
            group=[]
            cost[mode]={k:v for k,v in record.items() if k!='rows'}
            for j,r in enumerate(record['rows']):
                ev=case['events'][j] if case['events'] else None
                item=dict(task=tag,arm=mode,graph=ev['graph_idx'] if ev else j,
                          event=ev['occluded_edge'] if ev else None,id=j)
                assert r['ok']==(r['gap']<=1e-6)==(r['unmet']==0)
                assert r['gap']==r['gap_t'][-1] and r['power']==r['power_t'][-1]
                assert abs(math.fsum(r['final'])-1.)<1e-10 and min(r['final'])>=0
                assert abs(r['cumulative']-sum(r['moves']))<1.e-9 and r['net']<=r['cumulative']+1e-10
                if ev:
                    assert r['gap_t'][0]>.001
                for t in range(16):
                    paths.append(dict(**item,t=t,power_nW=r['power_t'][t],obj=r['obj_t'][t],
                          gap=r['gap_t'][t],unmet=r['unmet_t'][t],move=r['moves'][t-1] if t else 0.))
                line=dict(**item,**{k:v for k,v in r.items() if not isinstance(v,list)})
                group.append(line)
                rows.append(line)
            byarm[mode]=group
        summary[tag]=dict(raw=digest(file),cost=cost,methods={m:stats(v) for m,v in byarm.items()},
                         comparisons={m+'_vs_'+k:compare(byarm[m],byarm[k]) for m in ('o0','o1')
                                      for k in ('stay','metabolic','conducted','unit')},
                         conducted_vs_metabolic=compare(byarm['conducted'],byarm['metabolic']))
        if tag=='anatomy':
            summary[tag]['origin']=case['alignment']
        if tag=='event_id_24':
            summary[tag]['sample12']={k:stats(v[:12]) for k,v in byarm.items()}
        print(tag,[(m,sum(z['ok'] for z in group)) for m,group in byarm.items()])
    assert len(rows)==7*sum(N) and len(paths)==16*len(rows)
    save=dict(tasks=summary,shas=dict(endpoints=export('ENDPOINTS',rows),paths=export('TRAJECTORIES',paths)),
              stamp=stamp,models=seal,summary=digest(Path(__file__)))
    (ROOT/(NAME+'.json')).write_text(json.dumps(save,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    main()
