"""Inventory comparable endpoints and block promotion of unmatched development runs."""
import csv
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
RES=ROOT/'results'
NAME='GENFP_MAIN_TABLE_READINESS_2026-12-14'
MANIFEST={}


def read(key):
    p=RES/(key+'.json')
    MANIFEST[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
    return json.loads(p.read_bytes())


def export(group,records):
    path=RES/(NAME+'_'+group+'.csv')
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def main():
    ours=read('GENFP_SINGLE_O_PAIR_2026-12-14')
    v3=read('GENFP_WATER_A1_V3_2026-12-13')
    assert ours['stamp']['v3']==v3['inputs'] and v3['tolerance']==1.e-4
    water=read('GENFP_TOP2_WATER_2026-12-13')
    assert water['adapter']['lambda_fail']==.5
    linear=read('NEURAL_PHYSARUM_V2_PRESSURE_STABILITY_2026-12-09')['linear']
    earlier=read('NEURAL_PHYSARUM_V2_OTHER_LINEAR_2026-12-08')
    ext=read('GENFP_TOP2_LINEAR_2026-12-13')
    assert linear['intervention']=='sparse'
    assert len(linear['best_epochs'])==5 and len(ext['seeds'])==2
    assert ext['task']['gamma']==ext['task']['lambda_fail']==.5
    records=[]
    for key,res in linear['formal'].items():
        group=('real_' if key in ('ieee','sndlib','tokyo') else 'synthetic_')+key
        n=res['15']['seed_graphs']//5
        records.append(dict(group=group,method='NP sparse',seeds=5,n=n,scored=None,feasible=None,
                            mean_pct=res['15']['mean_gap_vs_reference_pct'][1],train='144+48',formal=False))
        for m in ('fsnet','pinet'):
            r=ext['models'][m]['groups'][group]
            assert r['n_graphs']==n and r['n_evaluated']==2*n
            records.append(dict(group=group,method=m,seeds=2,n=n,scored=r['scored'],
                              feasible=r['feasible_1e6'],mean_pct=r['mean_delta_vs_ref_pct'],
                              train='192 dense',formal=False))
    export('LINEAR_DEV',records)
    endpoints=[]
    for city,d in v3['cities'].items():
        assert d['adapter']['lambda_fail']==0.
        for r in ours['delivery']:
            if r['city']!=city:
                continue
            endpoints.append(dict(city=city,arm=r['arm'],seed=r['seed'],served=r['ok'],objective=r['obj'],
                                diss_kw=r['diss'],gap=r['gap'],step=15,gga=r['gga'],audit=r['offline'],formal=False))
        for m in ('fsnet','unit','fixed','np','W1','S'):
            for r in d['methods'][m]['details']:
                endpoints.append(dict(city=city,arm=m,seed=r['seed'],served=r['served'],
                                    objective=r['objective'],diss_kw=r['diss_kw'],gap=r['deficit_m'],
                                    step=r['delivery_step'],gga=r['gga'],audit=r['offline_gga'],formal=False))
    assert len(endpoints)==80 and len(records)==18
    export('WATER_NOMINAL_DEV',endpoints)
    cmp=[]
    for method in ('both','preview','fsnet','unit','fixed','np','W1','S'):
        for r in endpoints:
            if r['arm']!='plain':
                continue
            match,=[v for v in endpoints if v['city']==r['city'] and v['arm']==method
                    and (v['seed']==r['seed'] or v['seed'] is None)]
            ok=r['served'] and match['served']
            cmp.append(dict(city=r['city'],seed=r['seed'],reference=method,reference_seed=match['seed'],
                       plain_ok=r['served'],reference_ok=match['served'],
                       delta_pct=100*(r['objective']/match['objective']-1) if ok else None,
                       plain_gga=r['gga'],reference_gga=match['gga'],reference_step=match['step'],formal=False))
    export('NOMINAL_PAIRS_DEV',cmp)
    metadata=dict(inputs=MANIFEST,protocol=hashlib.sha256((ROOT/'docs/baselines/GENFP_BASELINE_AND_TASK_PROTOCOL_2026-12-09.md').read_bytes()).hexdigest(),
             formal=False,linear_task=ext['task'],linear_external_seeds=ext['seeds'],
             other_linear={k:dict(seeds=[r['seed'] for r in v['seeds']],task=v['seeds'][0]['task']) for k,v in earlier.items()},
             water_synthetic_external=water['adapter'],water_current_fail_weight=0.,
             linear_external_commits=[ext['models']['pinet']['upstream_commit'],ext['models']['fsnet']['author_commit']],
             coverage={k:dict(served=sum(r['served'] for r in endpoints if r['arm']==k),
                         n=sum(r['arm']==k for r in endpoints)) for k in sorted({r['arm'] for r in endpoints})})
    (RES/(NAME+'.json')).write_text(json.dumps(metadata,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(len(records),len(endpoints),len(cmp),metadata['coverage'])


if __name__=='__main__':
    main()
