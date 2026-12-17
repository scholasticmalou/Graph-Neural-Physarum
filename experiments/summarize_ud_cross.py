"""Per-topology estimates and paired bootstrap for the UD ignition diagnostic."""
import csv
from functools import lru_cache
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

import numpy as np

ROOT = Path(__file__).resolve().parent
NAME = "GENFP_UD_FIRST_CROSS_2026-12-13"
CELLS = ('OO', 'ON', 'NO', 'NN')
METRICS = ('first', 'new1', 'cured', 'gap', 'ok', 'clean', 'new', 'area')
PROBE_PAIRS = [('rayN','rayO'), ('NwithO_eq','NO'), ('OwithN_eq','OO'),
               ('B_eq','OO'), ('O0','OO'), ('O0_eq','OO'), ('M0','M'), ('M0_eq','M_eq')]
TOL = 1e-4


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


@lru_cache(None)
def draws(n):
    return np.random.default_rng(191276).integers(0, n, size=(5000,n))


def estimate(bygraph):
    x = np.array([fmean(v) for v in bygraph.values()])
    boot = x[draws(len(x))].mean(1)
    return dict(value=float(x.mean()), ci95=np.quantile(boot,[.025,.975]).tolist(),
                graphs=len(x), pos=int((x>0).sum()), neg=int((x<0).sum()))


def contrast(rows, fn):
    values = defaultdict(list)
    for r in rows:
        values[r['key']].append(fn(r))
    return estimate(values)


def parts(rows, field):
    # All fields except gap and area are binary. Use the bad-event orientation.
    def linear(r, weights):
        vals = [r['cells'][k][field] for k in CELLS]
        sign = -1 if field in {'first','cured','ok','clean'} else 1
        return sign * sum(v*w for v,w in zip(vals,weights,strict=True))
    vectors = dict(total=(-1,0,0,1), amount=(-.5,.5,-.5,.5), policy=(-.5,-.5,.5,.5),
                   interaction=(1,-1,-1,1), at_old=(-1,0,1,0), at_new=(0,-1,0,1),
                   increase_old=(-1,1,0,0), increase_new=(0,0,-1,1))
    out = {name:contrast(rows, lambda r:linear(r,w)) for name,w in vectors.items()}
    assert abs(out['total']['value']-out['amount']['value']-out['policy']['value']) < 1e-10
    return out


def metrics(values):
    record = dict(n=len(values))
    for k in ('first','new1','cured','ok','clean','new','reopened'):
        if k in values[0]:
            record[k] = sum(v[k] for v in values)
    for k in ('tv','gap','original_gap','new_gap','diss1','area','next_tv','final_gap','diss'):
        if k in values[0]:
            record[k] = fmean(v[k] for v in values)
    if 'path' in values[0]:
        record.update(first_lost=sum(v['first'] and v['reopened'] for v in values),
                      lost_t2=sum(v['first'] and v['path'][1]>TOL for v in values),
                      new_t2plus=sum(v['new'] and not v['new1'] for v in values),
                      gap2=fmean(v['path'][1] for v in values),
                      mean_path=np.array([v['path'] for v in values]).mean(0).tolist())
    if 'scale' in values[0]:
        record.update(max_error=max(v['error'] for v in values),
                      median_scale=median(v['scale'] for v in values),
                      spread_gt6=sum(v['spread']>6+1e-10 for v in values))
    return record


def subset(rows, detailed=False):
    fields = (*CELLS,*rows[0]['probes'])
    out = {k:metrics([r['cells'][k] if k in CELLS else r['probes'][k] for r in rows])
           for k in fields}
    out['meta'] = dict(topologies=len({r['key'] for r in rows}),
                       low_gain=sum(r['low_gain'] for r in rows), edges=sum(r['edges'] for r in rows),
                       old_smaller=sum(r['cells']['OO']['tv']<r['cells']['NN']['tv'] for r in rows),
                       betaO=median(r['betaO'] for r in rows),betaN=median(r['betaN'] for r in rows),
                       betaN_higher=sum(r['betaN']>r['betaO'] for r in rows))
    if detailed:
        out['effect'] = {k:parts(rows,k) for k in METRICS}
        def get(r,k):
            return r['cells'][k] if k in CELLS else r['probes'][k]
        out['probes'] = {i+'-'+j: {k:contrast(rows, lambda r:get(r,i)[k]-get(r,j)[k])
                                    for k in ('first','new1','cured','gap')}
                         for i,j in PROBE_PAIRS}
        for i,j in [('NO','OO'),('NN','ON'),('NO','NN'),('ON','OO')]:
            valid = [r for r in rows if get(r,i)['ok'] and get(r,j)['ok']]
            out['power_'+i+'-'+j] = dict(n=len(valid), geo_pct=100*np.expm1(
                fmean(np.log(get(r,i)['diss']/get(r,j)['diss']) for r in valid))) if valid else None
    return out

def main():
    source = ROOT/'audit_ud_cross.py'
    code = digest(source)
    summary = dict(code=code, files={}, groups={}, calls=defaultdict(int))
    rows, detail = [], []
    for job in range(100):
        if job%20>=10:
            continue
        f = ROOT/f'cross_{job}.json'
        trial = json.loads(f.read_bytes())
        assert trial['i']==job and trial['code']==code
        assert trial['lock']=='3d21dd9ab37cfc66705d2ae7ec2eecff14334ed5f5bcf010a7dcd9d476e5cdb5'
        summary['files'][job] = digest(f)
        for k,v in trial['calls'].items():
            summary['calls'][k]+=v
        rows.extend(trial['rows'])
    assert len(rows)==1600==len({(r['key'],r['task'],r['head'],r['seed']) for r in rows})
    assert all(r['onset']==1 for r in rows)
    for r in rows:
        for key in CELLS:
            z = r['cells'][key]
            assert abs(z['tv']-r['cells'][key[1]*2]['tv'])<=1.e-8
            assert z['first']==(z['path'][0]<=TOL) and z['ok']==(z['path'][-1]<=TOL)
            assert z['clean']==(not z['new'] and z['ok'])
            detail.append(dict(**{k:r[k] for k in ('tag','key','head','seed','size','task','betaO','betaN')},
                               cell=key,scale=z.get('scale',1),error=z.get('error',0),
                               **{k:z[k] for k in ('tv','first','cured','new1','gap','original_gap',
                                  'new_gap','n_new','diss1','next_tv','area','ok','clean','new','reopened','diss')},
                               **{'T'+str(i+1):v for i,v in enumerate(z['path'])}))
    groups = defaultdict(list)
    for r in rows:
        labels = ['all',r['tag']]
        if r['tag']!='holdout':
            labels.append('prior4')
        for label in labels:
            for sub in ['all', 'seed'+str(r['seed']), 'head'+str(r['head']), r['size']]:
                groups['/'.join((label,r['task'],sub))].append(r)
    for k, sub in groups.items():
        summary['groups'][k]=subset(sub,k.endswith('/all') and k.split('/')[0] in ('all','prior4','holdout'))
    with (ROOT/(NAME+'_delivery.csv')).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=detail[0].keys())
        writer.writeheader()
        writer.writerows(detail)
    target=ROOT/(NAME+'.json')
    target.write_text(json.dumps(summary,allow_nan=False))
    print('verified',len(rows),len(detail),digest(target))


if __name__ == '__main__':
    main()
