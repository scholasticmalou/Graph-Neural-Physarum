"""Nested outcomes on sealed P0 traces. No changes to weights or trajectories."""
from collections import Counter
import csv
import hashlib
import json
from math import expm1, log
from pathlib import Path
from statistics import fmean
import sys

import numpy as np

NAME = 'GENFP_ABSOLUTE_SERVICE_P0_2026-12-14'
P, OLD, DEST = (Path(s) for s in sys.argv[1:])
report = json.loads((P/(NAME+'.json')).read_text())


def rows(suffix):
    path = P/(NAME+'_'+suffix+'.csv')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==report['tables'][path.name]
    with path.open(encoding='utf-8-sig',newline='') as f:
        return [r for r in csv.DictReader(f) if r['task']=='wide']


def count_paths(folder,arm):
    """Condition on a fully served graph at t, compare proposal versus executed t+1."""
    counts = Counter()
    for f in sorted((folder/'eval').glob('*_wide_sec*.npz')):
        with np.load(f) as z:
            current = np.vstack([z['start_room'][None],z['actual_room']])
            def fails(x):
                return ((x < -1.e-4)&z['target']).any(-1)
            actual,raw,warning = map(fails,(current,z['base_room'],z['pred_room']))
        mask = ~actual[:-1]
        for a,b,c in zip(warning[mask],raw[mask],actual[1:][mask],strict=True):
            counts[f'{int(a)}{int(b)}{int(c)}']+=1
    numbers = report['metrics']['wide']['all'][arm+'_sec']['alarm']
    assert sum(counts.values())==numbers['served_steps']
    for j,k in enumerate(('alarms','raw_crosses','crosses')):
        assert sum(v for key,v in counts.items() if key[j]=='1')==numbers[k]
    return dict(sorted(counts.items()))


def compare(x,y,i='',j=''):
    assert x.keys()==y.keys()
    states = Counter(x[k][i+'ok']+y[k][j+'ok'] for k in x)
    common = [k for k in x if x[k][i+'ok']==y[k][j+'ok']=='1']
    pct = 100*expm1(fmean(log(float(y[k][j+'power'])/float(x[k][i+'power'])) for k in common))
    return dict(counts=states,geometric_kW_change_pct=pct)


def run():
    paths = rows('PATHS')
    train = rows('TRAIN')
    pairs = {}
    for label in ('rel','abs'):
        for arm in ('plain','sec'):
            d = {(r['panel'],r['offset'],r['seed']):r for r in paths if r['regime']==label and r['arm']==arm}
            assert len(d)==800
            pairs[label+'_'+arm] = d
    out = dict(raw_alarm_actual_key='bits: forecast danger, raw crossing, executed crossing',
               transitions_key='bits: left policy delivered at T15, right policy delivered at T15',
               report=hashlib.sha256((P/(NAME+'.json')).read_bytes()).hexdigest(),
               source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    for arm in ('plain','sec'):
        ref,cur = [pairs[k+'_'+arm] for k in ('rel','abs')]
        joint = [k for k in ref if ref[k]['states'][3]==cur[k]['states'][3]=='1']
        data = dict(t3_common=len(joint),t3_to_terminal=Counter(ref[k]['ok']+cur[k]['ok'] for k in joint))
        training = {(r['regime'],r['key'],r['seed'],r['head']):r for r in train if r['arm']==arm}
        legacy = [t[1:] for t,r in training.items() if t[0]=='rel' and r['relost']=='1']
        data['recovered'] = sum(int(training[('abs',*k)]['ok']) for k in legacy)
        data['silent_recovered'] = sum(int(training[('abs',*k)]['ok']) for k in legacy
                                       if training[('rel',*k)]['old_silent_end']=='1')
        out[arm] = data
    for label,folder in [('rel',OLD),('abs',P)]:
        out[label+'_forecast_raw_actual'] = count_paths(folder,label)
        out[label+'_first_stop'] = Counter(r['ok']+r['stop_next_ok'] for r in pairs[label+'_sec'].values()
                                          if int(r['stop_t'])<15)
    out['stop_key'] = 'bits: original T15 success, original next state would be safe'
    out['old_stop_vs_new_stop'] = compare(pairs['rel_sec'],pairs['abs_sec'],'stop_','stop_')
    out['old_stop_vs_new_fixed'] = compare(pairs['rel_sec'],pairs['abs_sec'],'stop_','')
    best = {label:{key:dict(ok=r['ever'],power=r['best_power']) for key,r in paths.items()}
            for label,paths in pairs.items()}
    out['best_verified'] = {a+'_vs_'+b:compare(best[a],best[b]) for a,b in (
        ('rel_plain','abs_plain'),('rel_sec','abs_sec'),('abs_plain','abs_sec'),('rel_plain','rel_sec'))}
    dest = DEST/(NAME+'_DECOMP.json')
    dest.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False),encoding='utf-8')
    print(dest)


if __name__=='__main__':
    run()
