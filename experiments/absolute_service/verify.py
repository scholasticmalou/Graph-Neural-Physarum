"""Independent, CPU-only check of the archived training and T15/preview conclusions."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

NAME = 'GENFP_ABSOLUTE_SERVICE_P0_2026-12-14'
TOL = 1.e-4


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def read(f):
    return json.loads(f.read_text(encoding='utf-8'))


def read_csv(f):
    with f.open('r',encoding='utf-8-sig',newline='') as y:
        return list(csv.DictReader(y))


def check_lock(p,old):
    lock = read(p/'sealed.json')
    for device in ('cpu','cuda'):
        gate = read(p/f'gate_{device}.json')
        assert gate['verified'] and gate['seed_hashes']==lock['gate']['seed_hashes']
        assert all(z['new'][1]==z['old'][1] and z['norm']>0 for z in gate['checks'])
    assert len(lock['runs'])==4
    for name,item in lock['runs'].items():
        assert sha(p/name/'history.json')==item['history']
        assert sha(p/name/'e12.pt')==item['weights']
        assert item['protocol']==sha(p/(NAME+'.md'))
        steps = read(p/name/'history.json')
        legacy = read(old/name/'history.json')
        assert item['initial']==read(old/'sealed.json')['runs'][name]['initial']
        assert len(steps)==len(legacy)==192
        for x,y in zip(steps,legacy):
            assert all(x[k]==y[k] for k in ('step','task','head','ids','nom','rate'))
            assert np.isfinite(x['loss']+[x['grad'],x['norm']]).all()
        assert steps[0]['loss'][1:]==legacy[0]['loss'][1:]


def main(p,old):
    result = read(p/(NAME+'.json'))
    check_lock(p,old)
    assert sha(p/'sealed.json')==result['seal'] and sha(p/'summarize.py')==result['code']
    assert sha(p/'evaluated.json')==result['evaluation']
    for f,d in result['tables'].items():
        assert sha(p/f)==d
    train = read_csv(p/(NAME+'_TRAIN.csv'))
    assert len(train)==2048
    for label in ('relative','absolute'):
        index = p/f'{label}_audit.json'
        assert result['audits'][label]==sha(index)
        for f,digest in read(index)['files'].items():
            src = p/'training_audit'/f
            assert sha(src)==digest
            for r in read(src)['rows']:
                loss = np.log((.25+np.maximum(TOL,np.array(r['gap'])))/(.25+TOL))
                np.testing.assert_allclose(loss,r['abs_loss'],atol=1.e-14)
                assert bool(r['ok'])==(r['gap'][-1]<=TOL)
    rows = read_csv(p/(NAME+'_PATHS.csv'))
    assert len(rows)==9600 and not ({r['key'] for r in train}&{r['key'] for r in rows})
    entry = {(r['regime'],int(r['panel']),r['task'],r['arm'],int(r['seed']),int(r['offset'])):r for r in rows}
    assert len(entry)==9600
    for regime,folder in [('rel',old),('abs',p)]:
        idx = read(folder/'evaluated.json')
        for i in range(100):
            header = folder/'eval'/f'{i}.json'
            assert sha(header)==idx['files'][str(i)]
            shard = read(header)
            assert shard['stamp']==idx['stamp']
            for m in shard['rows']:
                file = header.parent/m['file']
                assert sha(file)==m['sha']
                with np.load(file) as z:
                    mask = z['target']
                    levels = np.concatenate((z['start_room'][None],z['actual_room']),0)
                    feasible = (np.where(mask,levels,np.inf).min(-1)>=-TOL)
                    power = z['actual_kw']
                    sec = m['arm']=='sec'
                    if sec:
                        safe = np.where(mask,z['pred_room'],np.inf).min(-1)>=-TOL
                for j,topo in enumerate(shard['keys']):
                    r = entry[regime,i,m['task'],m['arm'],m['seed'],j]
                    assert r['key']==topo and int(r['head'])==shard['head']
                    good = feasible[:,j].tolist()
                    assert ''.join('1' if v else '0' for v in good)==r['states']
                    assert int(r['ok'])==good[-1] and float(r['power'])==power[-1,j]
                    assert int(r['relost'])==(any(good[1:]) and not good[-1])
                    if any(good[1:]):
                        assert min(power[t-1,j] for t in range(1,16) if good[t])==float(r['best_power'])
                    if sec:
                        stop = next((t for t in range(15) if good[t] and not safe[t,j]),15)
                        assert int(r['stop_t'])==stop and int(r['stop_ok'])==good[stop]
                    else:
                        assert not r['stop_t']
        for task in ('wide','tight','nominal'):
            for arm in ('sec','plain'):
                part = [r for r in rows if r['task']==task and r['regime']==regime and r['arm']==arm]
                agg = result['metrics'][task]['all'][regime+'_'+arm]
                assert len(part)==800
                for k in ('ok','ever','relost','first','t3','reopen','clean','loss','rescued'):
                    assert agg[k]==sum(int(v[k]) for v in part)
                if arm=='sec':
                    assert agg['alarm']['ok']==sum(int(v['stop_ok']) for v in part)
    print('PASS: 4 matched E12, 768 updates, 2048 training traces, 1200 packets, 9600 trajectories.')


if __name__=='__main__':
    main(*(Path(x) for x in sys.argv[1:3]))
