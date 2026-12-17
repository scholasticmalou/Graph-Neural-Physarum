"""Independent checks for a finished Sec-PPR bundle. Standard library + NumPy."""
import csv
import gzip
from collections import Counter
import json
import hashlib
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
NAME = 'GENFP_SEC_PPR_2026-12-14'


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text())


def verify_source():
    sealed = read(ROOT/'sealed.json')
    gates = [read(ROOT/f'gate_{d}.json') for d in ('cpu','cuda')]
    assert gates[0]==sealed['gate']
    for gate in gates:
        assert gate['verified'] and min(gate['norms'])>0 and gate['anti']>0
        assert gate['seed_hashes']==gates[0]['seed_hashes']
        assert gate['hashes']==gates[0]['hashes']
        for path,h in gate['hashes'].items():
            if Path(path).name in ('genfp_sec_ppr.py','train_sec.py','train_single_o_pair.py',
                                    'genfp_single_preview.py',NAME+'.md'):
                assert h==digest(ROOT/Path(path).name),path
    assert len(sealed['runs'])==4
    for s in (0,1):
        pair = []
        for k in ('plain','sec'):
            key = k+str(s)
            meta = sealed['runs'][key]
            assert meta['weights']==digest(ROOT/key/'e12.pt')
            assert meta['initial']==gates[0]['seed_hashes'][s]
            f = ROOT/key/'history.json'
            assert digest(f)==meta['history']
            log = read(f)
            assert len(log)==192 and all(v['step']==i+1 for i,v in enumerate(log))
            assert np.isfinite([v['loss'] for v in log]).all()
            for field,count in [('nominal_calls',7104),('other_calls',3360),('n1_calls',0)]:
                assert meta['calls'][field]==count
            pair.append(log)
        left,right = pair
        assert left[0]['loss']==right[0]['loss']
        for i in range(192):
            assert all(left[i][k]==right[i][k] for k in ('ids','nom','task','rate','head'))
    return sealed


def verify_tables():
    report = read(ROOT/(NAME+'.json'))
    assert report['code']==digest(ROOT/'report_sec.py')
    assert report['seal']==digest(ROOT/'sealed.json')
    assert report['evaluation']==digest(ROOT/'evaluated.json')
    for f,h in report['tables'].items():
        assert digest(ROOT/f)==h,f
    paths = {}
    def key(r):
        return (r['task'],r['arm'],r['seed'],r['head'],r['key'])
    with (ROOT/(NAME+'_PATHS.csv')).open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            paths[key(row)] = row
    assert len(paths)==4800
    counts = Counter()
    with gzip.open(ROOT/(NAME+'_STEPS.csv.gz'),'rt',encoding='utf-8-sig') as f:
        for z in csv.DictReader(f):
            k = key(z)
            counts[k]+=1
            assert counts[k]==int(z['t'])
            if z['t']=='15':
                assert abs(float(z['actual_power'])-float(paths[k]['power']))<1.e-9
                assert abs(float(z['actual_depth'])-float(paths[k]['final_gap']))<1.e-9
                assert (float(z['actual_depth'])<=1.e-4)==bool(int(paths[k]['ok']))
            if z['arm']=='sec':
                assert abs(float(z['blind_shift'])-float(z['mask_preview']))<1.e-10
    assert len(counts)==len(paths) and set(counts.values())=={15}
    for task in ('tight','wide','nominal'):
        row = report['metrics'][task]['all']
        for arm in ('plain','sec'):
            rows = [v for v in paths.values() if v['task']==task and v['arm']==arm]
            assert len(rows)==800
            assert len({v['key'] for v in rows})==200
            for field in ('ok','clean','ever','reopen','mixed','loss','tail','stalled'):
                assert row[arm][field]==sum(int(v[field]) for v in rows)
        assert row['paired']['sec_only']-row['paired']['plain_only']==row['sec']['ok']-row['plain']['ok']
    return paths


def verify_raw(paths):
    idx = read(ROOT/'evaluated.json')
    assert idx['stamp']['code']==digest(ROOT/'evaluate_sec.py')
    assert idx['stamp']['seal']==digest(ROOT/'sealed.json')
    seen = set()
    for no,h in idx['files'].items():
        header = ROOT/'eval'/(no+'.json')
        assert digest(header)==h
        meta = read(header)
        assert meta['stamp']==idx['stamp']
        starts = {}
        for run in meta['rows']:
            file = header.parent/run['file']
            assert digest(file)==run['sha']
            with np.load(file) as z:
                valid = z['target']
                x0 = z['x'][0]
                label = (run['task'],run['seed'])
                if label not in starts:
                    starts[label] = x0
                else:
                    assert np.array_equal(starts[label],x0)
                if run['arm']=='sec':
                    # Current need, predicted relief and predicted harm occupy distinct nonnegative slots.
                    slots = z['slots']
                    assert slots.shape[-1]==14 and np.isfinite(slots).all()
                    assert (slots[...,3:9]>=0).all() and (slots[...,3:9]<=1.).all()
                    assert z['base'].shape==z['actual'].shape
                a = z['actual_room']
                first = z['start_room']
                bad = np.concatenate([first[None],a],axis=0)<-1.e-4
                bad &= valid[None]
                restored = bad[:-1]&~bad[1:]
                newly = ~bad[:-1]&bad[1:]
                joint = (restored.any(2)&newly.any(2)).sum(0)
                good = ~bad.any(2)
                for j,k in enumerate(meta['keys']):
                    label = (run['task'],run['arm'],str(run['seed']),str(meta['head']),k)
                    assert label not in seen
                    seen.add(label)
                    row = paths[label]
                    assert int(row['ok'])==good[-1,j]
                    assert int(row['mixed'])==joint[j]
                    assert int(row['clean'])==(good[-1,j] and not (bad[1:,j]&~bad[0,j]).any())
                    assert int(row['reopen'])==(good[:-1,j]&~good[1:,j]).any()
                    assert int(row['relost'])==(good[1:,j].any() and not good[-1,j])
    assert seen==set(paths)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    verify_source()
    traces = verify_tables()
    if '--tables-only' not in sys.argv[1:]:
        verify_raw(traces)
    print('VERIFIED: 4 checkpoints; 768 updates; 4800 trajectories; 72000 actions')
