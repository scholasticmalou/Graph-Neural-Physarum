"""Verify frozen decisions and reduce paired closed-loop and substitute-availability results."""
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
REPAIR = Path('/mnt/data01/Zhangxuheng/bioai_sec_repair_20261214_2O8YIw')
NAME = 'GENFP_COORD_BRANCH_2026-12-14'
ARMS = ('sec','point','coord')
TOL = 1.e-4


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def read(file):
    return json.loads(file.read_text())


def save(label,rows):
    file = ROOT/f'{NAME}_{label}.csv'
    with file.open('w',encoding='utf-8-sig',newline='') as f:
        table = csv.DictWriter(f,fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)
    return sha(file)


def cases():
    table = REPAIR/'GENFP_SEC_REPAIR_2026-12-14_CASES.csv'
    assert sha(table)=='7ac1a42841f3a90eeb2aae966801e50c0a87fce907ceb5b22415b552d9e71289'
    with table.open(encoding='utf-8-sig') as f:
        return {v['id']:v for v in csv.DictReader(f)}


def paired(rows):
    groups = defaultdict(list)
    for key,v in rows:
        groups[key].append(v)
    m = np.array([[sum(v),len(v)] for v in groups.values()])
    n = len(m)
    sample = np.random.default_rng(1214).integers(n,size=(5000,n))
    b = m[sample].sum(1)
    return dict(graphs=n,n=len(rows),mean=float(m[:,0].sum()/m[:,1].sum()),
                ci=np.quantile(b[:,0]/b[:,1],[.025,.975]).tolist())


def gm(x):
    return 100*math.expm1(fmean(x)) if x else None


def trajectory(meta,z,arm,j,ref):
    k = ARMS.index(arm)
    room = z['room'][:,k,j]
    bad = room < -TOL
    ok = ~bad.any(1)
    rec = bad[:-1]&~bad[1:]
    lost = (~bad[:-1])&bad[1:]
    gap = (-room.min(1)).clip(min=0)
    first = np.where(ok[1:])[0]+1
    power = z['power'][:,k,j]
    d = np.abs(z['next'][:,k,j]-z['x'][:,k,j]).sum(1)*.5
    delta = np.abs(z['next'][:,k,j]-z['prior'][:,k,j]).sum(1)*.5
    base = z['prior'][:,0,j]
    match = base if arm=='sec' else z['fixed'][:,k-1,j]
    fixed = z['room'][1:,0,j] if arm=='sec' else z[arm+'_room'][:,j]
    f0 = z['room'][1:,0,j]<-TOL
    f1 = fixed < -TOL
    b = f0.any(1)
    u = f1.any(1)
    return dict(**meta,arm=arm,ok=int(ok[-1]),ever=int(len(first)>0),first=int(ok[1]),
        first_t=int(first[0]) if len(first) else -1,clean=int(ok[-1] and not (bad[1:]&~bad[0]).any()),
        reopen=int((ok[:-1]&~ok[1:]).any()),relost=int(len(first)>0 and not ok[-1]),
        loss=int(lost.sum()),restore=int(rec.sum()),mixed=int((lost.any(1)&rec.any(1)).sum()),
        under15=int(bad[-1].sum()),area=float(gap[1:].sum()),end_gap=float(gap[-1]),
        stalled=int((~ok[11:]).all() and d[10:].max()<=.001),
        power=float(power[-1]),w1=float(ref['diss']),w1_ok=bool(ref['ok']),
        move=float(d.sum()),net=float(np.abs(z['next'][-1,k,j]-z['x'][0,k,j]).sum()*.5),
        active=int((z['gate'][:,k,j]>0).sum()),changed=int((delta>1e-10).sum()),
        frozen_shift=float(np.abs(match-base).sum()*.5),
        fixed_gain=int((b&~u).sum()),fixed_loss=int((~b&u).sum()),
        fixed_restore=int((f0&~f1).sum()),fixed_hurt=int((~f0&f1).sum()))


def old_case(meta,z,j,t,prior):
    before = z['room'][t,0,j]
    after = z['room'][t+1,0,j]
    stored = read(REPAIR/'shards'/f"{meta['panel']}.json")
    r = next(row for row in stored['cases'] if row['id']==prior['id'])
    assert prior['key']==meta['key'] and prior['seed']==str(meta['seed'])
    nodes = np.array(r['users'])
    assert np.max(np.abs(after[nodes]-r['actual_gap']))<1.e-7
    assert np.max(np.abs(before[nodes]-r['before']))<1.e-7
    assert abs(z['amount'][t,0,j]-r['radius'])<1.e-9
    out = dict(**meta,id=prior['id'],t=t+1,ori=int(prior['actual']),receive=int(prior['receive']),
               n=len(nodes),old_unserved=int((after[nodes]<-TOL).sum()),radius=r['radius'])
    for arm in ARMS:
        room = after if arm=='sec' else z[arm+'_room'][t,j]
        power = z['power'][t+1,0,j] if arm=='sec' else z[arm+'_power'][t,j]
        harmed = room[r['protected']]<-TOL
        out.update({arm+'_guard':int(not harmed.any()),arm+'_whole':int(room.min()>=-TOL),
                    arm+'_loss':int(harmed.sum()),arm+'_target_loss':int((room[nodes]<-TOL).sum()),
                    arm+'_gap':float(max(0.,-room.min())),arm+'_cost':float(100*(power/r['power']-1))})
    assert out['sec_guard']==out['ori']
    return out


def load():
    index = read(ROOT/'evaluated.json')
    assert sha(ROOT/'assess.py')==index['stamp']['code']
    assert sha(ROOT/'locked.json')==index['stamp']['lock']
    previous = cases()
    table,scenarios,split = [],[],[]
    ledger = defaultdict(Counter)
    for i in range(100):
        file = ROOT/'eval'/f'{i}.json'
        assert sha(file)==index['files'][str(i)]
        raw = read(file)
        assert raw['stamp']==index['stamp']
        for entry in raw['rows']:
            file = ROOT/'eval'/entry['file']
            assert sha(file)==entry['sha']
            with np.load(file) as npz:
                z = dict(npz)
            assert z['x'].shape[:3]==(15,3,8)
            assert np.array_equal(z['x'][1:],z['next'][:-1])
            assert (abs(z['next'].sum(-1)-1.)<1.e-9).all()
            np.testing.assert_allclose(np.maximum(z['y']-z['next'],0),
                                       np.maximum(z['y']-z['prior'],0),rtol=0,atol=1.e-10)
            assert np.all(z['next'][z['gate']==0]==z['prior'][z['gate']==0])
            assert np.max(abs(z['fixed'][0]-z['next'][0,1:]))<1.e-10
            kept = entry['cost']
            for k in ('history','terminal','fixed'):
                ledger[k].update(kept[k])
            for clock in kept['policy']:
                ledger['policy'].update(clock)
            ledger['instrumentation']['paired_seconds']+=kept['branch_pair_seconds']
            for j,key in enumerate(raw['keys']):
                meta = dict(key=key,seed=entry['seed'],task=entry['task'],tag=raw['tag'],head=raw['head'],
                            size=raw['part'].split('_')[-1],offset=j,panel=i)
                for arm in ARMS:
                    table.append(trajectory(meta,z,arm,j,entry['w1'][j]))
                if entry['task']=='wide':
                    for t in range(15):
                        label = f"{i}:{entry['seed']}:{j}:{t+1}"
                        if label in previous:
                            scenarios.append(old_case(meta,z,j,t,previous[label]))
            for v in entry['split']:
                split.append(dict(key=raw['keys'][v['offset']],task=entry['task'],tag=raw['tag'],
                                  seed=entry['seed'],head=raw['head'],panel=i,**v))
    assert len(table)==7200 and len(scenarios)==458 and sum(v['n'] for v in scenarios)==537
    assert len({r['id'] for r in scenarios})==458
    return table,scenarios,split,dict(ledger)


def metrics(rows):
    by = {arm:[r for r in rows if r['arm']==arm] for arm in ARMS}
    summary = {}
    for k,arm in by.items():
        q = {field:sum(v[field] for v in arm) for field in (
            'ok','ever','first','clean','reopen','relost','loss','restore','mixed','under15','stalled',
            'active','changed','fixed_gain','fixed_loss','fixed_restore','fixed_hurt')}
        q['n'] = len(arm)
        for field in ('area','end_gap','move','net','frozen_shift'):
            q[field] = fmean(v[field] for v in arm)
        q['vs_w1'] = gm([math.log(v['power']/v['w1']) for v in arm if v['ok'] and v['w1_ok']])
        q['tail'] = sum(v['power']>1.1*v['w1'] for v in arm if v['ok'] and v['w1_ok'])
        summary[k] = q
    for a,b in [('coord','point'),('coord','sec'),('point','sec')]:
        pair = list(zip(by[a],by[b],strict=True))
        assert all((r['key'],r['head'],r['seed'])==(s['key'],s['head'],s['seed']) for r,s in pair)
        q = {}
        for k in ('ok','clean','area','loss','mixed'):
            q[k] = paired([(r['key'],r[k]-s[k]) for r,s in pair])
        q.update(won=sum(r['ok']>s['ok'] for r,s in pair),lost=sum(r['ok']<s['ok'] for r,s in pair))
        logs = [(r['key'],math.log(r['power']/s['power'])) for r,s in pair if r['ok'] and s['ok']]
        if logs:
            q['power'] = paired(logs)
            q['pct'] = gm([b0 for _,b0 in logs])
            q['pct_ci'] = [100*math.expm1(v) for v in q['power']['ci']]
        summary[a+'_vs_'+b] = q
    return summary


def outcomes(items):
    results = {}
    for arm in ARMS:
        rec = dict(n=len(items))
        for k in ('guard','whole','loss','target_loss'):
            rec[k] = sum(v[arm+'_'+k] for v in items)
        rec['guard_gain'] = sum(v[arm+'_guard'] and not v['ori'] for v in items)
        rec['guard_loss'] = sum(not v[arm+'_guard'] and v['ori'] for v in items)
        rec['power_pct'] = float(np.median([v[arm+'_cost'] for v in items]))
        results[arm] = rec
    results['difference'] = paired([(v['key'],v['coord_guard']-v['point_guard']) for v in items])
    return results


def split_results(items):
    out = {}
    for mode in ARMS[1:]:
        v = [r for r in items if r['arm']==mode]
        assert v
        q = {k:float(np.mean([r[k] for r in v])) for k in ('delta_score','delta_share','tv')}
        for k,zero in [('delta_score',1.e-9),('delta_share',1.e-11)]:
            q[k+'_pos'] = sum(r[k]>zero for r in v)
            q[k+'_neg'] = sum(r[k]<-zero for r in v)
        q.update(n=len(v),graphs=len(set(r['key'] for r in v)),
                 up=sum(r['after']>r['before']+1.e-6 for r in v),
                 down=sum(r['after']<r['before']-1.e-6 for r in v),
                 service_gain=sum(r['ok'] and not r['old_ok'] for r in v),
                 service_loss=sum(not r['ok'] and r['old_ok'] for r in v),
                 cost=gm([math.log(r['power']/r['baseline']) for r in v]))
        q['target_response'] = paired([(r['key'],r['after']-r['before']) for r in v])
        out[mode] = q
    return out


def main():
    rows,mech,split,clock = load()
    tables = {k:save(k,v) for k,v in [('PATHS',rows),('ACTIONS',mech),('SPLIT',split)]}
    stat = {}
    for task in ('wide','tight','nominal'):
        r = [v for v in rows if v['task']==task]
        assert len(r)==2400 and len({v['key'] for v in r})==200
        groups = dict(all=r)
        for field in ('seed','tag','head'):
            for key in sorted({x[field] for x in r}):
                groups[f'{field}_{key}'] = [x for x in r if x[field]==key]
        for name in ('id','ood'):
            for h in (0,1):
                groups[name+str(h)] = [v for v in r if v['size']==name and v['head']==h]
        stat[task] = {k:metrics(v) for k,v in groups.items()}
    assert [stat[k]['all']['sec']['ok'] for k in ('nominal','tight','wide')]==[800,792,618]
    sets = {'all':mech,'failed':[r for r in mech if not r['ori']],
            'rescued':[r for r in mech if r['ori']],'oracle':[r for r in mech if r['receive'] and not r['ori']]}
    assert len(sets['oracle'])==224 and len(sets['failed'])==390
    for s in (0,1):
        sets[f'fail{s}'] = [r for r in sets['failed'] if r['seed']==s]
    locked = read(ROOT/'locked.json')
    train = {}
    for k,meta in locked['trials'].items():
        f = ROOT/k/'history.json'
        assert sha(f)==meta['history'] and sha(ROOT/k/'e12.pt')==meta['file']
        history = read(f)
        train[k] = dict(active=sum(r['n'] for r in history),updates=len(history),
                        norms=sum(r['grad']>0 for r in history),seconds=sum(r['seconds'] for r in history))
    out = dict(tables=tables,clock=clock,training=train,metrics=stat,
        cases={k:outcomes(v) for k,v in sets.items()},split=split_results(split),
        source=sha(Path(__file__)),lock=sha(ROOT/'locked.json'),eval=sha(ROOT/'evaluated.json'))
    (ROOT/(NAME+'.json')).write_text(json.dumps(out,allow_nan=False,indent=1))
    print('VERIFIED',len(rows),len(mech),len(split))
    print('T15',[[stat[k]['all'][arm]['ok'] for arm in ARMS] for k in ('nominal','tight','wide')])


if __name__=='__main__':
    main()
