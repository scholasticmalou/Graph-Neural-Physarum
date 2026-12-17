"""Reduce the paired P0 study from hashed raw trajectories, without any policy reruns."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean
import json
import math
import sys
import numpy as np

P, OLD = (Path(v).resolve() for v in sys.argv[1:3])
sys.path.insert(0, str(OLD))
from report_sec import sha, read, write_csv, gm, arm_stats, totals, TOL, POINTS

NAME = 'GENFP_ABSOLUTE_SERVICE_P0_2026-12-14'
assert sha(OLD/'report_sec.py') == '6c5f7983a7eb550cadd999290788ef8e72fb6c07fcd4aa746b03d46297fb6a90'
assert sha(OLD/'evaluated.json') == '73dc31c8bd5969e426862d7ac1a98b2bb6e80c70e0aef1ca03453300847597f9'
assert sha(OLD/'sealed.json') == 'a0686323e80c9b9d8e649a077ad2cca7a425ea6ac7ed299561adfd5f7d24d7e5'
assert TOL == .0001 and POINTS == 5000


def ratio(rows, a, b):
    return gm([math.log(r[a]/r[b]) for r in rows])


def collapse(z, r, j, meta):
    keep = z['target'][j]
    room = np.vstack([z['start_room'][j,keep], z['actual_room'][:,j,keep]])
    kw = np.r_[z['start_kw'][j],z['actual_kw'][:,j]]
    bad = room < -TOL
    gap = np.maximum(-room.min(1),0)
    ok = ~bad.any(1)
    gain = bad[:-1] & ~bad[1:]
    loss = ~bad[:-1] & bad[1:]
    mixed = gain.any(1) & loss.any(1)
    harmed = (bad[1:] & ~bad[0]).any()
    valid = np.flatnonzero(ok[1:])+1
    first = int(valid[0]) if valid.size else -1
    last = int(valid[-1]) if valid.size else -1
    best = int(valid[kw[valid].argmin()]) if valid.size else -1
    raw_cross = (z['base_room'][:,j,keep] < -TOL).any(1)
    crossing = ok[:-1] & ~ok[1:]
    sec = r['arm']=='sec'
    # Only the current feasibility and the unexecuted proposal's forecast are visible.
    alarm = ok[:-1] & (z['pred_room'][:,j,keep] < -TOL).any(1) if sec else np.zeros(15,bool)
    stop = int(np.argmax(alarm)) if alarm.any() else 15
    assert stop == 15 or ok[stop]
    move = .5*np.abs(z['actual'][:,j]-z['x'][:,j]).sum(1)
    w, obj = r['w1'][j], float(z['final_obj'][j])
    item = dict(**meta, ok=int(ok[-1]), power=float(kw[-1]), obj=obj,
        w1_ok=int(w['ok']), w1_power=w['diss'], w1_obj=w['obj'],
        tail=int(ok[-1] and w['ok'] and obj>1.1*w['obj']),
        first=int(ok[1]), t3=int(ok[3]), first_t=first, best_t=best, last_t=last,
        ever=int(first>0), relost=int(first>0 and not ok[-1]), reopen=int(crossing.any()),
        clean=int(ok[-1] and not harmed), loss_orig=int(harmed),
        first_power=float(kw[first]) if first>0 else None,
        best_power=float(kw[best]) if best>0 else None,
        last_power=float(kw[last]) if last>0 else None,
        loss=int(loss.sum()), rescued=int(gain.sum()), first_loss=int(loss[0].sum()),
        mixed=int(mixed.sum()), mixed_traj=int(mixed.any()), new_steps=int(loss.any(1).sum()),
        area=float(gap[1:].sum()), final_gap=float(gap[-1]), start=float(gap[0]),
        initial_move=float(move[0]), total_move=float(move.sum()), last_move=float(move[-1]),
        net=float(.5*np.abs(z['actual'][-1,j]-z['x'][0,j]).sum()),
        late_worse=int(not ok[-1] and gap[-1]>gap[10]), late_tiny=int(not ok[-1] and move[-1]<=.001),
        pressure_exposed=int(not ok[11:].any()), stalled=int(not ok[11:].any() and move[10:].max()<=.001),
        served_steps=int(ok[:-1].sum()), crosses=int(crossing.sum()), raw_crosses=int((ok[:-1]&raw_cross).sum()),
        alarms=int(alarm.sum()) if sec else None, raw_hits=int((alarm&raw_cross).sum()) if sec else None,
        hits=int((alarm&crossing).sum()) if sec else None,
        final_warning=int(last>0 and last<15 and alarm[last]) if sec else None,
        stop_t=stop if sec else None, stop_ok=int(ok[stop]) if sec else None,
        stop_power=float(kw[stop]) if sec else None, stop_next_ok=int(stop<15 and ok[stop+1]) if sec else None,
        states=''.join(map(str,ok.astype(int))))
    assert bad[0].sum()+item['loss']-item['rescued']==bad[-1].sum()
    return item


def get_rows(root, regime):
    index = read(root/'evaluated.json')
    assert index['stamp']['seal']==sha(root/'sealed.json') and len(index['files'])==100
    paths, clocks = [], []
    for i in range(100):
        header = root/'eval'/f'{i}.json'
        assert sha(header)==index['files'][str(i)]
        panel = read(header)
        assert panel['stamp']==index['stamp'] and panel['i']==i
        if root!=OLD:
            old = OLD/'eval'/header.name
            assert panel['source']==sha(old)
            links = {q['file']:q['sha'] for q in read(old)['rows']}
        for r in panel['rows']:
            f = header.parent/r['file']
            assert sha(f)==r['sha']
            if root!=OLD:
                assert links[f.name]==r['reference']
            fields = ['x','actual','actual_room','base_room','start_room','start_kw','actual_kw','final_obj','target']
            if r['arm']=='sec':
                fields.append('pred_room')
            with np.load(f) as packet:
                z = {k:packet[k] for k in fields}
            assert all(np.isfinite(x).all() for x in z.values())
            assert np.array_equal(z['actual'][:-1],z['x'][1:])
            assert np.abs(z['actual'].sum(2)-1).max()<1.e-10
            clocks.append(dict(arm=r['arm'],**r['clock']))
            for j,key in enumerate(panel['keys']):
                meta = dict(task=r['task'], regime=regime, arm=r['arm'], seed=r['seed'], key=key,
                            head=panel['head'], tag=panel['tag'], size=panel['split'].split('_')[-1],
                            panel=i, offset=j)
                paths.append(collapse(z,r,j,meta))
    assert len(paths)==4800 and len(clocks)==600
    cost = totals(clocks)
    for arm in ('plain','sec'):
        assert [cost[arm]['policy_gga'][k] for k in ('nominal_calls','other_calls','n1_calls')]==[5500,2750,0]
    return paths,cost


def describe(rows):
    out = arm_stats(rows)
    good = [r for r in rows if r['ok']]
    lost = [r for r in rows if r['relost']]
    common = [r for r in good if r['w1_ok']]
    out.update(t3=sum(r['t3'] for r in rows), never=len(rows)-out['ever'],
        t1_15=np.sum([[int(v) for v in r['states'][1:]] for r in rows],axis=0).tolist(),
        loss_cheaper=sum(r['power']<r['last_power'] for r in lost),
        first_kw_pct=ratio(good,'first_power','power'),best_kw_pct=ratio(good,'best_power','power'),
        w1_kw_p95=float(np.quantile([100*(r['power']/r['w1_power']-1) for r in common],.95)) if common else None,
        gap_lost_median=float(np.median([r['final_gap'] for r in lost])) if lost else None,
        gap_lost_gt01=sum(r['final_gap']>.1 for r in lost),
        missed_graph_steps=sum(15-r['states'][1:].count('1') for r in rows))
    if rows[0]['arm']=='sec':
        stops = [r for r in rows if r['stop_t']<15]
        preserved = [r for r in stops if r['ok']]
        delivered = [r for r in rows if r['stop_ok']]
        assert all(r['ever'] for r in delivered) or any(r['stop_t']==0 for r in delivered)
        out['alarm'] = {k:sum(r[k] for r in rows) for k in
            ('served_steps','crosses','raw_crosses','alarms','hits','raw_hits','final_warning','stop_next_ok')}
        out['alarm'].update(n_stop=len(stops), ok=len(delivered), rescued=len(delivered)-len(good),
            would_finish=len(preserved), pct_full=ratio(good,'stop_power','power'),
            pct_stopped=ratio(preserved,'stop_power','power'),
            pct_vs_best=ratio([r for r in delivered if r['ever']],'stop_power','best_power'),
            unrescued=len(lost)-sum(r['relost'] for r in stops))
    return out


def paired(x, y):
    """The resampling unit is a base topology, not a scenario, seed, user, or timestep."""
    assert len(x)==len(y)
    fields = ('ok','ever','first','clean','relost','reopen','area','final_gap','loss','mixed','stalled','tail')
    buckets = defaultdict(list)
    transitions = Counter()
    def state(r):
        return 'ok' if r['ok'] else ('lost' if r['relost'] else 'never')
    for a,b in zip(x,y,strict=True):
        assert all(a[f]==b[f] for f in ('task','key','seed','head','panel','offset','start','w1_obj'))
        common = int(a['ok'] and b['ok'])
        transitions[state(a)+'_to_'+state(b)]+=1
        buckets[a['key']].append([b[k]-a[k] for k in fields]+[
            math.log(b['power']/a['power']) if common else 0.,common,1.])
    n = len(buckets)
    values = np.asarray([np.sum(g,axis=0) for g in buckets.values()])
    total = values.sum(0)
    result = dict(graphs=n,n=len(x),transitions=transitions,common=int(total[-2]))
    weight = np.random.default_rng(1214).multinomial(n,np.full(n,1/n),size=POINTS)
    stats = weight @ values
    for i,key in enumerate((*fields,'power')):
        den = -2 if key=='power' else -1
        if not total[den]:
            result[key] = None
            continue
        select = stats[:,den]>0
        v = np.r_[total[i]/total[den],stats[select,i]/stats[select,den]]
        if key=='power':
            v = 100*np.expm1(v)
        elif key not in ('area','final_gap','loss','mixed'):
            v *= 100
        result[key] = dict(diff=float(v[0]),ci=np.quantile(v[1:],[.025,.975]).tolist())
    return result


def analysis(rows):
    table = {}
    for task in ('wide','tight','nominal'):
        pool = [r for r in rows if r['task']==task]
        n = len({r['key'] for r in pool})
        assert n==200 and len(pool)==3200
        bins = {'all':pool}
        for col in ('head','seed','tag'):
            for val in sorted({r[col] for r in pool}):
                bins[f'{col}_{val}'] = [r for r in pool if r[col]==val]
        for size in ('id','ood'):
            for h in (0,1):
                bins[size+str(h)] = [r for r in pool if r['head']==h and r['size']==size]
        table[task] = {}
        for subset, part in bins.items():
            arms = defaultdict(list)
            for r in part:
                arms[r['regime']+'_'+r['arm']].append(r)
            assert len(arms)==4
            for batch in arms.values():
                assert len(set((r['key'],r['seed'],r['head']) for r in batch))==len(batch)
            data = {k:describe(batch) for k,batch in arms.items()}
            for arm in ('plain','sec'):
                data[arm+'_P0'] = paired(arms['rel_'+arm],arms['abs_'+arm])
            for obj in ('rel','abs'):
                data[obj+'_Sec'] = paired(arms[obj+'_plain'],arms[obj+'_sec'])
            table[task][subset] = data
    return table


def legacy_checks(rows):
    w = {k:describe([r for r in rows if r['task']=='wide' and r['arm']==k]) for k in ('plain','sec')}
    assert [(v['ok'],v['ever'],v['relost']) for v in w.values()]==[(623,762,139),(618,761,143)]
    warning = w['sec']['alarm']
    assert [warning[k] for k in ('ok','n_stop','rescued','would_finish','hits','crosses','alarms')]==[754,211,136,75,219,238,269]
    print('VERIFIED legacy',flush=True)


def training_audit(eval_keys):
    raw, info = [], {}
    for label, directory in [('relative',OLD),('absolute',P)]:
        audit = read(P/(label+'_audit.json'))
        assert audit['stamp']['seal']==sha(directory/'sealed.json')
        assert audit['stamp']['script']==sha(P/'assess.py') and len(audit['files'])==16
        for f,digest in sorted(audit['files'].items()):
            src = P/'training_audit'/f
            assert sha(src)==digest
            batch = read(src)
            assert batch['source']['weights']==audit['stamp']['states'][batch['method']]
            for r in batch['rows']:
                assert (np.asarray(r['abs_loss'])==0).tolist()==(np.asarray(r['gap'])<=TOL).tolist()
                old = r['old_loss']
                last = r['last']
                lost = r['relapse']
                raw.append(dict(regime=batch['regime'],arm=batch['method'][:-1],seed=int(batch['method'][-1]),
                    task=batch['task'],head=batch['head'],index=r['index'],key=r['key'],
                    ok=int(r['ok']),ever=int(last is not None),relost=int(lost),
                    last=last, first=r['first'], gap=r['gap'][-1], area=sum(r['gap']),
                    old_final=old[-1], abs_final=r['abs_loss'][-1], old_mean=fmean(old),abs_mean=fmean(r['abs_loss']),
                    old_silent_end=int(lost and old[-1]==0),old_silent_onset=int(lost and old[last]==0),
                    old_silent_episode=int(lost and max(old[last:])==0),old_silent_all=int(lost and max(old)==0),
                    abs_silent_end=int(lost and r['abs_loss'][-1]==0)))
    all_keys = {r['key'] for r in raw}
    assert len(raw)==2048 and len(all_keys)==64 and all_keys.isdisjoint(eval_keys)
    for task in ('tight','wide'):
        info[task] = {}
        for label in ('rel_plain','rel_sec','abs_plain','abs_sec'):
            v = [r for r in raw if r['task']==task and r['regime']+'_'+r['arm']==label]
            assert len(v)==256 and len({(r['key'],r['head'],r['seed']) for r in v})==256
            result = {k:sum(r[k] for r in v) for k in ('ok','ever','relost','old_silent_end',
                      'old_silent_onset','old_silent_episode','old_silent_all','abs_silent_end')}
            result.update({k:fmean(r[k] for r in v) for k in ('old_mean','abs_mean','gap','area')})
            result.update(n=len(v),by_seed=[sum(r['ok'] for r in v if r['seed']==s) for s in (0,1)])
            info[task][label] = result
    s = info['wide']['rel_sec']
    assert [s[k] for k in ('ok','ever','relost','old_silent_end','old_silent_episode','old_silent_all')]==[200,245,45,37,32,24]
    return raw,info


def ledger():
    lock,ref = [read(path/'sealed.json') for path in (P,OLD)]
    training = {}
    assert lock['gate']['seed_hashes']==ref['gate']['seed_hashes']
    for key,meta in lock['runs'].items():
        x,y = [read(q/key/'history.json') for q in (OLD,P)]
        assert meta['initial']==ref['runs'][key]['initial']
        assert sha(P/key/'history.json')==meta['history'] and sha(P/key/'e12.pt')==meta['weights']
        assert len(y)==len(x)==192 and all(m['grad']>=0 for m in y)
        for a,b in zip(x,y,strict=True):
            assert all(a[k]==b[k] for k in ('step','head','ids','task','nom','rate'))
        assert [meta['calls'][k] for k in ('nominal_calls','other_calls','n1_calls')]==[7104,3360,0]
        training[key] = dict(initial=meta['initial'],state=meta['state'],weights=meta['weights'],calls=meta['calls'],
            seconds=sum(m['seconds'] for m in y),active=sum(m['grad']>0 for m in y),
            max_grad=max(m['grad'] for m in y),max_norm=max(m['norm'] for m in y))
    return training


def run(out):
    old,clock0 = get_rows(OLD,'rel')
    legacy_checks(old)
    current,clock1 = get_rows(P,'abs')
    print('VERIFIED current',flush=True)
    rows = old+current
    train,empirical = training_audit({r['key'] for r in rows})
    numbers = analysis(rows)
    report = dict(training=ledger(),train_validation=empirical,metrics=numbers,
        cost=dict(rel=clock0,abs=clock1),seal=sha(P/'sealed.json'),evaluation=sha(P/'evaluated.json'),
        old_evaluation=sha(OLD/'evaluated.json'),code=sha(Path(__file__)),
        audits={s:sha(P/(s+'_audit.json')) for s in ('relative','absolute')},tables={})
    for field,records in [('TRAIN',train),('PATHS',rows)]:
        path = out/(NAME+'_'+field+'.csv')
        write_csv(path,records)
        report['tables'][path.name] = sha(path)
    dst = out/(NAME+'.json')
    dst.write_text(json.dumps(report,indent=1,allow_nan=False),encoding='utf-8')
    for k in ('wide','tight','nominal'):
        print(k,[(m,v['ok'],v['ever'],v['relost']) for m,v in numbers[k]['all'].items() if 'ok' in v and 'ever' in v and 'n' in v and 'graphs' not in v])
    print('VERIFIED 9600',sha(dst))


if __name__=='__main__':
    run(Path(sys.argv[3]) if len(sys.argv)>3 else P)
