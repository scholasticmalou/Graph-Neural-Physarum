"""Reduce immutable synthetic traces, paired on topology across heads and both seeds."""
from collections import defaultdict, Counter
from pathlib import Path
import csv
import gzip
import hashlib
import json
import math
from statistics import fmean, median
import numpy as np

ROOT = Path(__file__).resolve().parent
NAME = 'GENFP_SEC_PPR_2026-12-14'
ARMS = ('plain','sec')
TOL = 1.e-4
POINTS = 5000


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write_csv(path,rows):
    compressed = path.suffix=='.gz'
    with (gzip.open if compressed else open)(path,'wt',encoding='utf-8-sig',newline='') as f:
        table = csv.DictWriter(f,fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)


def gm(logs):
    return 100*math.expm1(fmean(logs)) if logs else None


def pair_stats(rows):
    values = defaultdict(list)
    common = []
    same = []
    for x,y in rows:
        assert x['arm']=='plain' and y['arm']=='sec'
        d = {k:y[k]-x[k] for k in ('ok','clean','ever','first','area','reopen','relost','stalled',
                                    'final_gap','mixed','new_steps','loss','total_move','tail')}
        both = x['ok'] and y['ok']
        d['common'] = int(both)
        d['win'] = int(both and y['power']<x['power'])
        d['log_power'] = math.log(y['power']/x['power']) if both else 0.
        d['log_obj'] = math.log(y['obj']/x['obj']) if both else 0.
        if both:
            common.append(d['log_power'])
            same.append(d['log_obj'])
        values[x['key']].append(d)
    keys = list(d)
    groups = np.array([[sum(r[k] for r in v) for k in keys]+[len(v)] for v in values.values()])
    n = len(groups)
    weights = np.random.default_rng(1214).multinomial(n,np.full(n,1/n),size=POINTS)
    sums = weights@groups
    def interval(num,den,kind):
        divisor = sums[:,den]
        draws = sums[divisor>0,num]/divisor[divisor>0]
        if kind=='power':
            draws = 100*np.expm1(draws)
        elif kind=='pct':
            draws = 100*draws
        return np.quantile(draws,[.025,.975]).tolist() if len(draws) else None
    totals = groups.sum(0)
    out = dict(graphs=n,n=len(rows),common=len(common),wins=int(totals[keys.index('win')]),
               sec_only=sum(not x['ok'] and y['ok'] for x,y in rows),
               plain_only=sum(x['ok'] and not y['ok'] for x,y in rows),
               power_pct=gm(common),obj_pct=gm(same),
               power_ci=interval(keys.index('log_power'),keys.index('common'),'power'))
    for k in ('ok','clean','ever','first','reopen','relost','tail','stalled','area','mixed','new_steps','loss'):
        kind = 'pct' if k not in ('area','mixed','new_steps','loss') else 'unit'
        out[k] = dict(diff=float(totals[keys.index(k)]/len(rows))*(100 if kind=='pct' else 1),
                      ci=interval(keys.index(k),-1,kind))
    return out


def arm_stats(rows):
    out = {k:sum(v[k] for v in rows) for k in (
        'ok','first','ever','clean','reopen','relost','stalled','late_tiny','late_worse',
        'mixed','mixed_traj','new_steps','loss','loss_orig','rescued','first_loss','tail','pressure_exposed')}
    out['n'] = len(rows)
    for k in ('final_gap','area','total_move','initial_move','net','last_move'):
        out[k] = fmean(v[k] for v in rows)
    times = [v['first_t'] for v in rows if v['first_t']>=0]
    out['first_median'] = median(times) if times else None
    common = [v for v in rows if v['w1_ok'] and v['ok']]
    out['vs_w1_n'] = len(common)
    out['w1_obj_pct'] = gm([math.log(v['obj']/v['w1_obj']) for v in common])
    out['w1_power_pct'] = gm([math.log(v['power']/v['w1_power']) for v in common])
    if common:
        out['w1_percentiles'] = np.quantile(
            [100*(v['obj']/v['w1_obj']-1) for v in common],[.5,.9,.95,1.]).tolist()
    return out


def describe(pairs):
    out = {k:arm_stats([v[i] for v in pairs]) for i,k in enumerate(ARMS)}
    out['paired'] = pair_stats(pairs)
    return out


def trajectory(z,r,j,meta):
    targets = z['target'][j]
    def state(key):
        return z[key+'_room'][:,j,targets]
    start = z['start_room'][j,targets]
    rooms = np.vstack([start,state('actual')])
    kw = np.r_[z['start_kw'][j],z['actual_kw'][:,j]]
    bad = rooms < -TOL
    gap = np.maximum(0,-rooms.min(1))
    ok = ~bad.any(1)
    new = bad[1:]&~bad[:-1]
    saved = bad[:-1]&~bad[1:]
    mixed = new.any(1)&saved.any(1)
    original = bad[1:]&~bad[0]
    good = np.where(ok[1:])[0]+1
    t = int(good[0]) if len(good) else -1
    moves = np.abs(z['actual'][:,j]-z['x'][:,j]).sum(1)*.5
    assert np.max(abs(z['actual'][:-1,j]-z['x'][1:,j]))==0
    assert np.max(abs(z['actual'][:,j].sum(1)-1))<1.e-10
    w = r['w1'][j]
    ref = r['old'][j]
    obj = float(z['final_obj'][j])
    item = dict(**meta,ok=int(ok[-1]),power=float(kw[-1]),obj=obj,w1_obj=w['obj'],w1_power=w['diss'],
                w1_ok=w['ok'],old_ok=ref['ok'],old_obj=ref['obj'],old_power=ref['diss'],
                tail=int(ok[-1] and w['ok'] and obj>w['obj']*1.1),first=int(ok[1]),first_t=t,
                ever=int(t>=0),clean=int(ok[-1] and not original.any()),loss_orig=int(original.any()),
                reopen=int((ok[:-1]&~ok[1:]).any()),relost=int(t>=0 and not ok[-1]),
                new_steps=int(new.any(1).sum()),mixed=int(mixed.sum()),mixed_traj=int(mixed.any()),
                loss=int(new.sum()),rescued=int(saved.sum()),first_loss=int(new[0].sum()),
                area=float(gap[1:].sum()),final_gap=float(gap[15]),start=float(gap[0]),
                initial_move=float(moves[0]),total_move=float(moves.sum()),
                net=float(np.abs(z['actual'][-1,j]-z['x'][0,j]).sum()*.5),
                pressure_exposed=int((~ok[11:]).all()),stalled=int((~ok[11:]).all() and moves[10:].max()<=.001),
                late_tiny=int(not ok[15] and moves[-1]<=.001),last_move=float(moves[-1]),
                late_worse=int(not ok[15] and gap[15]>gap[10]))
    sec = meta['arm']=='sec'
    variants = ['actual','base','eq_actual','eq_base']+(['blind','pred'] if sec else [])
    metrics = {}
    for name in variants:
        room = state(name)
        b = room < -TOL
        d = np.maximum(0,-room.min(1))
        rec = (~b&bad[:-1]).sum(1)
        lost = (b&~bad[:-1]).sum(1)
        metrics[name] = dict(b=b,depth=d,rec=rec,lost=lost,power=z[name+'_kw'][:,j])
    base = metrics['base']['b']
    x,y,p = (z[k][:,j] for k in ['x','actual','base'])
    tv = lambda v:np.abs(v).sum(-1)*.5
    direction = lambda v:v/np.maximum(tv(v)[:,None],1.e-15)
    mix_dist = tv(y-p)
    angle = tv(direction(y-x)-direction(p-x))
    suppressed = ['need','gain','harm','service','power','flow','box','preview']
    trace = []
    for i in range(15):
        row = dict(**meta,t=i+1,begin_kw=kw[i],begin_gap=gap[i],begin_n=int(bad[i].sum()),
                   move=moves[i],base_move=tv(p[i]-x[i]),correction=mix_dist[i],dir_shift=angle[i],
                   blind_shift=None,blind_signal=None,anti=None,
                   pred_loss_hit=None,pred_loss_fp=None,pred_save_hit=None,pred_save_fp=None,
                   proposal_damage_prevented=int((base[i]&~bad[i]&~bad[i+1]).sum()),
                   proposal_damage_created=int((~base[i]&~bad[i]&bad[i+1]).sum()))
        if sec:
            pred = metrics['pred']['b'][i]
            row.update(blind_shift=tv(y[i]-z['blind'][i,j]),anti=int(z['anti'][i,j]),
                       blind_signal=float(abs(z['slots'][i,j,:,5:12]).max()),
                       pred_loss_hit=int((pred&base[i]&~bad[i]).sum()),
                       pred_loss_fp=int((pred&~base[i]&~bad[i]).sum()),
                       pred_save_hit=int((~pred&~base[i]&bad[i]).sum()),
                       pred_save_fp=int((~pred&base[i]&bad[i]).sum()))
        for name in ['actual','base','eq_actual','eq_base','blind','pred']:
            for field in ['depth','rec','lost','power']:
                row[name+'_'+field] = metrics[name][field][i] if name in metrics else None
        for name in suppressed:
            row['mask_'+name] = z['mask_'+name][i,j] if sec else None
        trace.append(row)
    return item,trace


def virtual(trace):
    """All alternatives share the original state; only actual enters the following step."""
    def col(k):
        return np.asarray([r[k] for r in trace])
    def read_arm(tag):
        a,b = col(tag+'_rec'),col(tag+'_lost')
        depth = col(tag+'_depth')
        result = dict(ok=int((depth<=TOL).sum()),loss=int(b.sum()),saved=int(a.sum()),
                      mixed=int(((a>0)&(b>0)).sum()),area=float(depth.sum()))
        if tag in ('actual','base'):
            result['mean_move'] = float(col('move' if tag=='actual' else 'base_move').mean())
        return result
    def versus(a,b):
        x,y = col(a+'_depth'),col(b+'_depth')
        q,w = x<=TOL,y<=TOL
        both = q&w
        cost = (col(a+'_power')/col(b+'_power'))[both]
        return dict(gain=int((q&~w).sum()),loss=int((~q&w).sum()),both=int(both.sum()),
                    kw_pct=gm(np.log(cost).tolist()),less_gap=int((x<y-1.e-6).sum()),
                    more_gap=int((x>y+1.e-6).sum()))
    sec = trace[0]['arm']=='sec'
    res = dict(n=len(trace),actual=read_arm('actual'),base=read_arm('base'),
               vs_proposal=versus('actual','base'),equal=versus('eq_actual','eq_base'),
               eq_loss=[int(col('eq_'+k+'_lost').sum()) for k in ('actual','base')],
               eq_saved=[int(col('eq_'+k+'_rec').sum()) for k in ('actual','base')],
               avoided=int(col('proposal_damage_prevented').sum()),
               introduced=int(col('proposal_damage_created').sum()),
               dir_shift=float(np.median(col('dir_shift'))),delta=float(np.median(col('correction'))))
    if sec:
        res.update(blind=read_arm('blind'),vs_blind=versus('actual','blind'),
                   blind_q=np.quantile(col('blind_shift'),[.5,.9,.99,1.]).tolist(),
                   pred_loss_hit=int(col('pred_loss_hit').sum()),pred_loss_fp=int(col('pred_loss_fp').sum()),
                   pred_save_hit=int(col('pred_save_hit').sum()),pred_save_fp=int(col('pred_save_fp').sum()),
                   anti=int((col('anti')>0).sum()))
        res['mask'] = {}
        for key in trace[0]:
            if key.startswith('mask_'):
                vec = col(key)
                danger = vec[col('base_lost')>0]
                res['mask'][key[5:]] = dict(mean=float(vec.mean()),nonzero=int((vec>1.e-10).sum()),
                    on_loss=float(danger.mean()) if len(danger) else None)
    return res


def totals(clocks):
    result = {}
    for arm in ARMS:
        costs = [v for v in clocks if v['arm']==arm]
        regular = Counter()
        diag = Counter()
        for z in costs:
            regular.update(z['calls'])
            diag.update(z['offline'])
        row = dict(batches=len(costs),policy_gga=regular,policy_seconds=sum(z['policy_seconds'] for z in costs),
                offline_gga=diag,terminal_batch_calls=sum(z['extra_terminal'] for z in costs),
                terminal_scenarios=sum(z['extra_terminal']*z['batch']*z['channels'] for z in costs))
        if arm=='sec':
            for key in ['all','applied','prefix']:
                totals = np.zeros(6)
                graphs = scenarios = calls = 0
                for z in costs:
                    times = np.array(z['sec_seconds'])
                    p = z['prefix']
                    if key=='applied':
                        times = times[p:]
                    if key=='prefix':
                        times = times[:p]
                    totals += times.sum(0)
                    calls += len(times)
                    graphs += len(times)*z['batch']
                    scenarios += len(times)*z['batch']*z['channels']
                row[key] = dict(batch_calls=calls,graphs=graphs,systems=scenarios,
                    seconds={k:float(v) for k,v in zip(['proposal','assembly','solve','response','routes','edge'],totals)},
                    per_graph_ms=(totals*1000/graphs).tolist())
        result[arm] = row
    return result


def load_eval():
    seal = ROOT/'sealed.json'
    lock = read(seal)
    index = read(ROOT/'evaluated.json')
    assert index['stamp']['seal']==sha(seal)
    assert index['stamp']['code']==sha(ROOT/'evaluate_sec.py')
    assert len(index['files'])==100
    training = {}
    for k,meta in lock['runs'].items():
        full = ROOT/k/'e12.pt'
        log = ROOT/k/'history.json'
        assert sha(full)==meta['weights'] and sha(log)==meta['history']
        history = read(log)
        assert len(history)==192
        training[k] = dict(initial=meta['initial'],final=meta['weights'],calls=meta['calls'],
                           seconds=sum(z['seconds'] for z in history),
                           active=sum(z['grad']>0 for z in history))
    rows,trace,clocks = [],[],[]
    for i in range(100):
        path = ROOT/'eval'/f'{i}.json'
        assert sha(path)==index['files'][str(i)]
        shard = read(path)
        assert shard['stamp']==index['stamp'] and i==shard['i']
        for r in shard['rows']:
            file = path.parent/r['file']
            assert sha(file)==r['sha']
            with np.load(file) as entries:
                z = dict(entries)
            clocks.append(dict(arm=r['arm'],**r['clock']))
            for j,key in enumerate(shard['keys']):
                meta = dict(task=r['task'],arm=r['arm'],seed=r['seed'],key=key,head=shard['head'],
                            tag=shard['tag'],size=shard['split'].split('_')[-1],panel=i,offset=j)
                row,seq = trajectory(z,r,j,meta)
                rows.append(row)
                trace.extend(seq)
    return rows,trace,clocks,training


def report():
    rows,trace,clocks,training = load_eval()
    assert len(rows)==4800 and len(trace)==72000
    grouped = defaultdict(dict)
    for z in rows:
        grouped[z['task'],z['key'],z['head'],z['seed']][z['arm']] = z
    assert len(grouped)==2400 and all(set(v)==set(ARMS) for v in grouped.values())
    pairs = [tuple(v[a] for a in ARMS) for v in grouped.values()]
    assert all(a['start']==b['start'] and a['w1_obj']==b['w1_obj'] for a,b in pairs)
    stats,mechanism = {},{}
    for task in ['nominal','tight','wide']:
        pool = [(x,y) for x,y in pairs if x['task']==task]
        assert len(pool)==800 and len({x['key'] for x,y in pool})==200
        buckets = {'all':pool}
        for k in ('tag','seed','head'):
            for key in sorted({x[k] for x,y in pool}):
                buckets[k+'_'+str(key)] = [(x,y) for x,y in pool if x[k]==key]
        for split in ['id','ood']:
            for h in (0,1):
                buckets[f'{split}{h}'] = [(x,y) for x,y in pool if x['size']==split and x['head']==h]
        stats[task] = {k:describe(v) for k,v in buckets.items()}
        stats[task]['O'] = dict(ok=sum(x['old_ok'] for x,y in pool))
        mechanism[task] = {}
        for arm in ARMS:
            a = [v for v in trace if v['task']==task and v['arm']==arm]
            slices = dict(all=a,t1=[v for v in a if v['t']==1],later=[v for v in a if v['t']>=2])
            for s in (0,1):
                slices[str(s)] = [v for v in a if v['seed']==s]
            mechanism[task][arm] = {k:virtual(v) for k,v in slices.items()}
    assert stats['wide']['O']['ok']==607 and stats['tight']['O']['ok']==790
    cost = totals(clocks)
    for k in ('nominal_calls','other_calls','total_batch_scenarios','n1_calls'):
        assert cost['plain']['policy_gga'][k]==cost['sec']['policy_gga'][k]
    assert cost['sec']['applied']['graphs']==36000 and cost['sec']['prefix']['graphs']==8000
    output = ROOT/(NAME+'.json')
    rowpath,detail = ROOT/(NAME+'_PATHS.csv'),ROOT/(NAME+'_STEPS.csv.gz')
    write_csv(rowpath,rows)
    write_csv(detail,trace)
    output.write_text(json.dumps(dict(training=training,metrics=stats,mechanism=mechanism,cost=cost,
        tables={p.name:sha(p) for p in (rowpath,detail)},code=sha(Path(__file__)),seal=sha(ROOT/'sealed.json'),
        evaluation=sha(ROOT/'evaluated.json')),allow_nan=False,indent=1))
    for tag in stats:
        record = stats[tag]['all']
        print(tag,[(arm,record[arm]['ok'],record[arm]['clean'],record[arm]['mixed']) for arm in ARMS])
    print('VERIFIED 4800 72000',sha(output))


if __name__=='__main__':
    report()
