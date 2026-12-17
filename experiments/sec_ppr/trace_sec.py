"""Partition archived wide-task transitions; no model, solver or new test panels."""
import csv
import json
from collections import Counter
from pathlib import Path
import sys
import numpy as np

ROOT = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
NAME = 'GENFP_SEC_PPR_2026-12-14'
TOL = 1.e-4


def load():
    panels = []
    for i in range(100):
        header = json.loads((ROOT/'eval'/f'{i}.json').read_text())
        if header['split'].startswith('normal'):
            continue
        for seed in (0,1):
            pair = {}
            for arm in ('plain','sec'):
                with np.load(ROOT/'eval'/f'{i}_wide_{arm}{seed}.npz') as data:
                    pair[arm] = {k:data[k] for k in ('target','actual_room','start_room','pred_room',
                                   'base_room','blind_room','actual_kw') if k in data}
            for j,key in enumerate(header['keys']):
                row = dict(tag=header['tag'],key=key,seed=seed,head=header['head'],panel=i,offset=j)
                for arm,v in pair.items():
                    valid = v['target'][j]
                    room = np.vstack([v['start_room'][j],v['actual_room'][:,j]])
                    room[:,~valid] = 0.
                    row[arm] = dict(room=room,valid=valid,kw=v['actual_kw'][:,j])
                    if arm=='sec':
                        row[arm].update({k:v[k+'_room'][:,j] for k in ('pred','base','blind')})
                assert np.array_equal(row['plain']['room'][0],row['sec']['room'][0])
                assert np.array_equal(row['plain']['valid'],row['sec']['valid'])
                panels.append(row)
    assert len(panels)==800
    return panels


def main():
    cases = load()
    totals = {}
    loss_states, threats = [],[]
    flags = {}
    for arm in ('plain','sec'):
        all_ok,loss,save,shortage = [],[],[],[]
        never = relapsed = 0
        last_power = []
        for row in cases:
            v = row[arm]
            bad = v['room'] < -TOL
            service = ~bad.any(1)
            onset = ~bad[:-1]&bad[1:]
            recovery = bad[:-1]&~bad[1:]
            all_ok.append(service)
            loss.append(onset.sum(1))
            save.append(recovery.sum(1))
            shortage.append(bad.sum(1))
            never += int(bad.all(0).sum())
            relapsed += int((onset.any(0)&bad[-1]).sum())
            if not service[-1] and service.any():
                last = int(np.where(service)[0][-1])
                assert last>0
                last_power.append(v['kw'][-1]/v['kw'][last-1]-1.)
            if arm!='sec':
                continue
            danger = (~bad[:-1]) & v['valid'][None] & (v['base'] < -TOL)
            for t,k in np.argwhere(danger):
                base = v['base'][t,k]
                actual = v['room'][t+1,k]
                pred = v['pred'][t,k]
                threats.append(dict(**{key:row[key] for key in ('key','tag','panel','offset','seed','head')},
                    node=k,step=t+1,before=v['room'][t,k],base=base,actual=actual,
                    pred=pred,alarm=pred < -TOL,restored=actual>=-TOL,
                    partial=base+1.e-8<actual<-TOL,worse=actual<base-1.e-8,
                    blind=v['blind'][t,k],change=actual-base))
            for k in np.flatnonzero(onset.any(0)&bad[-1]):
                t = np.flatnonzero(onset[:,k])[-1]
                current,actual = v['room'][t:t+2,k]
                base,pred,blind = [v[a][t,k] for a in ('base','pred','blind')]
                loss_states.append(dict(**{key:row[key] for key in ('key','tag','panel','offset','seed','head')},
                    node=k,step=t+1,before=current,pred=pred,base=base,blind=blind,actual=actual,
                    final=v['room'][-1,k],predicted=pred < -TOL,base_bad=base < -TOL,
                    partial=actual>base+1.e-8,worse=actual<base-1.e-8,
                    blind_safe=blind>=-TOL,graph_ok_before=service[t]))
        flags[arm] = ok = np.array(all_ok)
        up,down,n = (np.sum(v,0) for v in (save,loss,shortage))
        assert np.array_equal(n[:-1]+down-up,n[1:])
        assert n[-1]==never+relapsed
        totals[arm] = dict(ok=ok.sum(0).tolist(),unserved=n.tolist(),saved=up.tolist(),loss=down.tolist(),
                           never=never,relapsed=relapsed,cheaper_after_last=int((np.asarray(last_power)<0).sum()),
                           lost_graphs=len(last_power),median_power_change=100*float(np.median(last_power)))
    left,right = flags['plain'],flags['sec']
    for t in (1,2,3,5,10,15):
        bucket = {}
        for mode,sel in [('both',left[:,t]&right[:,t]),('plain',left[:,t]&~right[:,t]),
                         ('sec',~left[:,t]&right[:,t]),('neither',~left[:,t]&~right[:,t])]:
            bucket[mode] = [int(sel.sum()),int(left[sel,-1].sum()),int(right[sel,-1].sum())]
        totals['T'+str(t)] = bucket
    out = ROOT/(NAME+'_ONSET.csv')
    with out.open('w',newline='',encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f,fieldnames=list(loss_states[0]))
        writer.writeheader()
        writer.writerows(loss_states)
    summaries = {}
    for label,rows in [('all',loss_states),('base_bad',[r for r in loss_states if r['base_bad']]),
                       ('anticipated',[r for r in loss_states if r['base_bad'] and r['predicted']])]:
        q = Counter()
        for row in rows:
            for k in ('base_bad','predicted','partial','worse','blind_safe','graph_ok_before'):
                q[k] += int(row[k])
        summaries[label] = dict(n=len(rows),**q,
                median_before=float(np.median([r['before'] for r in rows])),
                median_base=float(np.median([r['base'] for r in rows])),
                median_actual=float(np.median([r['actual'] for r in rows])),
                median_change=float(np.median([r['actual']-r['base'] for r in rows])))
    totals['final_episode'] = summaries
    with (ROOT/(NAME+'_THREATS.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f,fieldnames=list(threats[0]))
        writer.writeheader()
        writer.writerows(threats)
    hits = [r for r in threats if r['alarm']]
    assert len(threats)==587 and len(hits)==537
    totals['alarms'] = {}
    for label,selected in [('all',hits),('T1',[r for r in hits if r['step']==1]),
                           ('T2_5',[r for r in hits if 2<=r['step']<=5]),
                           ('T6_15',[r for r in hits if r['step']>=6])]:
        part = {k:sum(int(r[k]) for r in selected) for k in ('restored','partial','worse')}
        assert sum(part.values())==len(selected)
        totals['alarms'][label] = dict(n=len(selected),**part,
            median_change=float(np.median([r['change'] for r in selected])),
            median_base=float(np.median([r['base'] for r in selected])))
    print(totals['alarms'])
    (ROOT/(NAME+'_COHORTS.json')).write_text(json.dumps(totals,indent=1,allow_nan=False))
    print(json.dumps(summaries))
    print('T2',totals['T2'])
    for arm in ('plain','sec'):
        print(arm,totals[arm]['cheaper_after_last'],totals[arm]['lost_graphs'],totals[arm]['median_power_change'])


if __name__=='__main__':
    main()
