"""Aggregate forecast errors and withdrawal rankings without running further policies."""
import csv
from collections import defaultdict
from dataclasses import replace
from multiprocessing import get_context
from statistics import median
import torch

from audit_service_preview import (ROOT, NAME, DIR, STAMP, TOL, CITY, State, e, a, carry,
        cities, split, setup, digest, write_result, route, track_gga_calls)

METHODS = ('amount','drop','now','preview','now_drop','preview_drop')


def ranking(items):
    def count(k, limit):
        return sum((v[k+'_rank'] or 10**6) <= limit for v in items)
    return dict(n=len(items), **{k:dict(top1=count(k,1),top3=count(k,3),
                visible=sum(v[k+'_peak']>1e-8 for v in items)) for k in METHODS})


def group(steps, users):
    eligible = [r for r in steps if r['served']]
    risk = [r for r in eligible if r['bad']]
    clear = [r for r in eligible if not r['bad']]
    assert sum(r['bad'] for r in steps)==len(users)
    take = [r for r in users if r['withdraw_main']]
    unique = {(z['key'],z['panel'],z['seed'],z['t'],z['primary_edge']):z for z in take}
    return dict(steps=len(steps),eligible=len(eligible),enter=len(risk),hit_step=sum(r['alert']>0 for r in risk),
                false_step=sum(r['alert']>0 for r in clear),negative=len(clear),miss_flow=sum(r['missing'] for r in steps),
                users={k:sum(r[k] for r in steps) for k in ('served','bad','alert','hits','band','in_band')},
                withdraw=ranking(take),unique=ranking(list(unique.values())),
                hit_diff=median(r['predicted']-r['after'] for r in users) if users else None)


def write_table(suffix, rows):
    path=ROOT/f'{NAME}_{suffix}.csv'
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return digest(path)


@torch.no_grad()
def earlier_warning(job):
    # On the same 306 users, separate entering the warning band from staying in it.
    rec=e.read(DIR/('large_%d_%d_%d.json'%job))
    _,g,panel,keys,_=split.inputs(*job)
    st=State(replace(g,h_min_node=panel['wide']))
    top=st.top
    scale=(g.effective_res_heads().masked_fill(~top.fixed,-torch.inf).amax(1)
           - st.g.effective_h_min().masked_fill(~top.free,torch.inf).amin(1)).abs().clamp_min(1e-6)
    seq=torch.load(split.file(job),weights_only=True)['wide']
    groups=defaultdict(list)
    for v in rec['users']:
        if v['onset']:
            groups[v['t']].append(v)
    rows=[]
    with track_gga_calls() as calls:
        for t,rows_t in groups.items():
            old=seq[t]
            _,cost,_=carry.dag(old,st).forecast(old['x'],seq[t+1]['x'],st.co)
            before=old['H']-st.g.effective_h_min()[:,None]
            after=before-cost
            # This is a retrospective visibility check, not an observation chosen by outcomes.
            for row in rows_t:
                b=keys.index(row['key'])
                p,k=row['user'],row['primary_edge']
                assert abs(float(after[b,:,p].min())-row['predicted'])<1e-8
                item={f:row[f] for f in ('key','seed','t','panel','user','primary_edge','withdraw_main','hit')}
                item.update(warning_m=.02*float(scale[b]),before=float(before[b,:,p].min()),predicted=row['predicted'])
                for mode,margin in [('now',before),('preview',after)]:
                    gap=(.02-margin[b:b+1]/scale[b]).relu().masked_fill(~top.free[b:b+1,None],0.)
                    d=gap/torch.hypot(gap,gap.new_tensor(.02))
                    item[mode+'_band']=bool(d[0,:,p].max()>0)
                    pair=d.expand(2,-1,-1).clone()
                    pair[1,:,p]=0.
                    def repeat(x):
                        return x[b:b+1].expand(2,*x.shape[1:])
                    for down in (False,True):
                        vals=route(pair,repeat(old['Q']),repeat(old['H']),repeat(top.edge_index),
                                   repeat(top.edge_mask),repeat(top.free),downstream=down).amax(1)[:,k]
                        v=vals/(1+vals)
                        item[mode+('_D' if down else '_U')]=float(v[0]-v[1])
                assert row['band']==item['preview_band']
                rows.append(item)
    assert calls.total_calls==0
    return rows


def main():
    manifest=e.read(ROOT/'manifest.json')
    assert manifest['stamp']==STAMP and len(manifest['files'])==69
    blocks=[]
    for name,h in manifest['files'].items():
        assert digest(DIR/name)==h
        block=e.read(DIR/name)
        assert block['stamp']==STAMP
        blocks.append(block)
    steps,users,memory=[[r for block in blocks for r in block[k]] for k in ('steps','users','memory')]
    assert (len(steps),len(users),len(memory))==(1880,400,30)
    assert sum(v['bad'] for v in steps)==len(users)
    assert all(r['action_err']<1e-11 for r in memory)
    criteria={
        'small':lambda z:z['panel'] in ('N22','N42'),
        'large':lambda z:z['panel'].startswith('N352'),
        'cityS':lambda z:z['panel'] in ('modena','pescara') and z['method']=='S' and z['t']>=5,
        'cityO':lambda z:z['panel'] in ('modena','pescara') and z['method']=='O' and z['t']>=5,
    }
    for name in ['N22','N42','N352R2','N352R4']:
        criteria[name]=lambda z,p=name:z['panel']==p
    for name in ['modena','pescara']:
        for method in ['S','O']:
            criteria[name+method]=lambda z,p=name,m=method:z['panel']==p and z['method']==m and z['t']>=5
    groups={k:group(list(filter(f,steps)), list(filter(f,users))) for k,f in criteria.items()}
    assert tuple(groups[k]['users']['bad'] for k in ('small','large','cityS','cityO'))==(31,315,41,12)
    assert groups['small']['enter']==19
    with get_context('fork').Pool(8) as pool:
        onset=[item for chunk in pool.map(earlier_warning,split.JOBS) for item in chunk]
    assert len(onset)==306
    peaks=[v for v in onset if not v['withdraw_main']]
    hits=dict(n=len(onset),add_main=len(peaks),predicted_loss=sum(v['hit'] for v in onset),
              now=sum(v['now_band'] for v in onset),preview=sum(v['preview_band'] for v in onset),
              new=sum(not v['now_band'] and v['preview_band'] for v in onset))
    for signal in ('U','D'):
        for stage in ('now','preview'):
            k=stage+'_'+signal
            hits[k]=sum(v[k]>1e-8 for v in peaks)
        hits[signal+'_new']=sum(v['now_'+signal]<=1e-8<v['preview_'+signal] for v in peaks)
    tables={k:write_table(k,rows) for k,rows in [('steps',steps),('crossings',users),('hanoi',memory),('onset',onset)]}
    report=dict(stamp=STAMP,manifest=digest(ROOT/'manifest.json'),groups=groups,onset=hits,files=tables,
                summary=digest(ROOT/'summarize_service_preview.py'),
                gga=sum(b['calls']['total_calls'] for b in blocks),
                scenarios=sum(b['calls']['total_batch_scenarios'] for b in blocks),
                secants=sum(b['secants'] for b in blocks),dual=max(z['dual'] for z in steps),
                head_error=max(b['head_error'] for b in blocks),action_error=max(v['action_err'] for v in memory))
    write_result(ROOT/(NAME+'.json'),report)
    print(hits)
    for key in ('small','large','cityS','cityO'):
        print(key,groups[key])


if __name__=='__main__':
    setup()
    main()
