"""Aggregate first breaches separately from failures at handoff, with per-event audit rows."""
import csv
import json
import math
from pathlib import Path
from statistics import median


def stats(rows):
    cut = [r for r in rows if r['cut'] >= 0]
    delayed = [r for r in cut if r['cut'] > r['first']]
    eligible = [r for r in rows if 'end' in r]
    summary = dict(n=len(rows), ever=sum(r['first'] is not None for r in rows),
                   pair=sum(r['pair_ok'] for r in rows), global_ok=sum(r['ok'] for r in rows),
                   gained=sum(r['ok'] and not r['pair_ok'] for r in rows),
                   lost=sum(r['pair_ok'] and not r['ok'] for r in rows),
                   relost=sum(r['relost'] for r in rows),breach=len(cut),delayed=len(delayed),
                   from_first_n=len(eligible),
                   from_first_wins=sum(r['end']['from_first']['ok'] and not r['ok'] for r in eligible),
                   from_first_losses=sum(r['ok'] and not r['end']['from_first']['ok'] for r in eligible))
    if not cut:
        return summary
    summary.update(near=sum(r['room']<=.1 for r in cut),
                   delay=median(r['cut']+1-r['first'] for r in cut),
                   nearer_loose=sum(r['dc']>r['dist_loose'] for r in cut),
                   retightening=sum(r['dc']<math.dist(r['history'][-2]['c'],r['context']['hold']) for r in delayed),
                   less_diss=sum(r['step']['actual']['power']<r['base_power'] for r in cut),
                   target_falling=sum(r['step']['tiny']['target_change']<-1e-7 for r in cut),
                   hold_better=sum(r['step']['hold']['room']>r['step']['actual']['room'] for r in cut),
                   g=[median(r['history'][-1]['g'][k] for r in cut) for k in range(4)],
                   medians={k:median(r[k] for r in cut) for k in ('room','low','dc','dist_loose','toward_loose')},
                   step={k:sum(r['step'][k]['ok'] for r in cut) for k in cut[0]['step']},
                   end={k:sum(r['end'][k]['ok'] for r in cut) for k in cut[0]['end']})
    return summary


def run():
    rows=[r for i in range(80) if i%20<10 for r in json.loads(Path(f'diag/{i}.json').read_text())]
    assert len(rows)==len({(r['key'],r['head'],r['seed']) for r in rows})==640
    result={}
    for key,selected in [('all',rows),*((f'seed{s}',[r for r in rows if r['seed']==s]) for s in (0,1)),
                        *((f'head{h}',[r for r in rows if r['head']==h]) for h in (0,1))]:
        result[key]=stats(selected)
        result[key+'/relost']=stats([r for r in selected if r['relost']])
        result[key+'/lost']=stats([r for r in selected if r['pair_ok'] and not r['ok']])
    assert result['all']['pair']==429 and result['all']['global_ok']==421
    values=[]
    for r in rows:
        t=r['cut']
        if t<0:
            continue
        assert not r['step']['actual']['ok'] and len(r['history'])==t+1
        assert all(v<=1e-4 for v in r['actual_path'][r['first']:t+1]) and r['actual_path'][t+1]>1e-4
        row={k:r[k] for k in ('key','panel','size','head','seed','pair_ok','ok','first','target','room','prior_room','low','dc','dist_loose','toward_loose')}
        row.update(breach=t+1,lag=t+1-r['first'],g=r['history'][t]['g'],c=r['context']['actual'],
                   power_before=r['base_power'],power_after=r['step']['actual']['power'])
        row.update({k+'_room':v['room'] for k,v in r['step'].items()})
        row.update({k+'_final':v['room'] for k,v in r['end'].items()})
        values.append(row)
    with Path('GENFP_GLOBAL_BOUNDARY_2026-12-12.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)
    Path('GENFP_GLOBAL_BOUNDARY_2026-12-12.json').write_text(json.dumps(result,allow_nan=False,indent=2))
    print(result['all'],result['seed0/lost'])


if __name__=='__main__':
    run()
