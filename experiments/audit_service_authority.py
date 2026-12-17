"""Algebraic gate limits from the archived matched-pair logits. No policy or solve."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import median
import csv
import json
import sys
import tarfile

ROOT=Path(__file__).resolve().parents[1]
EPS=1e-8
SETS={
    'residual':('CONDITIONAL','CONDITIONAL_SERVICE','cboth'),
    'direct':('DIRECT_SERVICE','DIRECT_SERVICE','direct')
}


def envelope(record):
    """Return the affine-score endpoints and all sign-change cut points."""
    b,delta,l=record['base'],record['delta'],record['l']
    assert 0<l<=1 and abs(b['r'])<1e-10
    # f = A(g) and h = -A'(g); correctness requires both to exceed EPS.
    f,h=b['A'],-b['B']
    u,v=delta['A']/l,-delta['B']/l
    def gamma(g):
        return min(f+g*u,h+g*v)
    assert abs(gamma(l)-record['score']['margin'])<1e-10
    assert (gamma(l)>EPS)==record['score']['correct']
    kink=(h-f)/(u-v) if u!=v else 0.
    best=max(gamma(z) for z in (0.,1.,min(max(kink,0.),1.)))
    points=[(EPS-a)/b for a,b in ((f,u),(h,v)) if b!=0 and 0<(EPS-a)/b<1]
    ticks=sorted([0.,1.]+points)
    width=sum(b-a for a,b in zip(ticks,ticks[1:]) if gamma((a+b)/2)>EPS)
    assert (width>0)==(best>EPS)
    return dict(level=l,now=gamma(l),full=gamma(1.),best=best,points=points,fn=gamma,width=width,
                alpha=record.get('alpha'),prev=record.get('prev_l'))


def count(group):
    cuts=defaultdict(list)
    for row in group:
        cuts[row['state']].append(row)
    max_shared=0
    mixed=0
    with_floor=0
    with_previous=0
    for values in cuts.values():
        levels=[v['level'] for v in values]
        assert max(levels)-min(levels)<1e-9
        # The objective is constant between consecutive crossings. Strict ties
        # can never improve the count, including at a shared crossing.
        ticks=sorted({0.,1.,*(p for v in values for p in v['points'])})
        choices=[0.,1.,levels[0]]+[(x+y)/2 for x,y in zip(ticks,ticks[1:])]
        def peak(lo,hi):
            trials=[lo,hi]+[g for g in choices if lo<g<hi]
            # Boundaries can cut off an interval midpoint. Include all clipped midpoints.
            sub=sorted({lo,hi,*(g for g in ticks if lo<g<hi)})
            trials.extend((x+y)/2 for x,y in zip(sub,sub[1:]))
            return max(sum(v['fn'](g)>EPS for v in values) for g in trials)
        hits=peak(0.,1.)
        if values[0]['alpha'] is not None:
            alpha=values[0]['alpha']
            assert all(abs(v['alpha']-alpha)<1e-10 for v in values)
            with_floor+=peak(alpha,1.)
            if values[0]['prev'] is not None:
                end=alpha+(1-alpha)*values[0]['prev']
                assert alpha-1e-12<=levels[0]<=end+1e-12
                with_previous+=peak(alpha,end)
        max_shared+=hits
        mixed+=hits>max(sum(v['full']>EPS for v in values),sum(v['now']>EPS for v in values))
    now=sum(r['now']>EPS for r in group)
    best=sum(r['best']>EPS for r in group)
    full=sum(r['full']>EPS for r in group)
    assert now<=max_shared<=best and full<=max_shared
    if group[0]['prev'] is not None:
        assert now<=with_previous<=with_floor<=max_shared
    elif group[0]['alpha'] is not None:
        assert now<=with_floor<=max_shared
    interior=[v for v in group if v['full']<=EPS<v['best']]
    widths=[v['width'] for v in interior]
    return dict(n=len(group),states=len(cuts),median_level=median(v['level'] for v in group),
                now=now,full=full,independent=best,shared=max_shared,
                free_retention=with_previous if group[0]['prev'] is not None else None,
                floor_only=with_floor if group[0]['alpha'] is not None else None,
                full_only=sum(v['now']<=EPS<v['full'] for v in group),
                current_only=sum(v['full']<=EPS<v['now'] for v in group),
                interior_only=best-full,mixed_states=mixed,
                median_interior_width=median(widths) if widths else None,
                narrow=sum(w<.01 for w in widths),
                narrow_001=sum(w<.001 for w in widths),
                near_tie=sum(abs(v['best']-EPS)<=1e-10 for v in group))


def audit(name, floors=None):
    archive,basis,arm=SETS[name]
    suffix='_pairs' if name=='direct' else ''
    index=json.loads((ROOT/'results'/f'GENFP_{basis}_2026-12-13{suffix}.json').read_bytes())
    if name=='residual':
        index=index['swaps']
    groups=defaultdict(list)
    detail=[]
    seen=set()
    with tarfile.open(ROOT/'archive/water_global_service'/f'{archive}_2026-12-13.tar.gz','r|gz') as tar:
        for member in tar:
            if not member.name.startswith('swaps/') or not member.name.endswith('.json'):
                continue
            path=Path(member.name)
            blob=tar.extractfile(member).read()
            assert index['files'][path.name]==sha256(blob).hexdigest()
            seen.add(path.name)
            tag='prior4' if int(path.name.split('_')[0])<80 else 'holdout'
            for r in json.loads(blob)['rows']:
                v=envelope(r['outputs'][arm])
                v['state']=(r['key'],r['head'],r['seed'],r['time'],r['p'])
                if floors is not None:
                    v['alpha']=floors[v['state']]
                for k,flag in [('all',True),('inner',r['outputs']['control']['inner']),
                               ('relost',r['selected'] and r['relost']),('selected',r['selected'])]:
                    if flag:
                        groups[tag+'/'+k].append(v)
                detail.append(dict(tag=tag,**{k:r[k] for k in ('key','head','seed','time','p','q','recv','give')},
                                   **{k:v[k] for k in ('level','now','full','best','width','alpha','prev')}))
    assert len(detail)==1742 and len(seen)==100
    print(name,[(k,count(v)) for k,v in groups.items() if k in ('prior4/inner','holdout/all')])
    return {k:count(v) for k,v in groups.items()},detail


if __name__=='__main__':
    if '--residual-only' in sys.argv:
        audit('residual')
    else:
        output={}
        rows=[]
        floors=None
        for arm in ('direct','residual'):
            output[arm],values=audit(arm,floors)
            if arm=='direct':
                floors={(v['key'],v['head'],v['seed'],v['time'],v['p']):v['alpha'] for v in values}
            rows.extend(dict(arm=arm,**v) for v in values)
        tag='GENFP_DIRECT_AUTHORITY_2026-12-13'
        (ROOT/'results'/(tag+'.json')).write_text(json.dumps(output,indent=2,allow_nan=False))
        with (ROOT/'results'/(tag+'.csv')).open('w',newline='') as dest:
            writer=csv.DictWriter(dest,fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
