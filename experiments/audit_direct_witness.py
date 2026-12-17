"""Use the same sealed counterfactual graph pairs as the two reference UD policies."""
from collections import defaultdict
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from statistics import median
import json
import sys

from swap_conditional import score
from evaluate_direct_service import N,PREV,c,e,digest
from summarize_service_pair import paired
from summarize_direct_service import NAME,write_table


def report(rows):
    out=dict(n=len(rows),graphs=len({r['key'] for r in rows}))
    for k in ('both','cboth','direct'):
        records=[r['outputs'][k] for r in rows]
        value={q:sum(v['score'][q] for v in records) for q in ('right','correct','changed')}
        value.update(terminal=sum(v['terminal'] for v in records),
                     projected=sum(v['proj']['correct'] for v in records),
                     directed=sum(v['directed'] for v in records),
                     no_D=sum(v['masked']['correct'] for v in records),
                     bias=median(abs(v['score']['b']) for v in records),
                     response=median(abs(v['score']['r']) for v in records))
        if k!='direct':
            def change(r):
                return r['outputs']['direct']['score']['correct']-r['outputs'][k]['score']['correct']
            value['direct_diff']=paired(rows,change)
            value.update(gain=sum(change(r)>0 for r in rows),lost=sum(change(r)<0 for r in rows))
        else:
            value['limited']=sum(v['limited'] for v in records)
        out[k]=value
    return out


def combine():
    groups=defaultdict(list)
    hashes={}
    detail=[]
    lock=digest(Path('locked.json'))
    for path in sorted(Path('swaps').glob('*.json')):
        d=e.read(path)
        assert d['lock']==lock
        old=PREV/path
        assert digest(old)==N['swaps']['files'][path.name]
        hashes[path.name]=digest(path)
        tag='prior4' if int(path.stem.split('_')[0])<80 else 'holdout'
        for r,ref in zip(d['rows'],e.read(old)['rows'],strict=True):
            assert all(r[k]==ref[k] for k in ('key','index','time','seed','head','recv','give','p','q'))
            assert r['outputs']['both']==ref['outputs']['both']
            r['outputs']['cboth']=ref['outputs']['cboth']
            for part,ok in [('all',True),('inner',r['outputs']['control']['inner']),
                            ('selected',r['selected']),('relost',r['selected'] and r['relost'])]:
                if ok:
                    groups[tag+'/'+part].append(r)
            v=r['outputs']['direct']
            detail.append(dict(tag=tag,**{k:r[k] for k in ('key','seed','head','time','recv','give','p','q')},
                **v['score'],level=v['l'],projected=v['proj']['correct'],masked=v['masked']['correct'],
                terminal=v['terminal'],limited=v['limited']))
    assert len(hashes)==100 and len(detail)==1742
    assert len(groups['prior4/inner'])==1433 and len(groups['holdout/all'])==287
    write_table('pairs',detail)
    result=dict(files=hashes,lock=lock,groups={k:report(z) for k,z in groups.items()})
    target=Path(NAME+'_pairs.json')
    target.write_text(json.dumps(result,allow_nan=False))
    print('verified',len(detail),digest(target))


if __name__=='__main__':
    c.setup()
    Path('swaps').mkdir(exist_ok=True)
    call=partial(score,arms=('direct',))
    if sys.argv[1]=='smoke':
        call((86,0,True))
    elif sys.argv[1]=='all':
        assert c.locked()['common']==digest(Path('common/seal.json'))
        jobs=[(i,s,False) for i in range(90) if i%20<10 for s in (0,1)]
        with get_context('fork').Pool(8) as pool:
            pool.map(call,jobs,chunksize=1)
        combine()
