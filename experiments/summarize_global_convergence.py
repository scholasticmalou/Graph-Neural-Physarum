"""Apply the original Pair gates to E24 and verify the replayed E12 controls."""
import json
from pathlib import Path
from statistics import median

import audit_condition_release as release
import summarize_condition as main
import summarize_condition_pairs as pairs
from evaluate_global_convergence import ARM, reference
from summarize_competition import cluster, read, digest


def paired():
    wide, joint = [], []
    for i in range(80):
        if i%20>=10:
            continue
        d=read(Path(f'eval/{i}.json'))
        keys=read(Path(main.TAGS[i//20])/'seal.json')[d['split']]['keys']
        for s in ('0','1'):
            for j in range(8):
                out=d['outputs']
                key=keys[d['j']+j]
                w=[out['wide'][arm+s][j] for arm in (ARM,'global')]
                wide.append((key,*w))
                if i>=60 and d['head']==1:
                    rec=[]
                    for r,arm in zip(w,(ARM,'global'),strict=True):
                        loose=out['loose'][arm+s][j]
                        passed=loose['ok'] and loose['obj']<=1.02*out['loose']['w1'+s][j]['obj']
                        rec.append(dict(loose=passed,ok=r['ok'],joint=passed and r['ok']))
                    joint.append((key,*rec))
    assert len(wide)==640 and len(joint)==80 and len(set(k for k,*_ in wide))==160
    def contrast(rows,field):
        out=cluster(rows,field)
        for name,position in [('new',1),('old',2)]:
            out[name]=sum(row[position][field] for row in rows)
        out['gained']=sum(a[field] and not b[field] for k,a,b in rows)
        out['lost']=sum(b[field] and not a[field] for k,a,b in rows)
        return out
    return dict(wide={**{k:contrast(wide,k) for k in ('ok','relost')},'area':cluster(wide,'area')},
                joint={k:contrast(joint,k) for k in ('joint','loose','ok')})


def summarize():
    ref=reference()
    arms=('pair','global',ARM)
    main.summarize(arms=arms,comparisons=((ARM,'global'),(ARM,'pair')),filename='metrics.json')
    pairs.summarize((*main.ALL[:4],*arms))
    release.summary(False,arms=arms)
    d=read(Path('metrics.json'))
    for k,group in ref['groups'].items():
        for name,values in group.items():
            assert d['groups'][k][name]==values,(k,name)
    match=read(Path('pairs.json'))
    assert match['wide/head1']['global']['joint']==34 and match['wide/head1']['pair']['joint']==20
    branches=read(Path('release/summary.json'))
    for k,v in ref['release'].items():
        assert branches[k]==v,k
    checks=[d['checks'][tag+'/'+ARM]['passed'] for tag in main.TAGS]
    d.update(joint=match,release=branches,pooled=paired(),lock=digest(Path('locked.json')),
             all_pass=all(checks),epoch=24,training_band_pct=0)
    out=Path('GENFP_GLOBAL_CONVERGENCE_2026-12-12.json')
    out.write_text(json.dumps(d,allow_nan=False))
    print('verified',digest(out),checks,flush=True)
    if all(checks):
        with Path('A1_v2_authorized.json').open('x') as f:
            json.dump(dict(lock=d['lock'],summary=digest(out),weights={k:v for k,v in d['weights'].items()
                           if k.startswith(ARM)}),f)


if __name__=='__main__':
    summarize()
