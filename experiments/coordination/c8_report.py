"""C8 paired results. Seed-average before resampling common base graphs."""
from pathlib import Path
import json
import numpy as np
from .c6_report import quantities,paired,summarize,PANEL
from .wireless_external import PINS,sha

ROOT=Path('archive/genfp_c8_20261218')
OLD=ROOT.parent/'genfp_c7_20261218'
MASKS=('111','011','101','110','001','100','010','000')


def main():
    info=json.loads((ROOT/'audit.json').read_text())
    assert sha(PANEL)==info['panel']==PINS['fresh']
    assert sha(OLD/'scores.npz')==info['old']
    assert sha(ROOT/'scores.npz')==info['scores']
    for path,digest in info['files'].items():
        base=Path(__file__).parent if path.endswith('.py') else ROOT
        assert sha(base/path)==digest
    for key,digest in info['weights'].items():
        assert sha(ROOT/(key+'.pt'))==digest
    panel=np.load(PANEL)
    stage,ok=panel['stage'],panel['feasible']
    q={}
    for path in (OLD,ROOT):
        with np.load(path/'scores.npz') as scores:
            for k in scores:
                q[k]=quantities(scores[k],stage,ok)
    local={}
    for seed in (0,1):
        with np.load(ROOT/f'token{seed}.npz') as probe:
            for key in ("strength","content"):
                q[f"{key}_{seed}"]=quantities(probe[key],stage,ok)
        with np.load(ROOT/f'mask{seed}.npz') as m:
            same=m['same'][stage==0]
            for j,k in enumerate(MASKS):
                key=f'{k}_{seed}'
                q[key]=quantities(m[k],stage,ok)
                local[key]=dict(same=same[:,:,j].mean((0,1)).tolist(),
                                times=same[:,:,j].mean(axis=0).tolist(),
                                moved=float(m['move'+k][stage==0].mean()))
                if k=='111':
                    for col,val in q[key].items():
                        np.testing.assert_allclose(val,q[f'both_equal_{seed}'][col],atol=1e-10,rtol=0)
    rows={k:summarize(v) for k,v in q.items()}
    rng=np.random.default_rng(808)
    boots={n:rng.multinomial(n,np.ones(n)/n,10000)/n for n in (231,512)}
    groups=['frozen_{}','sets_equal_{}','both_equal_{}','global_equal_{}','constant_equal_{}',
            'global_equal_{}_switch','constant_equal_{}_switch']+[k+'_{}' for k in MASKS]
    groups.extend(["strength_{}","content_{}"])
    totals={}
    for k in groups:
        a,b=[rows[k.format(i)] for i in range(2)]
        totals[k]={field:(v+b[field])/(1 if isinstance(v,int) else 2) for field,v in a.items()}
        print(k,*[round(x,6) for x in totals[k].values()])
    pairs={}
    for i,j in [(3,0),(4,0),(3,1),(2,3),(2,4),(3,4),(3,5),(4,6),(7,8),(7,12),
                (15,3),(16,3),(15,5),(16,5)]:
        a,b=groups[i],groups[j]
        pairs[a+'-'+b]=paired(q,a,b,boots)
    flips={}
    for arm in groups:
        x=np.stack([q[arm.format(i)]["best"] for i in range(2)])
        y=np.stack([q[f"both_equal_{i}"]["best"] for i in range(2)])
        flips[arm]=[[int(((x>=t)&(y<t)).sum()),int(((x<t)&(y>=t)).sum())] for t in (0,3,3.25)]
    report=dict(rows=rows,totals=totals,pairs=pairs,local=local,relative_to_both=flips)
    (ROOT/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
