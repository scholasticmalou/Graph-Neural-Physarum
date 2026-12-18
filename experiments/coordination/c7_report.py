"""Rebuild paired C7 outcomes and compare intervention budgets."""
import json
from pathlib import Path
import numpy as np
from .c6_report import PANEL, quantities, paired, summarize
from .wireless_external import sha, PINS

ROOT=Path('archive/genfp_c7_20261218')
ARMS=('sets_free','both_free','sets_equal','both_equal')


def main():
    read=lambda file:json.loads((ROOT/file).read_text())
    audit=read('audit.json')
    folder=Path(__file__).parent
    assert audit['code']==sha(folder/'c7_audit.py')
    assert audit['scores']==sha(ROOT/'scores.npz')
    assert audit['panel']==sha(PANEL)==PINS['fresh']
    assert read('gate.json')['sig']==[sha(folder/(f+'.py')) for f in ('c7_equal','c6_attention','c5_sync')]
    for seed in (0,1):
        shared=set()
        for arm in ARMS:
            key=f'{arm}_{seed}'
            record=read(key+'.json')
            assert record['sha']==sha(ROOT/(key+'.pt'))
            cfg=record['cfg']
            shared.add((cfg['order'],cfg['init']))
        assert len(shared)==1
    batch=np.load(PANEL)
    with np.load(ROOT/'scores.npz') as f:
        q={k:quantities(f[k],batch['stage'],batch['feasible']) for k in f}
    rows={k:summarize(v) for k,v in q.items()}
    assert [rows[f'frozen_{s}']['final'] for s in range(2)]==[202,197]
    rng=np.random.default_rng(707)
    boots={n:rng.multinomial(n,np.ones(n)/n,10000)/n for n in (231,512)}
    comparisons={}
    def compare(a,b):
        comparisons[a+'-'+b]=paired(q,a,b,boots)
    for arm in ARMS:
        k=arm+'_{}'
        for ref in ['frozen_{}',k+'_shift',k+'_switch']:
            compare(k,ref)
    for a,b in [('sets_equal','sets_free'),('both_equal','both_free'),
                ('both_free','sets_free'),('both_equal','sets_equal')]:
        compare(a+'_{}',b+'_{}')
    means={}
    for arm in ('frozen',*ARMS):
        for suffix in (('',) if arm=='frozen' else ('','_shift','_switch')):
            fields=[rows[f'{arm}_{seed}'+suffix] for seed in range(2)]
            mean={k:(v+fields[1][k])/(1 if isinstance(v,int) else 2) for k,v in fields[0].items()}
            means[arm+suffix]=mean
            print(arm+suffix,*[round(x,6) for x in mean.values()])
    (ROOT/'result.json').write_text(json.dumps(dict(means=means,rows=rows,paired=comparisons),
                                               indent=2,allow_nan=False))


if __name__=='__main__':
    main()
