"""Conditional T1 -> T2 counterfactuals, with topology-level paired intervals."""
import csv
import json
from collections import Counter
from statistics import fmean, median

from summarize_ud_cross import ROOT, NAME, contrast, digest


def stats(group, detailed):
    def select(key):
        return [r['arms'][key] for r in group]
    out = dict(n=len(group), graphs=len({r['key'] for r in group}),
               slack_min=min(r['slack'] for r in group),
               gate=fmean(r['l'] for r in group), outside=sum(r['alpha']==0 for r in group))
    for k in group[0]['arms']:
        vals=select(k)
        v=dict(fail=sum(not p['ok'] for p in vals),
               tv=fmean(p['tv'] for p in vals),gap=fmean(p['gap'] for p in vals))
        if 'scale' in vals[0]:
            v.update(max_error=max(p['error'] for p in vals),
                     spread_gt6=sum(p['spread']>6 for p in vals))
        out[k]=v
    if detailed:
        for left,right in [('N','O'),('N','N_eq'),('N','open'),('clear_h','N'),
                           ('blend','O'),('blend','blend_eq'),('blend_eq','O')]:
            a,b=select(left),select(right)
            out[left+'-'+right]=dict(
                rescued=sum(not l['ok'] and r['ok'] for l,r in zip(a,b,strict=True)),
                hurt=sum(l['ok'] and not r['ok'] for l,r in zip(a,b,strict=True)),
                fail=contrast(group,lambda r: r['arms'][right]['ok']-r['arms'][left]['ok']))
    return out


def main():
    index=json.loads((ROOT/(NAME+'.json')).read_text())
    rows,detail=[],[]
    calls=Counter()
    summary=dict(groups={},files={},projection={})
    for j,signature in index['files'].items():
        src=ROOT/f'cross_{j}.json'
        assert digest(src)==signature
        orig=json.loads(src.read_text())
        lookup={(r['task'],r['key'],r['seed']):r for r in orig['rows']}
        for stage,script in [('cut','audit_ud_second_cut'),('stress','audit_ud_dilution')]:
            path=ROOT/f'{stage}_{j}.json'
            data=json.loads(path.read_text())
            assert data['code']==digest(ROOT/(script+'.py'))
            summary['files'][path.name]=digest(path)
            calls.update(data['calls'])
        for r in data['rows']:
            base=lookup[r['task'],r['key'],r['seed']]
            z=base['cells'][r['cut']]
            assert z['first']==r['first']
            assert abs(z['path'][1]-r['arms'][r['cut'][0]]['gap'])<1e-8
            if r['cut']=='NO':
                detail.append(dict(task=r['task'],betaO=base['betaO'],
                    betaNeq=base['betaN']*base['cells']['NO']['scale'],
                    betaNswap=base['betaO']*base['probes']['NwithO_eq']['scale'],
                    betaOswap=base['betaN']*base['probes']['OwithN_eq']['scale']))
            rows.append(r)
    assert len(rows)==3200==len({(r['task'],r['head'],r['seed'],r['key'],r['cut']) for r in rows})
    summary['calls']=dict(calls)
    for t in ('tight','wide'):
        summary['projection'][t]={k:median(v[k] for v in detail if v['task']==t)
                                  for k in ('betaO','betaNeq','betaNswap','betaOswap')}
        for c in ('OO','NO'):
            subjects=[r for r in rows if r['cut']==c and r['task']==t and r['first']]
            groups=dict(all=subjects, outside=[r for r in subjects if r['alpha']==0],
                        inside=[r for r in subjects if r['alpha']>0],
                        both=[r for r in subjects if r['both']],
                        holdout=[r for r in subjects if r['tag']=='holdout'],
                        prior4=[r for r in subjects if r['tag']!='holdout'])
            for label,g in groups.items():
                if g:
                    summary['groups'][t+'/'+c+'/'+label]=stats(g,label in ('all','both'))
    dest=ROOT/(NAME+'_cut.json')
    dest.write_text(json.dumps(summary,allow_nan=False))
    with (ROOT/(NAME+'_cut.csv')).open('w',newline='') as f:
        metadata=[k for k in rows[0] if k!='arms']
        writer=csv.DictWriter(f,fieldnames=metadata+['arm','ok','gap','tv'])
        writer.writeheader()
        for r in rows:
            for arm,v in r['arms'].items():
                writer.writerow(dict(**{k:r[k] for k in metadata},arm=arm,ok=v['ok'],gap=v['gap'],tv=v['tv']))
    print('verified',len(rows),len(summary['files']),digest(dest))


if __name__=='__main__':
    main()
