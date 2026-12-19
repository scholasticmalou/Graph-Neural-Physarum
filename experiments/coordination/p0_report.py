"""P0 frozen score audit. Run as python -B -m experiments.coordination.p0_report."""
import csv
import json
import numpy as np
from .u1_report import ROOT as p, BASE as base, transport,lp,sha,PANEL,quantities,summarize

out=p.parent/'genfp_v01_p0_20261219'


def wireless():
    batch=np.load(PANEL)
    values=np.load(out/'air/air.npz')
    report={}
    for key,x in values.items():
        q=summarize(quantities(x,batch['stage'],batch['feasible']))
        first=x[batch['stage']==0][batch['feasible'],:7]
        ok=first[:,:,2]<=1e-8
        q.update(n7=int(ok.any(1).sum()),q7=int((ok&(first[:,:,0]>=3)).any(1).sum()))
        report[key]=q
    sample=batch['stage']==0
    pairs={}
    for steps in (7,16):
        for seed in (0,1):
            def wins(i):
                x=values[f'{i}_{seed}_full'][sample][batch['feasible'],:steps]
                return ((x[:,:,2]<=1e-8)&(x[:,:,0]>=3)).any(1)
            b,a=wins(0),wins(1)
            pairs[f'{steps}_{seed}']=[int((a&~b).sum()),int((~a&b).sum())]
    report['added_lost_q3']=pairs
    return report


def scope():
    ans={}
    for name,folder in [('local',p/'aligned'),('coef',out/'coef'),('global',out/'global')]:
        micro=folder if name!='local' else p/'qualified'
        vals=transport(micro,('micro',))
        row={k:v for k,v in vals.items() if 'full' in k}
        for key,v in lp(folder).items():
            if 'full' not in key:
                continue
            where,_,seed=key.split('_')
            with np.load(p/'aligned'/(where+'.npz')) as a,np.load(folder/(where+'.npz')) as b:
                left=a['full_'+seed].sum(2)
                right=b['full_'+seed].sum(2)
                metric=np.max if where=='packing' else np.min
                diff=(metric(left,1)-metric(right,1))*(1 if where=='packing' else -1)
                v['wins_local']=int((diff>1e-10).sum())
            row[key]=v
        ans[name]=row
    for s in (0,1):
        models=[np.load(d/f'micro_{s}.npz') for d in [p/'qualified',out/'coef',out/'global']]
        for task in ('D','N','M','event'):
            samples=[k for k in models[0] if k.endswith('/full/m') and
                     (('/M_' in k) if task=='M' else k.endswith('_'+task+'/full/m'))]
            stack=lambda model:np.concatenate([np.where(model[k]>=0,model[k[:-1]+'j'],np.inf).min(1) for k in samples])
            v=stack(models[0])
            for name,model in zip(['coef','global'],models[1:]):
                c=stack(model)
                ok=np.isfinite(v)&np.isfinite(c)
                row=ans[name][f'M-{task}_full_{s}']
                assert len(v)==row['n']
                row.update(common=int(ok.sum()),rel_local=float((v[ok]/c[ok]-1).mean()),
                           wins_local=int((v[ok]<c[ok]).sum()),unique_local=int((np.isfinite(v)&~np.isfinite(c)).sum()),
                           unique_other=int((~np.isfinite(v)&np.isfinite(c)).sum()))
    return ans


def damage():
    d={(r['case'],r['method'],r['seed']):r for r in csv.DictReader((base/'ledger.csv').open()) if r['phase']=='public' and r['cap']=='16' and r['task']=='M-event'}
    def read(s):
     f=np.load(p/f'qualified/micro_{s}.npz')
     return {k.split('/full/')[0]+'/'+str(i):m for k in f if k.endswith('event/full/m') for i,m in enumerate(f[k])}
    a,b=read(0),read(1)
    assert len(a)==len(b)==223 and all(a[k][0]==b[k][0] for k in a)
    deep={k for k in a if a[k][0]<-.8}
    fa,fb=[{k for k in deep if z[k].max()<0} for z in [a,b]]
    md={k for k in deep if d[k,'MD','-']['success']=='True'}
    sa,sb=[{k for k in deep if d[k,'shared-v1',s]['success']=='True'} for s in '01']
    raw=json.loads((out/'damage.json').read_text())
    lookup={(r['case'],r['method']):r for r in raw}
    for (k,model),v in lookup.items():
        if model.startswith('v'):
            flag=max((a if model=='v0' else b)[k])>=0
        else:
            label,seed=('MD','-') if model=='md' else ('shared-v1',model[-1])
            flag=d[k,label,seed]['success']=='True'
        assert bool(v['solved'])==flag,(k,model)
    both=fa&fb
    assert (len(deep),len(fa),len(fb),len(both))==(84,32,32,29)
    groups={'md':both&md,'old':(both&sa&sb)-md,'one':(both&(sa^sb))-md,
            'none':both-sa-sb-md,'both_ok':deep-fa-fb}
    report={}
    for group,ids in groups.items():
        seq=sorted(ids)
        name='md' if group=='md' else 'old0'
        if group=='one' and not ids&sa:
            name='old1'
        rec=[lookup[k,name] for k in seq]
        def field(k):
            return np.array([v[k] for v in rec])
        num=lambda arr:int(arr.sum())
        report[group]=dict(ids=seq,n=len(seq),method=name,initial=float(np.median(field('initial'))),
            early=num(field('step_slope')>0),positive=num(field('slope')>0),pos_interact=num(field('interact')>1e-6),
            interaction=float(np.median(field('interact'))),both_needed=num((field('solo')<=0)&(field('rest')<=0)&(field('change')>0)),
            sign_flip=num(field('q')*field('q0')<0),tiny=num(field('size')<=.25),
            rank=float(np.median(field('rank')/field('count'))),top_quarter=num(field('rank')/field('count')<=.25),
            time=float(np.median(field('t'))),matched=[num(field('matched'+s)>1e-8) for s in '01'],
            v_add=[num(field('early'+s)>1.e-12) for s in '01'])
    detail={}
    for model in ('old0','old1','v0','v1'):
        records=[lookup[k,model] for k in sorted(groups['old'])]
        def q(k):
            return np.array([r[k] for r in records])
        detail[model]=dict(step=int(np.median(q('t'))),tv=float(np.median(q('tv'))),
            topq=num(q('rank')/q('count')<=.25),tiny=num(q('size')<=.25),
            matched=[num(q('matched'+s)>1e-8) for s in '01'],
            net_add=[num(q('early'+s)>1e-12) for s in '01'],
            flip=num(q('q')*q('q0')<0),synergy=num(q('interact')>1e-6),
            split_miss=num(q('initial')+np.maximum(q('solo'),q('rest'))<0),
            additive_miss=num(q('initial')+q('solo')+q('rest')<0))
    report['old_paired']=detail
    return report


if __name__=='__main__':
    for f in out.glob('*/*.pt'):
        meta=json.loads(f.with_suffix('.json').read_text())
        assert meta['sha']==sha(f)
        assert len(meta.get('hist',meta.get('log',[])))==(24 if f.parent.name=='air' else 16 if 'micro' in f.name else 8)
    assert len(list(out.glob('*/*.pt')))==16
    data=dict(scope=scope(),air=wireless(),damage=damage())
    data['hashes']={str(f.relative_to(out)):sha(f) for f in out.glob('**/*') if f.suffix in ('.npz','.pt') or f.name=='damage.json'}
    (out/'summary.json').write_text(json.dumps(data,indent=2,allow_nan=False))
    print(len(data['hashes']))
