"""Delivery, rebounding, matched release, and gate ceiling diagnostics."""
from collections import defaultdict
from pathlib import Path
from statistics import fmean
import csv
import json
import math

from summarize_service_pair import paired,read,digest,TAGS
from evaluate_service_gates import ARMS,MODELS,INDEX

NAME="GENFP_RETAIN_AUTHORITY_2026-12-13"
TOL=1e-4


def table(suffix,rows):
    with Path(NAME+suffix+'.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main_stats(rows,k):
    values=[r['out'][k] for r in rows]
    hits=[v for v in values if v['first']]
    sums=('first','first_lost','ok','stable','relost','clean','new')
    out=dict(n=len(rows),**{f:sum(v[f] for v in values) for f in sums})
    out.update({f:fmean(v[f] for v in values) for f in ('area','first_tv','second_tv')})
    if k not in MODELS or not hits:
        return out
    out.update(released_ever_lost=sum(max(v['loose'])>TOL for v in hits),
               released_t2_lost=sum(v['loose'][1]>TOL for v in hits),
               released_final_lost=sum(v['loose'][-1]>TOL for v in hits),
               released_tv=fmean(v['loose_second_tv'] for v in hits),
               hit_tv=fmean(v['second_tv'] for v in hits))
    for key in ('rho','l','alpha','gate','q'):
        out[key]=fmean(v['tight'][key][0] for v in hits)
        out['released_'+key]=fmean(v['release'][key][0] for v in hits)
    out['lower_when_released']=sum(v['release']['gate'][0]<v['tight']['gate'][0] for v in hits)
    out['both_out']=sum(v['release']['alpha'][0]==v['tight']['alpha'][0]==0 for v in hits)
    out['lower_both_out']=sum(v['release']['alpha'][0]==v['tight']['alpha'][0]==0 and
                              v['release']['gate'][0]<v['tight']['gate'][0] for v in hits)
    return out


def compare(rows,k,ref):
    x=[v['out'][k] for v in rows]
    y=[v['out'][ref] for v in rows]
    def delta(r,f):
        a,b=r['out'][k],r['out'][ref]
        if f=='diss':
            return math.log(a[f]/b[f]) if a['ok'] and b['ok'] else None
        if f=='first_lost' and not a['first']:
            return None
        return a[f]-b[f]
    out={f:paired(rows,lambda r:delta(r,f),f=='diss') for f in ('ok','clean','area','diss','relost')}
    out.update(gain=sum(a['ok'] and not b['ok'] for a,b in zip(x,y)),
               lost=sum(b['ok'] and not a['ok'] for a,b in zip(x,y)))
    if ref in MODELS:
        out['first_lost']=paired(rows,lambda r:delta(r,'first_lost'))
        for i in (1,5,14):
            def power(r):
                a,b=r['out'][k],r['out'][ref]
                if a['first'] and max(a['loose'][i],b['loose'][i])<=TOL:
                    return math.log(a['loose_power'][i]/b['loose_power'][i])
            out['release_T'+str(i+1)]=paired(rows,power,True)
        out['gate']=paired(rows,lambda r: r['out'][k]['tight']['gate'][0]-
                           r['out'][ref]['tight']['gate'][0] if r['out'][ref]['first'] else None)
    return out


def decay(rows,k,branch):
    out=[]
    for lag in range(1,4):
        records=[]
        for r in rows:
            v=r['out'][k]
            if not v['first']:
                continue
            z=v[branch]
            if any(a!=0 for a in z['alpha'][:lag]):
                continue
            j=lag-1
            gap=v['path'] if branch=='tight' else v['loose']
            records.append((z['last'][j],z['rho'][j],z['l'][j],z['q'][j],z['gate'][j],gap[lag]>TOL))
        if records:
            out.append(dict(lag=lag,n=len(records),lost=sum(v[-1] for v in records),
                **{f:fmean(v[i] for v in records) for i,f in enumerate(('cap','rho','l','q','gate'))}))
    return out


def edge_stats(rows):
    result={}
    for k in rows[0]['out']:
        v=[r['out'][k] for r in rows]
        def power(r):
            a,b=r['out'][k],r['out']['w1']
            if a['ok'] and b['ok']:
                return math.log(a['diss']/b['diss'])
        result[k]=dict(n=len(v),ok=sum(x['ok'] for x in v),silent=sum(x.get('silent',False) for x in v),
                lost=sum(max(x['path'][1:])>TOL for x in v),
                cost=100*math.expm1(fmean(math.log(r['out'][k]['obj']/r['out']['w1']['obj']) for r in rows)),
                diss=paired(rows,power,True))
    return result


def main():
    rows,files,seen=[],{},set()
    lock=digest(Path('locked.json'))
    code=digest(Path('experiments/evaluate_service_gates.py'))
    for p in sorted(Path('scores').glob('*.json')):
        data=read(p)
        assert data['lock']==lock and data['code']==code
        files[p.name]=digest(p)
        for r in data['rows']:
            token=tuple(r[k] for k in ('key','task','seed','head','level'))
            assert token not in seen
            seen.add(token)
            rows.append(r)
    assert len(files)==150 and len(rows)==8000
    groups,nominal,edge=defaultdict(list),defaultdict(list),defaultdict(list)
    detail,gates=[],[]
    for r in rows:
        task,tag=r['task'],r['tag']
        parts=('all','head'+str(r['head']),'seed'+str(r['seed']),r['size']+'_'+str(r['head']))
        if task=='edge':
            for part in parts:
                edge[part+'/'+str(r['level'])].append(r)
        else:
            for subset in [tag,'all']+(['prior4'] if tag!='holdout' else []):
                for part in parts:
                    dest=nominal if task=='nominal' else groups
                    dest[subset+'/'+task+'/'+part].append(r)
        for k in MODELS:
            v=r['out'][k]
            meta=dict(**{f:r[f] for f in ('tag','key','task','seed','size','head','level')},arm=k)
            detail.append(dict(**meta,ok=v['ok'],clean=v['clean'],diss=v['diss'],silent=v.get('silent'),
                first=v['first'],first_lost=v.get('first_lost'),area=v['area'],second_tv=v.get('second_tv')))
            if task in ('tight','wide'):
                assert v['first']==r['out']['direct']['first']
                assert v['first_lost']==(v['first'] and v['path'][1]>TOL)
                assert v['stable']==(max(v['path'])<=TOL)
                assert v['ok']==(v['path'][-1]<=TOL)
                for branch,d,power in [('tight','path','power'),('release','loose','loose_power')]:
                    record=v[branch]
                    for j in range(14):
                        gates.append(dict(**meta,branch=branch,step=j+2,first=v['first'],
                            gap=v[d][j+1],power=v[power][j+1],
                            **{f:seq[j] for f,seq in record.items()}))
    table('_delivery',detail)
    table('_gates',gates)
    result={name:{k:main_stats(v,k) for k in v[0]['out']} for name,v in groups.items()}
    contrasts={}
    for name,v in groups.items():
        if name.split('/')[0] in ('prior4','holdout','all') and name.endswith('/all'):
            contrasts[name]={a+'-'+b:compare(v,a,b) for a,b in
                             [('shared','direct'),('split','direct'),('split','shared'),
                              ('shared','both'),('split','both')]}
    delays={t:{arm:{b:decay(groups[f'all/{t}/all'],arm,b) for b in ('tight','release')}
               for arm in MODELS} for t in ('tight','wide')}
    normal={name:edge_stats(v) for name,v in nominal.items()}
    edges={name:edge_stats(v) for name,v in edge.items()}
    checks={}
    for arm in MODELS:
        for tag in TAGS:
            t=result[tag+'/tight/all']
            w=result[tag+'/wide/all']
            checks[tag+'/'+arm]=dict(
                nominal=all(normal[tag+'/nominal/'+cell][arm]['cost']<=2 and
                            normal[tag+'/nominal/'+cell][arm]['ok']==normal[tag+'/nominal/'+cell][arm]['n']
                            for cell in ('id_0','id_1','ood_0','ood_1')),
                local=all(t[arm][k]>=t['path'][k]-3.2 for k in ('ok','clean')),
                wide=w[arm]['ok']>=w['replay']['ok'] and w[arm]['relost']<w['path']['relost'] and
                     w[arm]['area']<w['replay']['area'])
        p=normal['all/nominal/all'][arm]
        assert p['ok']==p['silent']==800 and p['cost']==0
    for task in ('tight','wide'):
        for flag in ('first','ok','clean','relost'):
            key=f'all/{task}/all'
            assert result[key]['direct'][flag]==INDEX['groups'][key]['direct'][flag]
    report=dict(lock=lock,files=files,training=read(Path('locked.json'))['trials'],
                groups=result,nominal=normal,edge=edges,checks=checks,contrasts=contrasts,delay=delays)
    target=Path(NAME+'.json')
    target.write_text(json.dumps(report,allow_nan=False))
    print('verified',len(detail),len(gates),digest(target))


if __name__=='__main__':
    main()
