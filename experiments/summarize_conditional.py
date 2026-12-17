"""Aggregate matched delivery, capacity, retention, and strict remote tests."""
from collections import defaultdict
from statistics import mean,median
from pathlib import Path
import csv
import json
import math
import sys
import torch

from summarize_service_pair import paired, comparison, base, TAGS, verify_row, read, digest

NAME='GENFP_CONDITIONAL_SERVICE_2026-12-13'
NEW=('cup','cboth')
ARMS=('w1','control','path','replay','margin','up','both',*NEW)
PAIRS=(('cboth','cup'),('cup','up'),('cboth','both'),('cboth','masked'),('cboth','w1'),('cup','w1'))


def table(name,rows):
    with Path(NAME+'_'+name+'.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def training():
    result={}
    for label,r in read(Path('locked.json'))['trials'].items():
        src=Path('out',label,'history.json')
        assert digest(src)==r['history']
        log=read(src)
        rec=dict(metadata=r,normal_active=sum(not item['silent'] for item in log),
                 zero=sum(not item['grads'] for item in log))
        params=torch.load(src.parent/'e24.pt',weights_only=True)
        rec['retention']={name:t.tolist() for name,t in params.items() if name.startswith('retention.')}
        rec['loose_positive']=sum(item['terms'][1]>0 for item in log)
        rec['normal_positive']=sum(item['normal']>0 for item in log)
        rec['normal_nonzero_batches']=[dict(i=i,ids=v['nom'],head=v['head']) for i,v in enumerate(log) if not v['silent']]
        rec['epoch']=[]
        for i in range(0,len(log),16):
            epoch=log[i:i+16]
            rec['epoch'].append(dict(epoch=i//16+1,task=epoch[0]['task'],
                mean_strict=mean(x['terms'][0] for x in epoch),after=sum(x['coverage'][0]['after'] for x in epoch),
                rho_grad=sum('retention.weight' in x['grads'] for x in epoch)))
        for name in ('retention.weight','retention.bias','output.weight','project.weight','paths.edge',
                     'paths.node','body.memory.weight_hh','global_service.net.2.weight'):
            rec[name]=sum(name in item['grads'] for item in log)
        for tag in ('tight','wide','all'):
            for idx,kind in enumerate(('strict','loose')):
                cov=[item['coverage'][idx] for item in log if tag=='all' or item['task']==tag]
                v={k:sum(x[k] for x in cov) for k in ('n','active','exits','exited','after','eligible','prefix')}
                v['rho_out']=sum(x['rho_sum'] for x in cov)/v['after'] if v['after'] else None
                v['mean_level_out']=sum(x['level_sum'] for x in cov)/v['after'] if v['after'] else None
                v['max_delta']=max(x['max_delta'] for x in cov)
                rec[tag+'_'+kind]=v
        result[label]=rec
    return result


def capacity(rows):
    valid=[x for x in rows if x['n']]
    result=dict(states=len(rows),eligible=len(valid),pairs=sum(x['n'] for x in valid),
                limited=sum(x['limited'] for x in valid),silent=sum(x['l']==0 for x in rows))
    if valid:
        result.update(rate=mean(x['limited']/x['n'] for x in valid),level=mean(x['l'] for x in valid),
                      mean_m=mean(x['m'] for x in valid),peak=max(x['max_delta'] for x in valid))
    return result


def stats(rows,k):
    vals=[r['out'][k] for r in rows]
    hits=[v['first_service'] for v in vals if v['first_service'] is not None]
    rec=dict(n=len(vals),ever=len(hits),median_first=median(hits) if hits else None)
    for f in ('first','ok','relost','reopened','clean','new'):
        rec[f]=sum(x[f] for x in vals)
    for f in ('area','total_tv','net','final_gap'):
        rec[f]=mean(x[f] for x in vals)
    if k in NEW:
        rec['silent']=sum(x['silent'] for x in vals)
        rec['exit']=sum(x['exit'] is not None for x in vals)
        rec['cross']=capacity([x['cross_cap'] for x in vals if x['cross'] is not None])
        rec['cross_silent']=sum(x.get('cross_silent',False) for x in vals)
    rec['gained']=sum(r['out'][k]['ok'] and not r['out']['w1']['ok'] for r in rows)
    rec['lost']=sum(not r['out'][k]['ok'] and r['out']['w1']['ok'] for r in rows)
    rec['cost_all']=100*math.expm1(mean(math.log(r['out'][k]['obj']/r['out']['w1']['obj']) for r in rows))
    return rec


def edge_stats(rows):
    group={}
    for k in ('w1','up','both','cup','cboth','masked'):
        rec=stats(rows,k)
        vals=[r['out'][k] for r in rows]
        rec['ever_lost']=sum(any(y>1e-4 for y in v['path'][1:]) for v in vals)
        rec['step1_diss']=100*math.expm1(mean(math.log(r['out'][k]['diss1']/r['out']['w1']['diss1']) for r in rows))
        rec['common']=paired(rows,lambda r: math.log(r['out'][k]['diss']/r['out']['w1']['diss'])
                              if r['out'][k]['ok'] and r['out']['w1']['ok'] else None,True)
        if k in NEW:
            rec['cap']=capacity([x['first_cap'] for x in vals])
        group[k]=rec
    return group


def retention(rows):
    result=dict(n=len(rows),graphs=len({r['key'] for r in rows}),median_cut=median(r['t'] for r in rows))
    for a,b in (('keep','reset'),('loose','loose_reset')):
        for k in (a,b):
            result[k]={field:sum(r[k][field] for r in rows) for field in ('first','ok','stable')}
            result[k].update(mean_l=mean(r[k]['l'] for r in rows),mean_rho=mean(r[k]['rho'] for r in rows),
                             residual=mean(r[k]['residual'][0] for r in rows))
        result[a+'-reset']=dict(gained=sum(r[a]['ok'] and not r[b]['ok'] for r in rows),
            lost=sum(r[b]['ok'] and not r[a]['ok'] for r in rows),
            diff=paired(rows,lambda r:r[a]['ok']-r[b]['ok']),
            stable=paired(rows,lambda r:r[a]['stable']-r[b]['stable']),
            diss=paired(rows,lambda r:math.log(r[a]['diss']/r[b]['diss']) if r[a]['ok'] and r[b]['ok'] else None,True))
    return result


def delivery(lock):
    groups,edge,branch=defaultdict(list),defaultdict(list),defaultdict(list)
    files,detail,loose={},[],{}
    seen=set()
    for p in sorted(Path('scores').glob('*.json')):
        files[p.name]=digest(p)
        d=read(p)
        assert d['lock']==lock
        for r in d['rows']:
            tag=r['tag']
            task=r['task']
            case=(r['key'],r['head'],r['seed'])
            token=case+(task,r['level'])
            assert token not in seen
            seen.add(token)
            if task=='loose':
                loose[case]=r['out']
            for k,v in r['out'].items():
                verify_row(v)
                if k not in NEW:
                    continue
                f=v['first_cap']
                c=v.get('cross_cap',{})
                detail.append(dict(panel=tag,task=task,level=r['level'],graph=r['key'],seed=r['seed'],
                    head=r['head'],arm=k,**{field:v[field] for field in ('first_service','ok','clean','reopened',
                    'relost','area','final_gap','diss','obj','silent','exit','cross')},first_l=f['l'],m=f['m'],
                    limited=f['limited'],pairs=f['n'],cross_limited=c.get('limited'),cross_pairs=c.get('n'),
                    cross_l=c.get('l'),cross_m=c.get('m')))
            sections=[tag,'prior4'] if tag!='holdout' else [tag]
            if task=='edge':
                for part in ('all','head'+str(r['head']),r['size']+'_'+str(r['head'])):
                    edge[f"{part}/{r['level']}"].append(r)
                continue
            for sec in sections:
                for part in ('all','seed'+str(r['seed']),'head'+str(r['head']),r['size']+'_'+str(r['head'])):
                    groups[f'{sec}/{task}/{part}'].append(r)
        for r in d['branches']:
            tag='prior4' if int(p.stem[4:])<80 else 'holdout'
            for t in (tag,'all'):
                prefix=f"{t}/{r['task']}/{r['arm']}"
                branch[prefix].append(r)
                branch[prefix+f"/seed{r['seed']}"].append(r)
                branch[prefix+f"/head{r['head']}"].append(r)
    assert len(files)==150 and len(seen)==2720+5600
    table('delivery',detail)
    result,contrasts={},{}
    for key,rows in groups.items():
        tag,task,part=key.split('/')
        result[key]={k:stats(rows,k) for k in ARMS}
        if task!='loose':
            result[key]['masked']=stats(rows,'masked')
        if task in ('wide','tight') and tag in ('next','holdout'):
            for k in ARMS:
                def joint(r):
                    z=loose[r['key'],r['head'],r['seed']]
                    return r['out'][k]['ok'] and z[k]['ok'] and z[k]['obj']<=1.02*z['w1']['obj']
                result[key][k]['joint']=sum(joint(r) for r in rows)
        if part=='all' and task in ('wide','tight'):
            contrasts[key]={a+'-'+b:comparison(rows,a,b) for a,b in PAIRS}
    assert result['prior4/wide/all']['both']['ok']==492 and result['holdout/wide/all']['up']['ok']==113
    checks=base.decide(result,panels=TAGS,arms=NEW,policies=('w1','up','both',*NEW))
    return dict(files=files,groups=result,checks=checks,contrasts=contrasts,
                edge={k:edge_stats(v) for k,v in edge.items()},memory={k:retention(v) for k,v in branch.items()})


def swap_summary(rows):
    out=dict(n=len(rows),graphs=len({r['key'] for r in rows}))
    for k in ('control','up','both',*NEW):
        vals=[r['outputs'][k] for r in rows]
        rec={key:sum(v['score'][key] for v in vals) for key in ('changed','right','correct')}
        rec.update({key:sum(v[key] for v in vals) for key in
                    ('directed','net_directed','inner','immediate','terminal','both_safe')})
        rec.update(projected=sum(v['proj']['correct'] for v in vals),
                   retained=sum(v['directed'] and v['net_directed'] for v in vals),
                   initial_ok=sum(v['original']['immediate'] for v in vals),
                   original_ok=sum(v['original']['ok'] for v in vals),
                   uninterrupted=sum(not v['original']['reopened'] and v['original']['ok'] for v in vals))
        if k in NEW:
            rec.update(limited=sum(v['limited'] for v in vals),median_l=median(v['l'] for v in vals),
                       feasible_right=sum(not v['limited'] and v['score']['right'] for v in vals),
                       bias=median(abs(v['base']['b']) for v in vals),
                       response=median(v['delta']['r'] for v in vals),
                       bias_drop=median(abs(v['base']['b'])-abs(v['score']['b']) for v in vals),
                       gamma=median(v['score']['margin'] for v in vals),
                       wrong=sum(v['score']['changed'] and not v['score']['right'] for v in vals),
                       pressured=sum(v['score']['right'] and not v['score']['correct'] for v in vals))
            if k=='cboth':
                rec['without_D']=sum(v['masked']['correct'] for v in vals)
        out[k]=rec
    for a,b in PAIRS[:3]:
        comp={}
        for field in ('correct','right','terminal','directed'):
            def flag(r,k):
                v=r['outputs'][k]
                return v['score'][field] if field in ('correct','right') else v[field]
            comp[field]=dict(gain=sum(flag(r,a) and not flag(r,b) for r in rows),
                lost=sum(flag(r,b) and not flag(r,a) for r in rows),diff=paired(rows,lambda r:flag(r,a)-flag(r,b)))
        for side in ('original','swapped'):
            def cost(r):
                u,v=(r['outputs'][k][side] for k in (a,b))
                if u['ok'] and v['ok']:
                    return math.log(u['diss']/v['diss'])
            comp[side]=paired(rows,cost,True)
        out[a+'-'+b]=comp
    return out


def swaps(lock):
    groups=defaultdict(list)
    detail=[]
    files={}
    for f in sorted(Path('swaps').glob('*.json')):
        d=read(f)
        files[f.name]=digest(f)
        assert d['lock']==lock
        i=int(f.stem.split('_')[0])
        tag='prior4' if i<80 else 'holdout'
        for r in d['rows']:
            flags={'all':True,'inner':r['outputs']['control']['inner'],'selected':r['selected'],
                   'relost':r['selected'] and r['relost'],'lost_all':r['relost'],f"seed{r['seed']}":True}
            for key,valid in flags.items():
                if valid:
                    groups[tag+'/'+key].append(r)
            for k in NEW:
                v=r['outputs'][k]
                detail.append(dict(tag=tag,shard=i,graph=r['key'],arm=k,seed=r['seed'],idx=r['index'],t=r['time'],
                    p=r['p'],q=r['q'],recv=r['recv'],give=r['give'],selected=r['selected'],relost=r['relost'],
                    old_inner=flags['inner'],level=v['l'],base_bias=v['base']['b'],base_r=v['base']['r'],
                    delta_bias=v['delta']['b'],delta_r=v['delta']['r'],bound=v['cap'],limited=v['limited'],
                    gamma=v['score']['margin'],right=v['score']['right'],correct=v['score']['correct'],
                    inner=v['inner'],projected=v['proj']['correct'],directed=v['directed'],terminal=v['terminal']))
    assert len(files)==100 and len(detail)==3484
    assert [len(groups[k]) for k in ('prior4/all','prior4/inner','prior4/relost','holdout/all','holdout/relost')]==[1455,1433,74,287,12]
    table('witness',detail)
    return dict(files=files,groups={key:swap_summary(rows) for key,rows in groups.items()})


if __name__=='__main__':
    lock=digest(Path('locked.json'))
    result=dict(lock=lock,training=training(),initial=read(Path('coverage.json')))
    if sys.argv[1] in ('full','all'):
        result['delivery']=delivery(lock)
    if sys.argv[1] in ('swaps','all'):
        result['swaps']=swaps(lock)
    dest=Path(NAME+'.json' if sys.argv[1]=='all' else sys.argv[1]+'.json')
    dest.write_text(json.dumps(result,allow_nan=False))
    print('verified',dest,digest(dest))
