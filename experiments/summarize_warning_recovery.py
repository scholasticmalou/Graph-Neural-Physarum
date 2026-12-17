"""Paired offline evidence for the warning/retention decomposition and probe."""
from statistics import fmean,median
import csv
import math
from collections import defaultdict

from audit_warning_recovery import ROOT,LOCK,TOL,OLD,EDGE,TIGHT,digest,e,write_result
from summarize_service_pair import paired

NAME='GENFP_WARNING_RECOVERY_2026-12-13'
OLD_A='80104f662ff146e811957970b86936386b61c7ae9fac26ca5cc1f35f38b6aaba'
OLD_P='338731218006e01d98f55938690ccaf4ab872e6242c96b8c3124b727f86bc2c9'
SEAL='f1d22bac96ea935090423aae7f122948592d8192c106e71bbc6259db271be3b2'
labels=('11','10','01','00','clear2','w1','probe')


def ratio(r,k,ref='w1'):
    a,b=r['out'][k],r['out'][ref]
    if a['ok'] and b['ok']:
        return math.log(a['power'][-1]/b['power'][-1])


def geo(values):
    values=[v for v in values if v is not None]
    return 100*math.expm1(fmean(values)) if values else None


def summarize(group,edge,detail):
    res=dict(n=len(group),graphs=len({r['key'] for r in group}))
    for k in group[0]['out']:
        vals=[r['out'][k] for r in group]
        rec=dict(ok=sum(v['ok'] for v in vals),clean=sum(v['clean'] for v in vals),
            lost=sum(v['lost'] for v in vals),peak=max(v['peak'] for v in vals),
            first=sum(v['path'][0]<=TOL for v in vals),
            relost=sum(v['path'][0]<=TOL<v['path'][1] for v in vals),
            area=fmean(sum(v['path']) for v in vals),
            second=sum(v['path'][1]<=TOL for v in vals),
            phase=[sum(v['path'][j]>TOL for v in vals) for j in range(15)],
            new_loss=[sum(v['path'][j]<=TOL<v['path'][j+1] for v in vals) for j in range(14)])
        if k=='probe':
            rec.update(risky=sum(sum(v['risk']) for v in vals),
                       exposed=sum(any(v['risk']) for v in vals),
                       risk_times=[sum(v['risk'][j] for v in vals) for j in range(15)])
        if edge:
            deltas=[ratio(r,k) for r in group]
            rec.update(diss=geo(deltas),median=100*math.expm1(median(v for v in deltas if v is not None)),
                high=sum(v is not None and v>math.log(1.1) for v in deltas),
                safe=geo(ratio(r,k) for r in group if not r['out']['w1']['lost']),
                unsafe=geo(ratio(r,k) for r in group if r['out']['w1']['lost']))
            if detail:
                rec['cost_pair']=paired(group,lambda r:ratio(r,k),True)
                rec['safety_pair']=paired(group,lambda r:r['out']['w1']['lost']-r['out'][k]['lost'])
        if detail:
            for field in ('ok','clean'):
                rec[field+'_pair']=paired(group,lambda r:r['out'][k][field]-r['out']['11'][field])
            rec['vs11']=paired(group,lambda r:ratio(r,k,'11'),True)
        res[k]=rec
    if detail and edge:
        matched=[r for r in group if all(r['out'][k]['ok'] for k in ('00','01','10','11'))]
        def effect(r,weight):
            return sum(w*math.log(r['out'][k]['power'][-1]) for w,k in zip(weight,('00','01','10','11')))
        res['log_effects']={k:paired(matched,lambda r:100*effect(r,w)) for k,w in
              dict(action=(-.5,-.5,.5,.5),memory=(-.5,.5,-.5,.5),interaction=(1,-1,-1,1)).items()}
        if 'probe' in res:
            # T1 is the same W1 state for probe, 01 and 00. At T2 these predict
            # exactly the candidate outcome and the alternative intervention.
            assert not any(r['out']['probe']['risk'][0] for r in group)
            for r in group:
                z=r['out']
                assert abs(z['01']['gate'][1]-z['probe']['gate'][1])<1e-8
                assert z['probe']['risk'][1]==(z['w1']['path'][1]>TOL)
                expected=z['01'] if z['probe']['risk'][1] else z['w1']
                assert abs(z['probe']['path'][1]-expected['path'][1])<1e-7
            danger=lambda r:r['out']['probe']['risk'][1]
            count=sum(map(danger,group))
            ranked=sorted(group,key=lambda r:r['out']['probe']['gate'][1],reverse=True)
            res['danger']=dict(n=count,heads=sum(danger(r) and r['out']['01']['stimulus'][1]>0 for r in group),
                 active=sum(r['out']['01']['stimulus'][1]>0 for r in group),
                 top=sum(map(danger,ranked[:count])),random=count**2/len(group),
                 vulnerable_graphs=len({r['key'] for r in group if danger(r)}),
                 rescued=sum(danger(r) and r['out']['probe']['path'][1]<=TOL for r in group),
                 good_retained=sum(not r['out']['w1']['lost'] and not r['out']['probe']['lost'] for r in group))
    return res


def table(suffix,lines):
    with (ROOT/(NAME+suffix+'.csv')).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=lines[0].keys())
        writer.writeheader()
        writer.writerows(lines)

def main():
    sets=defaultdict(list)
    calls=defaultdict(int)
    files={}
    def get(name):
        path=ROOT/name
        files[name]=digest(path)
        d=e.read(path)
        assert d['lock']==LOCK
        return d
    main_code=digest(ROOT/'audit_warning_recovery.py')
    def register(group,trace):
        for row in group:
            entry={k:v for k,v in row.items() if k!='out'}
            for arm,v in row['out'].items():
                trace.append(dict(**entry,arm=arm,ok=v['ok'],clean=v['clean'],lost=v['lost'],peak=v['peak'],
                     diss=v['power'][-1],first_tv=v['tv'][0],first_gap=v['path'][0],second_gap=v['path'][1],
                     area=sum(v['path']),gate2=v.get('gate',[None,None])[1],
                     stimulus2=v.get('stimulus',[None,None])[1],base_risk2=v.get('risk',[None,None])[1]))
    records,challenged=[],[]
    for i in EDGE+TIGHT:
        data=get(f'audit_{i}.json')
        assert data['code'] in (OLD_A,main_code)
        calls['original_replay']+=data['calls']['total_calls']
        if i in EDGE:
            for r in data['rows']:
                if r['level'] not in (.001,.005,.01):
                    b=r['out']['w1']
                    b.update(clean=not b['lost'],power=[b['diss']])
                    records.append(dict(key=r['key'],seed=r['seed'],level=r['level'],part='prior',out=r['out']))
            continue
        transfer=get(f'transfer_{i}.json')
        assert transfer['rule']==digest(ROOT/'probe_warning_risk.py')
        assert transfer['code']==digest(ROOT/'audit_recovery_transfer.py')
        calls['recovery_probe']+=transfer['calls']['total_calls']
        for r,t in zip(data['rows'],transfer['rows'],strict=True):
            assert all(r[k]==t[k] for k in ('head','task','key','seed'))
            r['out']['probe']=t['probe']
            challenged.append(r)
    for f in sorted(ROOT.glob('probe_*.json')):
        p=get(f.name)
        assert p['seal']==SEAL and p['code']==OLD_P
        for name,entry in p['calls']:
            calls[p['tag']+'_'+name]+=entry['total_calls']
        for r in p['rows']:
            records.append(dict(**r,part=p['tag']))
    assert len(files)==175 and digest(ROOT/'fresh/seal.json')==SEAL
    assert len(records)==4000==len({(r['key'],r['seed'],r['level']) for r in records})
    assert len(challenged)==1600==len({(r['key'],r['seed'],r['task'],r['head']) for r in challenged})
    for r in records:
        for group in ('all','s'+str(r['seed'])):
            sets[f"{r['part']}/{r['level']}/{group}"].append(r)
    for r in challenged:
        for group in ('all','s'+str(r['seed']),'prior4' if r['tag']!='holdout' else 'holdout'):
            sets[f"recovery/{r['task']}/{group}"].append(r)
    report={k:summarize(group,not k.startswith('recovery'),k.endswith('/all')) for k,group in sets.items()}
    for task in ('tight','wide'):
        for k in ('ok','clean'):
            assert report['recovery/'+task+'/all']['11'][k]==OLD['groups']['all/'+task+'/all']['shared'][k]
    edge,rec=[],[]
    register(records,edge)
    register(challenged,rec)
    table('_edge',edge)
    table('_recovery',rec)
    target=ROOT/(NAME+'.json')
    write_result(target,dict(groups=report,files=files,calls=dict(calls),source=LOCK,seal=SEAL))
    print('verified',len(records),len(challenged),len(files),digest(target))


if __name__=='__main__':
    main()
