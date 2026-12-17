"""Fixed G/F/M ladder. Select on calibration once; validation is never used for fitting."""
from pathlib import Path
from multiprocessing import get_context
import csv
import hashlib
import json
import pickle
import sys

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve, auc

ROOT=Path(__file__).resolve().parent
NAME='GENFP_ACTION_RISK_GATE_2026-12-13'
PLAN=json.loads((ROOT/'graphs.json').read_bytes())
SEAL=hashlib.sha256((ROOT/'graphs.json').read_bytes()).hexdigest()
GATE=json.loads((ROOT/'gate.json').read_bytes())
assert GATE['verified'] and GATE['seal']==SEAL
MODELS=ROOT/'probes'
COLS={'G':4,'F':60,'M':188}
TOL=1.e-4
FPR=.002
PPV=.75


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path,obj):
    path.write_text(json.dumps(obj,allow_nan=False))


def shards(split):
    for v in PLAN['items']:
        if v['split']==split:
            for j in range(0,v['spec'][0],8):
                yield v,j,ROOT/'features'/f"{v['i']}_{j}.npz"


def load_data(split):
    rows=[]
    for v,j,path in shards(split):
        with np.load(path) as a:
            assert str(a['code'])==GATE['code'] and str(a['seal'])==SEAL
            keys=a['keys']
            assert list(keys)==[v['keys'][i] for i in v['ids'] if j<=i<j+8 for _ in range(3)]
            z=a['X']
            assert z.shape==(2,len(keys),15,188)
            sh=z.shape[:-1]
            def expand(column):
                return np.broadcast_to(column,sh)
            assert np.isfinite(z).all()
            levels=expand(a['level'][None,:,None])
            assert np.allclose(a['m'][:,:,0],levels[:,:,0],rtol=0,atol=1e-12)
            assert not a['past'][:,:,0].any() and not z[:,:,0,60:].any()
            assert np.allclose(z[:,:,:,0],a['m']/np.hypot(a['m'],1.),rtol=1e-6,atol=1e-10)
            rows.append(dict(X=z.reshape(-1,z.shape[-1]),m=a['m'].ravel(),past=a['past'].ravel(),
                d=a['depth'].ravel(),level=levels.ravel(),key=expand(keys[None,:,None]).ravel(),
                seed=expand(np.arange(2)[:,None,None]).ravel(),
                n=expand(22 if v['i']%2==0 else 42).ravel(),step=expand(np.arange(1,16)).ravel()))
    data={k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    assert len(data['d'])==PLAN['counts'][split]*90
    assert np.isfinite(data['d']).all() and (data['d']>=0).all()
    assert np.isfinite(data['m']).all() and np.isfinite(data['past']).all()
    data['eligible']=data['m']>0
    data['y']=data['d']>TOL
    return data


def choose(y,p):
    precision,recall,thresholds=precision_recall_curve(y,p)
    # Each tied score enters as a single block. Thresholds are ascending.
    valid=np.argsort(p)
    fp=np.r_[0,(~y[valid])[::-1].cumsum()][len(p)-np.searchsorted(p[valid],thresholds)]
    ok=fp<=FPR*(~y).sum()
    def threshold(which):
        return float(thresholds[np.flatnonzero(which)[0]]) if which.any() else 2.
    return threshold(ok&(precision[:-1]>=PPV)),threshold(ok)


def classification(y,d,p,alarm):
    pos=int(y.sum())
    neg=int((~y).sum())
    tp=int((alarm&y).sum())
    fp=int((alarm&~y).sum())
    def div(a,b):
        return float(a/b) if b else None
    m=dict(n=len(y),positive=pos,rate=div(pos,len(y)),tp=tp,fp=fp,fn=pos-tp,tn=neg-fp,
           recall=div(tp,pos),fpr=div(fp,neg),precision=div(tp,tp+fp),false_alarm=div(fp,tp+fp))
    for key,limit in [('deep',1.),('severe',5.)]:
        idx=d>=limit
        m[key]=dict(n=int(idx.sum()),hit=int(alarm[idx].sum()),recall=div(alarm[idx].sum(),idx.sum()))
    if pos and neg:
        pre,rec,theta=precision_recall_curve(y,p)
        m.update(ap=float(average_precision_score(y,p)),pr_trapezoid=float(auc(rec,pre)))
        idx=np.argsort(-p,kind='stable')
        valid=np.r_[p[idx][1:]!=p[idx][:-1],True]
        fp_all=(~y[idx]).cumsum()
        tp_all=y[idx].cumsum()
        # This is an audit upper bound using labels, never a deployable threshold.
        m['oracle_recall_at_fpr']={str(r):float(tp_all[valid&(fp_all<=neg*r)].max(initial=0)/pos)
                                     for r in (.001,.002,.005,.01)}
        m['oracle_min_fpr_90']=float(fp_all[valid&(tp_all>=pos*.9)].min()/neg)
    else:
        m.update(ap=None,pr_trapezoid=None)
    return m


def masks(data):
    m=data['m']
    yield 'all',m>0
    yield 'outside',m>=.02
    yield 'outside_no_path', (m>=.02)&(data['past']==0)
    yield 'outside_retained',(m>=.02)&(data['past']>0)
    yield 'inside',(m>0)&(m<.02)
    yield 't2',(data['step']==2)&(m>0)
    yield 'later',(data['step']>=3)&(m>0)
    for name in ('seed','level','n'):
        for v in np.unique(data[name]):
            yield name+str(v),(m>0)&(data[name]==v)


def summarize(data,score,pred):
    result={}
    for name,idx in masks(data):
        if not idx.any():
            continue
        v=classification(data['y'][idx],data['d'][idx],score[idx],pred[idx])
        v['positive_graphs']=len(np.unique(data['key'][idx&data['y']]))
        result[name]=v
    # State metrics are conditional on strictly feasible current states.
    hit=data['y'].reshape(-1,15)&data['eligible'].reshape(-1,15)
    alarm=pred.reshape(-1,15)&data['eligible'].reshape(-1,15)
    danger=hit.any(1)
    first=hit.argmax(1)
    result['episodes']=dict(n=len(hit),safe=int((~danger).sum()),
        safe_warned=int(alarm[~danger].any(1).sum()),danger=int(danger.sum()),
        initial_recalled=int(alarm[np.arange(len(hit)),first][danger].sum()))
    return result


def passed(metrics):
    all_m=metrics['all']
    return (all_m['recall']>=.90 and metrics['outside']['recall']>=.90 and
            (all_m['deep']['recall'] or 0)>=.95 and all_m['fpr']<=FPR and
            (all_m['precision'] or 0)>=PPV and all_m['ap']>=.80)


def worker(job):
    name,s=job
    dim=COLS[name]
    train=(TRAIN['seed']==s)&TRAIN['eligible']
    cal=(CAL['seed']==s)&CAL['eligible']
    x=TRAIN['X'][train,:dim]
    y=TRAIN['y'][train]
    assert y.any() and not y.all()
    m=HistGradientBoostingClassifier(max_iter=100,learning_rate=.08,max_leaf_nodes=15,
        min_samples_leaf=20,l2_regularization=1.,early_stopping=False,random_state=0)
    m.fit(x,y)
    p=m.predict_proba(CAL['X'][cal,:dim])[:,1]
    threshold,secondary=choose(CAL['y'][cal],p)
    dest=MODELS/f'{name}{s}.pkl'
    dest.write_bytes(pickle.dumps(m,protocol=5))
    print('fit',name,s,len(y),int(y.sum()),flush=True)
    return dict(model=sha(dest),threshold=threshold,fpr_only=secondary)


def scores(data,name,stats):
    p=np.zeros(len(data['y']))
    a,b=np.zeros(len(p),bool),np.zeros(len(p),bool)
    for s in (0,1):
        rec=stats[name+str(s)]
        path=MODELS/f'{name}{s}.pkl'
        assert sha(path)==rec['model']
        model=pickle.loads(path.read_bytes())
        select=data['seed']==s
        p[select]=model.predict_proba(data['X'][select,:COLS[name]])[:,1]
        a[select]=p[select]>=rec['threshold']
        b[select]=p[select]>=rec['fpr_only']
    return p,a,b

def fit():
    global TRAIN,CAL
    TRAIN=load_data('train')
    CAL=load_data('cal')
    jobs=[(k,s) for k in COLS for s in (0,1)]
    MODELS.mkdir(exist_ok=True)
    assert not (ROOT/'calibration.json').exists()
    with get_context('fork').Pool(6) as pool:
        stats=dict(zip([k+str(s) for k,s in jobs],pool.map(worker,jobs)))
    records={}
    for k in COLS:
        p,a,b=scores(CAL,k,stats)
        v=summarize(CAL,p,a)
        secondary=summarize(CAL,p,b)
        assert all(v['seed'+str(s)]['fpr']<=FPR and
                   (v['seed'+str(s)]['precision'] is None or v['seed'+str(s)]['precision']>=PPV)
                   for s in (0,1))
        records[k]=dict(main=v,secondary=secondary,passed=passed(v))
    chosen=next((k for k in COLS if records[k]['passed']),None)
    shards_used={path.name:sha(path) for part in ('train','cal') for _,_,path in shards(part)}
    result=dict(seal=SEAL,gate=GATE,code=sha(Path(__file__)),sklearn=sklearn.__version__,
                models=stats,calibration=records,chosen=chosen,files=shards_used)
    write(ROOT/'calibration.json',result)
    print('CALIBRATED',chosen,sha(ROOT/'calibration.json'),flush=True)


def intervals(data,p,a):
    # Resample entire topologies, pairing all seeds, tasks and time steps.
    keys,ix=np.unique(data['key'],return_inverse=True)
    ix=ix.ravel()
    y=data['y']
    base=data['eligible']
    group=np.random.default_rng(112917).multinomial(len(keys),np.full(len(keys),1./len(keys)),2000)
    res={}
    for name,num,den in [
        ('recall',a,y&base),('deep',a,base&(data['d']>=1)),
        ('outside',a,(data['m']>=.02)&y),('fpr',a,base&~y),('precision',y,a&base)]:
        counts=group@np.bincount(ix[den],minlength=len(keys))
        hits=group@np.bincount(ix[den&num],minlength=len(keys))
        valid=counts>0
        res[name]=np.quantile(hits[valid]/counts[valid],[.025,.975]).tolist() if valid.any() else None
    return res


def validate():
    cal=ROOT/'calibration.json'
    record=json.loads(cal.read_text())
    assert sha(Path(__file__))==record['code'] and SEAL==record['seal']
    assert record['gate']==GATE and GATE['code']==sha(ROOT/'extract_action_risk.py')
    assert all(sha(ROOT/'features'/name)==value for name,value in record['files'].items())
    assert not (ROOT/(NAME+'.json')).exists()
    data=load_data('val')
    idx=data['eligible']
    records={}
    columns={k:data[k] for k in ('key','seed','level','n','step','m','past','d','eligible','y')}
    curves={}
    for k in COLS:
        p,a,b=scores(data,k,record['models'])
        v=summarize(data,p,a)
        secondary=summarize(data,p,b)
        pre,rec,thresholds=precision_recall_curve(data['y'][idx],p[idx])
        curves[k+'_recall']=rec
        curves[k+'_precision']=pre
        curves[k+'_threshold']=thresholds
        columns[k]=p
        columns[k+'_alarm']=a
        columns[k+'_fpr_only']=b
        enough=v['all']['positive_graphs']>=25 and v['all']['deep']['n']>=30
        stable=all(v['seed'+str(s)]['recall']>=.8 and v['seed'+str(s)]['fpr']<=.004 for s in (0,1))
        records[k]=dict(main=v,secondary=secondary,enough=enough,stable=stable,
                         passed=bool(enough and stable and passed(v)),ci95=intervals(data,p,a),
                         ci95_fpr_only=intervals(data,p,b))
    csv_path=ROOT/(NAME+'_scores.csv')
    with csv_path.open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(columns.keys())
        w.writerows(zip(*columns.values(),strict=True))
    pr_path=ROOT/(NAME+'_curves.npz')
    np.savez_compressed(pr_path,**curves)
    chosen=record['chosen']
    go=bool(chosen and records[chosen]['passed'])
    output=dict(calibration_lock=sha(cal),pre=record,files={p.name:sha(p) for _,_,p in shards('val')},
                n=len(idx),eligible=int(idx.sum()),validation=records,go=go,csv=sha(csv_path),pr=sha(pr_path))
    dest=ROOT/(NAME+'.json')
    write(dest,output)
    print('GATE',chosen,go,sha(dest),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='fit':
        fit()
    elif sys.argv[1]=='validate':
        validate()
