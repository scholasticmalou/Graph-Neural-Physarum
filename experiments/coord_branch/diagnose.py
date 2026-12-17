"""Post-lock identity and compensation analysis; no inference or parameter change."""
from collections import Counter
from pathlib import Path
import csv
import json
import numpy as np
from summarize import ROOT, ARMS, NAME, REPAIR, read, sha, save, paired, cases, TOL


def contrast(rows):
    if not rows:
        return dict(n=0)
    get = lambda k:np.array([r[k] for r in rows])
    pre,blocked,after = get('original'),get('before'),get('after')
    delta = after-blocked
    score = get('delta_score')
    share = get('delta_share')
    loss = (blocked < -TOL)&(pre>=-TOL)
    ratio = delta[loss]/(-blocked[loss]-TOL)
    return dict(n=len(rows),keys=len(set(v['key'] for v in rows)),
        score_up=int((score>1.e-9).sum()),score_down=int((score<-1.e-9).sum()),
        more=int((share>1.e-11).sum()),less=int((share<-1.e-11).sum()),
        up=int((delta>1.e-6).sum()),down=int((delta<-1.e-6).sum()),
        median_delta=float(np.median(delta)),mean_delta=float(delta.mean()),
        paired_delta=paired([(v['key'],v['after']-v['before']) for v in rows]),
        induced=int(loss.sum()),recover=int(((after>=-TOL)&loss).sum()),
        harm=int(((after<-TOL)&(blocked>=-TOL)).sum()),
        median_deficit=float(np.median(-blocked[loss]-TOL)) if len(ratio) else None,
        median_fraction=float(np.median(ratio)) if len(ratio) else None,
        total_fraction=float(delta[loss].sum()/(-blocked[loss]-TOL).sum()) if len(ratio) else None,
        max_fraction=float(ratio.max()) if len(ratio) else None)


def main():
    meta = read(ROOT/(NAME+'.json'))
    frozen = cases()
    dataset = read(ROOT/'evaluated.json')
    details = []
    guard = []
    loop = {k:[] for k in ('wide','tight','nominal')}
    shares = []
    drift = Counter()
    for i in range(100):
        path = ROOT/'eval'/f'{i}.json'
        assert sha(path)==dataset['files'][str(i)]
        h = read(path)
        for r in h['rows']:
            tag = r['task']
            seed = r['seed']
            path = ROOT/'eval'/r['file']
            assert sha(path)==r['sha']
            with np.load(path) as src:
                z = dict(src)
            # Check that the three closed-loop arms lost exactly the users in their own ledgers.
            starts = z['room'][0]
            np.testing.assert_allclose(starts,starts[:1].repeat(3,axis=0),rtol=0.,atol=1.e-8)
            good = (z['room']>=-TOL).all(3)
            loop[tag].append(good)
            y,prior = z['y'][:,0],z['prior'][:,0]
            base = np.minimum(y,prior)
            np.testing.assert_allclose(z['fixed'].sum(3),1.,atol=1e-9,rtol=0.)
            for k in (0,1):
                np.testing.assert_allclose(np.minimum(z['fixed'][:,k],y),base,atol=1.e-10,rtol=0.)
            flag = z['gate'][:,0]>0.
            diff = np.abs(z['fixed'][:,1]-z['fixed'][:,0]).sum(2)*.5
            if flag.any():
                shares.extend((diff[flag]/z['amount'][:,0][flag]).tolist())
            if tag=='nominal':
                assert not z['gate'].any()
                assert np.array_equal(z['next'],z['prior'])
                assert np.array_equal(z['fixed'],z['prior'][:,:1].repeat(2,axis=1))
                # Cross-arm drift is distinct from the exact identity in each batch slot.
                for k in (1,2):
                    for name in ('next','room','power'):
                        drift[name] = max(drift[name],float(abs(z[name][:,k]-z[name][:,0]).max()))
            for a in r['split']:
                if a['arm']!='coord':
                    continue
                t,j,k,u = a['t']-1,a['offset'],a['blocked'],a['user']
                old = float(z['coord_room'][t,j,u])
                value = float(z['fixed'][t,1,j,k]-base[t,j,k])
                details.append(dict(**a,key=h['keys'][j],seed=seed,task=tag,panel=i,original=old,
                                    original_share=value,induced=old>=-TOL and a['before'] < -TOL))
            if tag!='wide':
                continue
            for j in range(8):
                for t in range(15):
                    key = f'{i}:{seed}:{j}:{t+1}'
                    if key not in frozen:
                        continue
                    record = frozen[key]
                    row = dict(id=key,old=int(record['actual']),oracle=int(record['receive']))
                    if row['old'] or not row['oracle']:
                        continue
                    rec = z['fixed'][t,:,j]
                    active = z['x'][t,0,j]>0
                    inc = ((rec-base[t,j])/z['amount'][t,0,j])[:,active]
                    idx = int(record['profile_pipe'])
                    for k,a in enumerate(ARMS[1:]):
                        row[a+'_peak'] = float(inc[k,idx])
                        row[a+'_top'] = int(inc[k,idx]>=max(inc[k])-1.e-9)
                    row['pinned'] = record['floor_pinned']=='True'
                    row['shift'] = float(abs(inc[0]-inc[1]).sum()*.5)
                    guard.append(row)
    assert len(details)==5710 and len(guard)==224
    results = {}
    for tag,arrays in loop.items():
        ok = np.concatenate(arrays,axis=-1)
        assert ok.shape==(16,3,800)
        info = {}
        for i,arm in enumerate(ARMS):
            assert int(ok[-1,i].sum())==meta['metrics'][tag]['all'][arm]['ok']
            info[arm] = ok[:,i].sum(1).tolist()
        results[tag] = info
    subsets = dict(all=details,used=[v for v in details if v['original_share']>1.e-10],
        idle=[v for v in details if v['original_share']<=1.e-10],
        induces_loss=[v for v in details if v['induced']],
        decreases=[v for v in details if v['original']-v['before']>1.e-6])
    for s in (0,1):
        subsets[f'induced{s}'] = [v for v in details if v['induced'] and v['seed']==s]
    groups = {k:contrast(v) for k,v in subsets.items()}
    role = {}
    for label,rs in [('all',guard),('floor',[r for r in guard if r['pinned']]),
                     ('open',[r for r in guard if not r['pinned']])]:
        role[label] = dict(n=len(rs),median_shift=float(np.median([r['shift'] for r in rs])))
        for a in ARMS[1:]:
            role[label][a] = dict(top=sum(r[a+'_top'] for r in rs),
                zero=sum(r[a+'_peak']<1.e-9 for r in rs),
                median=float(np.median([r[a+'_peak'] for r in rs])))
    assert drift['next']<1.e-9 and max(drift.values())<1.e-7
    out = dict(loop=results,role=role,split=groups,nominal_drift=dict(drift),median_shift=float(np.median(shares)),
               compensation=save('SUBSTITUTE',details),location=save('RECIPIENT',guard),
               script=sha(Path(__file__)),summary=sha(ROOT/(NAME+'.json')))
    (ROOT/(NAME+'_DETAIL.json')).write_text(json.dumps(out,indent=1,allow_nan=False))
    print('VERIFIED',role,groups['induces_loss'],results['wide'])


if __name__=='__main__':
    main()
