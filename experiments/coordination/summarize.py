"""Matched-state service, path reach, bounded readout, and service history tests."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from audit import Domain, ROOT, digest
from src.box_softmax import box_softmax

ARMS = ('local','mix','drop','sec')
DEST = ROOT/'report'
CALIPER = .02


def verify_actions(f,z):
    """Infer the minimum required logit span, then exercise production box_softmax."""
    out = np.full(len(z['step']),np.nan)
    if str(z['domain'])=='large':
        return out
    b = torch.load(ROOT/'frozen'/f.with_suffix('.pt').name,weights_only=True)
    D = Domain(b)
    i,t = z['i'],z['step']
    row = np.where(t==0)[0]
    actual = t>0
    path = b['path']
    ii = torch.from_numpy(i)
    x = path[ii,torch.tensor(t-1)]
    y = path[ii,torch.tensor(t)].clone()
    for j in np.unique(i[row]):
        prev = np.where(actual & (i==j) & (z['r'].min(1)>=-z['tol']))[0]
        last = t[prev[-1]] if len(prev) else 0
        for a in np.unique(z['arm'][row[i[row]==j]]):
            k = row[(i[row]==j)&(z['arm'][row]==a)]
            aim = path[j,last] if a=='last_good' else b['alt'][a][j]
            v = aim-path[j,-1]
            ratio = torch.tensor(z['move'][k])/(.5*v.abs().sum())
            y[k] = path[j,-1]+ratio[:,None]*v
    torch.testing.assert_close((x-y).abs().sum(1)*.5,torch.tensor(z['move']),atol=1.e-11,rtol=0)
    c = D.chart(D.g.slice(ii))
    xlog = x.masked_fill(~c.edge_mask,1.).log()
    ratio = y.masked_fill(~c.edge_mask,1.).log()-xlog
    lo,hi = ratio.amin(1),ratio.amax(1)
    out[:] = (hi-lo).numpy()
    assert np.max(out[actual])<=6+1.e-9
    a = ratio-(lo+hi)[:,None]*.5
    m = hi-lo<=6+1.e-10
    assert (a[m].abs()<=3.+1.e-9).all()
    torch.testing.assert_close(box_softmax(xlog+a,c),y,atol=1.e-10,rtol=0)
    return out


def countermemory(z,j,ids,key,task,tol,objects,pairs,hist):
    # Independently build histories using only observed service before decision t.
    target = z['target'][j]
    r = np.vstack([z['r0'][ids[0]],z['r'][ids]])[:,target]
    bad = r < -tol
    m = r/z['scale'][j,target]
    peak = np.maximum(0,.02-m)
    stimulus = peak/np.hypot(peak,.02)
    mu = np.zeros_like(m)
    for t in range(15):
        mu[t+1] = np.maximum(.9*mu[t]-m[t]/.02,0.)
    cross = ~bad[:-1] & bad[1:]
    recover = bad[:-1] & ~bad[1:]
    switch = cross.sum(0)
    served = ~bad.any(1)
    active = np.flatnonzero(served)
    first = int(active[0]) if active.size else -1
    ix = np.flatnonzero(target)
    for k in np.where(bad[-1])[0]:
        if bad[:,k].all():
            kind = 'never'
        elif switch[k]>=2:
            kind = 'repeated'
        elif bad[0,k]:
            kind = 'recovered_loss'
        else:
            kind = 'first_loss'
        objects.append(dict(id=key,task=task,obj=ix[k],kind=kind,first=np.argmax(bad[:,k]),
            last_onset=15-np.argmax(~bad[::-1,k])+1 if not bad[:,k].all() else 0,
            flips=switch[k],gap=-r[-1,k],prior14=mu[14,k],at14=m[14,k],at0=m[0,k]))
    hist.append(dict(id=key,task=task,first=first,last=bool(served[-1]),initial=bool(served[0]),
        best=float(np.min(z['power'][ids][served[1:]])) if served[1:].any() else np.nan,
        relost=bool((served[:-1]&~served[1:]).any()),unserved15=int(bad[-1].sum()),
        never=int(bad.all(0).sum()),late=int((bad[-1]&~bad[:11].any(0)).sum()),
        no_history=int((bad[-1]&(mu[14]==0)).sum()),loss15=int(cross[-1].sum()),
        initial_gap=max(0.,-r[0].min()),final_gap=max(0.,-r[-1].min()),
        first_power=float(z['power0'][ids[0]]),last_power=float(z['power'][ids[-1]])))
    for t in range(15):
        sid = ids[t]
        # Is the deficit history of this object different from a control object with
        # the same current service class and similar margin in the same graph-step?
        for mode,pos,control in [('loss',cross[t],~bad[t]&~bad[t+1]),
                                 ('remain',bad[t]&bad[t+1],recover[t])]:
            controls = np.where(control)[0]
            for k in np.where(pos)[0]:
                w = np.abs(m[t,controls]-m[t,k])
                c = controls[w.argmin()] if w.size and w.min()<=CALIPER else None
                row = dict(id=key,task=task,obj=ix[k],t=t,mode=mode,m=m[t,k],after=m[t+1,k],
                    d=stimulus[t,k],mu=mu[t,k],past=bad[:t,k].any(),first=not bad[:t+1,k].any(),
                    survive=bad[-1,k],ctrl=-1 if c is None else ix[c],
                    nm=np.nan if c is None else m[t,c],nmu=np.nan if c is None else mu[t,c],
                    nd=np.nan if c is None else stimulus[t,c])
                for a in ARMS:
                    row[a] = z[a+'_r'][sid,ix[k]]
                    row[a+'_hit'] = bool(row[a]<-tol)
                pairs.append(row)
    if 'onset' in z:
        assert np.array_equal((switch>0)&bad[-1],z['onset'][ids][:,target].any(0))
    return dict(mu=mu[:-1],warn=m[:-1]<.02,first=bad.cumsum(0)[:-1]==0,too_high=stimulus[:-1]>.99)


def frames(f,objects,pairs,hist):
    z = dict(np.load(f))
    i,t,tol = z['i'],z['step'],float(z['tol'])
    v = z['target'][i]
    before,bad = z['r0']<-tol,z['r']<-tol
    assert not (bad & ~v).any()
    domain,task,tag = [str(z[k]) for k in ('domain','task','tag')]
    keys = [f'{task}:{tag}:{k}:h{z["h"]}:s{z["seed"]}' for k in z['keys']]
    span = verify_actions(f,z)
    res = dict(id=np.array(keys)[i],domain=domain,task=task,tag=tag,head=int(z['h']),
               seed=int(z['seed']),key=z['keys'][i],source=f.stem,line=np.arange(len(i)),
               span=span,can=span<=6+1.e-10,ok0=~before.any(1),ok=~bad.any(1),
               gap=np.maximum(0,-z['r'].min(1)),gap0=np.maximum(0,-z['r0'].min(1)),
               served=(v & ~before).sum(1),need=before.sum(1),new=(bad & ~before).sum(1),
               saved=(~bad & before).sum(1),pct=100*(z['power']/z['power0']-1))
    for k in ('arm','step','power','power0','move','change','reverse','zero_ratio','remote'):
        if k in z:
            res[k] = z[k]
    if domain=='micro':
        b = torch.load(ROOT/'frozen'/f.with_suffix('.pt').name,weights_only=True)
        qmin = b['graph']['q_min_capillary'].numpy()[i]
        for name in ('r0','r'):
            res['flow_'+name] = ((qmin+z[name])*v).sum(1)
    for a in ARMS:
        p = a+'_'
        r = z[p+'r']
        est = r < -tol
        res[p+'gap'] = np.maximum(0,-r.min(1))
        res[p+'ok'] = ~est.any(1)
        res[p+'mae'] = (abs(r-z['r'])*v).sum(1)/v.sum(1)
        res[p+'hit_loss'] = (bad & est & ~before).sum(1)
        res[p+'false_loss'] = (~bad & est & ~before).sum(1)
        res[p+'hit_save'] = (~bad & ~est & before).sum(1)
        res[p+'false_save'] = (bad & ~est & before).sum(1)
        res[p+'pw'] = z[p+'power']
        res[p+'ape'] = abs(z[p+'power']/z['power']-1)*100
        res[p+'dir'] = np.sign(z[p+'power']-z['power0'])==np.sign(z['power']-z['power0'])
        for k in ('mass','err','peak','neg','hit','extra'):
            if p+k in z:
                res[p+k] = z[p+k]
        if 'onset' in z:
            res[p+'onset'] = (z['onset'] & est).sum(1)
    for name in ('mem','warn','both','mem_false','warn_false','both_false','sat','past0'):
        res[name] = np.zeros(len(t),dtype=int)
    for j,key in enumerate(keys):
        ids = np.where((i==j)&(t>0))[0]
        assert np.array_equal(t[ids],np.arange(1,16))
        h = countermemory(z,j,ids,key,task,tol,objects,pairs,hist)
        idx = np.ix_(ids,z['target'][j])
        safe = ~before[idx]
        for name,flag in [('mem',h['mu']>0),('warn',h['warn']),('both',(h['mu']>0)|h['warn'])]:
            res[name][ids] = (flag&safe&bad[idx]).sum(1)
            res[name+'_false'][ids] = (flag&safe&~bad[idx]).sum(1)
        res['sat'][ids] = (h['too_high'] & ~safe).sum(1)
        res['past0'][ids] = (safe & h['first'] & bad[idx]).sum(1)
    return pd.DataFrame(res)


def opportunities(df):
    rows = []
    for key,pool in df[(df.step==0)].groupby('id'):
        for budget in [.001,.005,.01,.02,.05,.1,.25,1.]:
            z = pool[pool.can & (pool.move<=budget+1.e-10)]
            good = z[z.ok]
            item = pool.iloc[0]
            base = dict(id=key,task=item.task,key=item.key,seed=item.seed,head=item['head'],
                        tag=item.tag,budget=budget,choices=len(z),base=item.power0,
                        ok=len(good)>0,joint=bool((good.pct<-1.e-8).any()))
            if len(good):
                best = good.loc[good.power.idxmin()]
                base.update(cost=best.pct,amount=best.move,source=best.arm,span=best.span,
                            row=int(best.line),file=best.source,minmove=good.move.min())
                if item.domain=='micro':
                    base['flow_change'] = 100*(best.flow_r/best.flow_r0-1)
            # Same proposal library for each preview: abstain if none looks fully served.
            for a in ARMS:
                r = z[z[a+'_ok']]
                base[a+'_choose'] = len(r)>0
                if len(r):
                    choice = r.loc[r[a+'_pw'].idxmin()]
                    base[a+'_ok'] = choice.ok
                    base[a+'_pct'] = choice.pct
                    base[a+'_joint'] = choice.ok and choice.pct<-1.e-8
                    base[a+'_new'] = choice.new
                    base[a+'_source'] = choice.arm
            rows.append(base)
    return pd.DataFrame(rows)


def performance(df):
    rows = []
    for group in ('water','micro','large','tight','wide','nominal','event','ood_42','id_24','equal_pressure_24'):
        z = df[(df.domain==group)|(df.task==group)]
        for source,d in [('actual',z[z.step>0]),('chords',z[(z.step==0)&z.can]),
                         ('small_chords',z[(z.step==0)&z.can&(z.move<=.01+1.e-10)])]:
            if not len(d):
                continue
            for a in ARMS:
                p = a+'_'
                good = d[p+'ok']
                sign = d[abs(d.pct)>.1]
                r = dict(group=group,sample=source,arm=a,n=len(d),loss=d.new.sum(),
                    caught=d[p+'hit_loss'].sum(),false=d[p+'false_loss'].sum(),safe=d.served.sum(),
                    save=d.saved.sum(),right=d[p+'hit_save'].sum(),over=d[p+'false_save'].sum(),
                    ok=d.ok.sum(),false_safe=(~d.ok & good).sum(),false_alarm=(d.ok & ~good).sum(),
                    mae=d[p+'mae'].mean(),power50=d[p+'ape'].median(),power95=d[p+'ape'].quantile(.95),
                    power_max=d[p+'ape'].max(),sign=len(sign),sign_hit=sign[p+'dir'].sum(),
                    rel_flow_L1=d[p+'err'].sum()/d.change.sum(),mass_max=d[p+'mass'].max(),
                    neg_moves=(d[p+'neg']>0).sum(),peak_max=d[p+'peak'].max())
                if group=='large':
                    r['onset']=int(d[p+'onset'].sum())
                if group in ('water','large','tight','wide') and a!='local':
                    r.update(remote=d.remote.sum(),seen=d[p+'hit'].sum(),
                             extra_during_loss=d.loc[d.new>0,p+'extra'].sum())
                rows.append(r)
    return pd.DataFrame(rows)


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    DEST.mkdir(exist_ok=True)
    objs,pairs,hist,data = [],[],[],[]
    clocks = {}
    checks = {}
    for manifest in sorted((ROOT/'moves').glob('*.json')):
        meta = json.loads(manifest.read_text())
        assert meta['analysis']==digest(ROOT/'audit.py') and meta['physics']==digest(ROOT/'preview.py')
        for row in meta['runs']:
            file = manifest.parent/row['file']
            assert digest(file)==row['sha']
            data.append(frames(file,objs,pairs,hist))
            domain = data[-1].domain.iloc[0]
            clocks.setdefault(domain,Counter()).update(row['clock'])
        checks[manifest.name] = digest(manifest)
    df = pd.concat(data,ignore_index=True)
    paths = pd.DataFrame(hist)
    assert len(paths)==paths.id.nunique()==830 and len(df[df.step>0])==15*len(paths)
    assert (df.groupby('domain').step.apply(lambda x:int((x>0).sum())).to_dict()
            ==dict(water=7200,micro=4290,large=960))
    for k,d in [('paths',paths),('terminal',pd.DataFrame(objs)),('history',pd.DataFrame(pairs)),
                ('radii',opportunities(df)),('performance',performance(df))]:
        d.to_csv(DEST/(k+'.csv'),index=False)
    df.to_csv(DEST/'moves.csv.gz',index=False,compression='gzip')
    (DEST/'summary.json').write_text(json.dumps(dict(script=digest(__file__),n=len(df),clocks=clocks,
        sources=checks,outputs={f.name:digest(f) for f in DEST.glob('*.csv*')}),indent=1))
    print('VERIFIED',len(paths),len(df),len(objs),len(pairs))


if __name__=='__main__':
    main()
