"""Same origin, same actual material amount, different directions. No new candidate generation."""
from itertools import combinations
import json
import numpy as np
import pandas as pd
import torch

from audit import ROOT, Domain, digest
from preview import water_sources, rebalance
from summarize import ARMS, DEST


def matched(m):
    z = m[(m.step==0)&m.can].copy()
    z['amount'] = z.move.round(11)
    out = []
    for (key,amount),g in z.groupby(['id','amount']):
        for (_,a),(_,b) in combinations(g.iterrows(),2):
            if a.ok==b.ok:
                continue
            if not a.ok:
                a,b = b,a
            row = dict(id=key,task=a.task,file=a.source,good=a.line,bad=b.line,amount=amount,
                       good_arm=a.arm,bad_arm=b.arm,joint=a.pct<-1.e-8,harm=b.new>0,
                       saving=a.power<b.power,base=a.power0,good_pct=a.pct,bad_pct=b.pct)
            for k in ARMS:
                # Strict service first, then power. A tie earns no win.
                score = lambda q: (q[k+'_gap'] if not q[k+'_ok'] else 0.,q[k+'_pw'])
                row[k+'_win'] = score(a)<score(b)
                row[k+'_both'] = a[k+'_ok'] and not b[k+'_ok']
                row[k+'_flip'] = not a[k+'_ok'] and b[k+'_ok']
            out.append(row)
    return pd.DataFrame(out)


def passivity(f):
    """Audit apparent negative local power with a constant-current residual per edge."""
    b = torch.load(ROOT/'frozen'/f.with_suffix('.pt').name,weights_only=True)
    D = Domain(b)
    z = dict(np.load(f))
    actual = z['step']>0
    i,t = z['i'][actual],z['step'][actual]
    x,y = b['path'][i,t-1],b['path'][i,t]
    rows = []
    for sl in torch.arange(len(i)).split(96):
        idx = torch.tensor(i[sl.numpy()])
        g = D.g.slice(idx)
        c = D.chart(g)
        old = D.state(idx,x[sl])
        q,h = old['q'],old['h']
        u,_,_,s = water_sources(g,c,x[sl],q,y[sl])
        B = D.B[idx,None].expand(-1,q.size(1),-1,-1)
        dp,dh,dq = rebalance(B,D.free[idx,None].expand_as(old['p']),s,u)
        pred = D.power(h+dh,q+dq)
        torch.testing.assert_close(pred,torch.tensor(z['sec_power'][actual][sl.numpy()]),rtol=1.e-8,atol=1.e-7)
        w = (h+dh)*(q+dq)*D.unit
        anti = (-w).clamp_min(0.).sum(2).mean(1)
        rev = (q*(q+dq)<0)|(h*(h+dh)<0)
        assert ((w < -1.e-8) & ~rev).sum()==0
        for j,k in enumerate(sl.tolist()):
            rows.append(dict(file=f.stem,line=k,task=b['task'],anti=float(anti[j]),
                             anti_pct=float(100*anti[j]/pred[j].abs().clamp_min(1.e-10)),
                             worst=float((-w[j]).clamp_min(0.).max()),pred=float(pred[j])))
    return pd.DataFrame(rows),D.clock


def memory(p):
    rows = []
    for (task,mode),g in p.groupby(['task','mode']):
        for width in [.005,.02]:
            z = g[(g.ctrl>=0)&((g.m-g.nm).abs()<=width)]
            rows.append(dict(task=task,mode=mode,caliper=width,records=len(g),covered=len(z),
                paths=z.id.nunique(),higher=int((z.mu>z.nmu).sum()),lower=int((z.mu<z.nmu).sum()),
                same=int((z.mu==z.nmu).sum()),worse_margin=int((z.m<z.nm).sum()),
                history_recovers=int(((z.m>=z.nm)&(z.mu>z.nmu)).sum()),
                history_reverses=int(((z.m<z.nm)&(z.mu<z.nmu)).sum())))
    return pd.DataFrame(rows)


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    meta = json.loads((DEST/'summary.json').read_text())
    assert all(digest(DEST/f)==h for f,h in meta['outputs'].items())
    m = pd.read_csv(DEST/'moves.csv.gz')
    eq = matched(m)
    eq.to_csv(DEST/'directions.csv',index=False)
    mem = memory(pd.read_csv(DEST/'history.csv'))
    mem.to_csv(DEST/'memory.csv',index=False)
    extra = [passivity(f) for f in sorted((ROOT/'moves').glob('*.npz'))
             if not f.name.startswith(('large','micro'))]
    pf = pd.concat([u for u,_ in extra],ignore_index=True)
    assert len(pf)==7200 and (pf.pred>0).all()
    z = pf.merge(m,left_on=['file','line'],right_on=['source','line'],validate='1:1')
    assert len(z)==len(pf)
    pf.to_csv(DEST/'passivity.csv',index=False)
    print(len(eq),len(mem),str(pf.anti_pct.quantile([.5,.95,.99,1.])))
    print('VERIFIED',len(pf))
    (DEST/'contrast.json').write_text(json.dumps(dict(code=digest(__file__),
        states=sum(a['states'] for _,a in extra),seconds=sum(a['full'] for _,a in extra),
        files={k:digest(DEST/k) for k in ('directions.csv','memory.csv','passivity.csv')}),indent=1))


if __name__=='__main__':
    main()
