"""Paired, uninstrumented nominal inference timing, independent of diagnostic solves."""
from pathlib import Path
from statistics import median
from time import perf_counter
import torch

from evaluate_sec import ROOT, ARMS, LOCK, load_models, c, e, u, setup, digest, write_result


@torch.no_grad()
def benchmark():
    models = load_models()
    rows = []
    for i,(part,head,j) in enumerate(e.JOBS):
        if j!=0 or not part.startswith('normal'):
            continue
        old,g,x0,x,_ = c.inputs(i)['nominal']
        assert old is None and x.size(0)==8
        for seed in (0,1):
            warm = {}
            for t in range(5):
                for arm in (ARMS if (t+seed)%2 else ARMS[::-1]):
                    model = models[arm,seed]
                    assert model.monitor is None and model.observer is None
                    start = perf_counter()
                    y = u.t.steps(model,'path',old,g,x0,x)[0][-1]
                    dt = perf_counter()-start
                    if t==0:
                        warm[arm] = y
                    else:
                        assert torch.equal(y,warm[arm])
                        rows.append(dict(panel=i,split=part,head=head,seed=seed,arm=arm,
                            repeat=t,batch=len(x),ms=dt*1000))
    assert len(rows)==64
    ratios = []
    for a,b in zip(rows[::2],rows[1::2],strict=True):
        assert (a['panel'],a['seed'],a['repeat'])==(b['panel'],b['seed'],b['repeat'])
        ratios.append(a['ms']/b['ms'] if a['arm']=='sec' else b['ms']/a['ms'])
    stats = {arm:median(v['ms'] for v in rows if v['arm']==arm) for arm in ARMS}
    result = dict(code=digest(Path(__file__)),lock=digest(LOCK),rows=rows,median_ms=stats,median_ratio=median(ratios))
    write_result(ROOT/'timing.json',result)
    print('TIMED',stats,result['median_ratio'])


if __name__=='__main__':
    setup()
    benchmark()
