"""Training-only fixed-weight checks. No validation, test or checkpoint selection."""
import json
import math
from pathlib import Path
import sys
from time import monotonic, sleep

import torch

from train_global_convergence import cost_loss
from train_global_service import model, u

a, e, t = u.a, u.e, u.t
EPOCHS = (0, 6, 11, 12, 18, 21, 22, 23, 24)
OUT = Path('audit')


def checkpoint(s, arm, ep):
    if arm=='converged':
        root=Path(f'out/global{s}')
        done=root/('manifest.json' if ep==24 else f'e{ep}.pt')
        start=monotonic()
        while not done.is_file():
            if monotonic()-start>2400:
                raise TimeoutError(done)
            sleep(5)
        m=model('global',s,ep)
        if not ep:
            assert a.sha256_tensors(m.state_dict())==a.sha256_tensors(torch.load(root/'e0.pt',weights_only=True))
    else:
        root=Path(f'e12/out/{arm}{s}')
        assert ep==12 and e.digest(root/'e12.pt')==e.read(root/'manifest.json')['weights']
        m=model(arm,s,0)
        m.load_state_dict(torch.load(root/'e12.pt',weights_only=True))
    return m


@torch.no_grad()
def audit(s, task):
    ids=torch.arange(64)
    if task=='nominal':
        graphs=u.c.normal('train')[1]
        batches=[t.nominal(graphs,ix) for ix in ids.split(8)]
    else:
        block=a.blocks('train')[1]
        batches=[]
        for ix in ids.split(8):
            b=a.case(block,ix,'tight' if task=='loose' else task)
            batches.append((b[0],b[0],*b[2:]) if task=='loose' else b)
    f=Path(f'cache/{s}_1.pt' if task=='loose' else f'previous/cache/{s}_1_{task}.pt')
    fixed=torch.load(f,weights_only=True)
    original=u.c.base('w1' if task in ('nominal','loose') else 'margin',s)
    assert fixed['model']==a.sha256_tensors(original.state_dict())
    ref=fixed['y']
    for arm,ep in [('pair',12),('global',12),*(('converged',k) for k in EPOCHS)]:
        m=checkpoint(s,arm,ep)
        def score(batch):
            if task=='loose':
                return u.run_pair(m,batch)[1]
            return u.c.result(m,batch)
        y=torch.cat([score(batch) for batch in batches])
        assert torch.isfinite(y).all() and y.shape==ref.shape and len(y)==64
        rec=dict(arm=arm,seed=s,epoch=ep,task=task,sha=a.sha256_tensors(m.state_dict()),
                 reference=e.digest(f),original_loss=float(u.c.excess(y,ref).mean()))
        if task in ('nominal','loose'):
            rec.update(zero_band_loss=float(cost_loss(y,ref).mean()),above_two=int((y>1.02*ref).sum()),
                       gap_pct=100*math.expm1(float((y/ref).log().mean())),ratios=(y/ref).tolist())
        else:
            valid=y.amax(-1)<=e.TOL
            rec.update(ok=int(valid[:,-1].sum()),ever=int(valid.any(-1).sum()),
                       relost=int((valid.any(-1)&~valid[:,-1]).sum()),area=float(y.amax(-1).sum(-1).mean()))
        (OUT/f'{arm}{s}_{ep}_{task}.json').write_text(json.dumps(rec,allow_nan=False))
        print(s,task,arm,ep,rec['original_loss'],rec.get('gap_pct'),rec.get('ok'),flush=True)


def summarize():
    dest={}
    for s in (0,1):
        for arm,ep in [('pair',12),('global',12),*(('converged',k) for k in EPOCHS)]:
            m=checkpoint(s,arm,ep)
            sha=a.sha256_tensors(m.state_dict())
            data={k:e.read(OUT/f'{arm}{s}_{ep}_{k}.json') for k in ('nominal','loose','tight','wide')}
            assert all(d['sha']==sha and d['epoch']==ep and d['seed']==s and d['arm']==arm for d in data.values())
            dest[f'{arm}{s}/{ep}']=data
    Path('fixed_train.json').write_text(json.dumps(dest,allow_nan=False))


if __name__=='__main__':
    torch.set_num_threads(1)
    a.enable_strict_determinism(0)
    if sys.argv[1]=='summary':
        summarize()
    else:
        audit(int(sys.argv[1]),sys.argv[2])
