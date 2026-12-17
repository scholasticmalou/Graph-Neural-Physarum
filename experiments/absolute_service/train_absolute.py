"""P0: reuse the sealed Sec experiment with the sole pressure term replaced."""
from pathlib import Path
from types import SimpleNamespace
import sys

import torch

ROOT = Path(__file__).resolve().parent
NAME = 'GENFP_ABSOLUTE_SERVICE_P0_2026-12-14'
OLD = Path('/mnt/data01/Zhangxuheng/bioai_sec_ppr_20261214_AjBIfT')
sys.path.insert(0,str(OLD))

from train_sec import (trial, setup, e, a, u, make, params, digest, write_result, ARMS,
                       track_gga_calls)
from train_global_convergence import cost_loss

TOL = e.TOL
assert TOL == 1.e-4
assert digest(OLD/'sealed.json')=='a0686323e80c9b9d8e649a077ad2cca7a425ea6ac7ed299561adfd5f7d24d7e5'
OLD_LOCK = e.read(OLD/'sealed.json')
assert trial.check()==OLD_LOCK['gate']


def service(d):
    """One cost per graph-step. The positive part starts exactly at the scoring tolerance."""
    assert d.ndim==3 and d.shape[1]==15
    return ((d.amax(-1)-TOL).relu()/(.25+TOL)).log1p()


def terms(model,batch,ref,loose,cross,*,cost_loss):
    assert not cross and len(ref)==len(loose)
    heads,obj,_ = u.run_pair(model,batch)
    n = len(loose)
    gap = u.gaps(batch[1].slice(slice(0,n)),heads[:n])
    return torch.stack([service(gap).mean(),cost_loss(obj[n:],loose).mean()])


def sources():
    files = [Path(__file__),ROOT/(NAME+'.md'),OLD/'sealed.json']
    for key,record in OLD_LOCK['runs'].items():
        folder = OLD/key
        assert digest(folder/'history.json')==record['history']
        assert digest(folder/'e12.pt')==record['weights']
        files.append(folder/'history.json')
    hashes = {p:digest(Path(p)) for p in OLD_LOCK['gate']['hashes']}
    assert hashes==OLD_LOCK['gate']['hashes']
    return {**hashes,**{str(p):digest(p) for p in files}}


# Isolate the wrapper in this process. The archived trial owns the optimizer,
# trajectory, replay cache validation, epoch ledger, checkpointing and pair lock.
trial.ROOT,trial.NAME,trial.sources = ROOT,NAME,sources
trial.u = SimpleNamespace(terms=terms, twins=u.twins, c=u.c, t=u.t)


def gate(device):
    a.enable_strict_determinism(31)
    tiny = torch.tensor([0.,TOL*.5,TOL,TOL+1.e-10,.01,.20],device=device,dtype=torch.double)
    d0 = torch.stack([tiny,torch.zeros_like(tiny)],1)[:,None].repeat(1,15,1).requires_grad_(True)
    new,old = service(d0),u.c.excess(d0,torch.full_like(d0,.6))
    assert not old.any() and torch.equal(new==0,d0.amax(2)<=TOL)
    grad, = torch.autograd.grad(new[:,0].sum(),d0)
    assert torch.isfinite(grad).all() and not grad[:3].any() and (grad[3:,0,0]>0).all()
    with torch.no_grad():
        fd = (service(d0+1.e-7)-service(d0-1.e-7))/(2.e-7)
        torch.testing.assert_close(grad[-2:,0,0],fd[-2:,0],rtol=1.e-7,atol=1.e-8)

    init = [params(make('plain',s,device)) for s in (0,1)]
    assert init==OLD_LOCK['gate']['seed_hashes']
    assert init==[params(make('sec',s,device)) for s in (0,1)]
    notes = []
    for k,task in enumerate(('tight','wide')):
        ids = torch.arange(2)
        h = 1
        batch = u.twins(a.blocks('train')[h],ids,ids,task,device)
        r,loose = [torch.load(trial.cache(0,h,name),weights_only=True)['y'][ids].to(device)
                   for name in (task,'loose')]
        for mode in ARMS:
            m = make(mode,0,device).train()
            # The old and new formulas act on the exact same material path.
            with torch.no_grad():
                old_terms = u.terms(m,batch,r,loose,False,cost_loss=cost_loss)
                blind = terms(m,batch,torch.full_like(r,100.),loose,False,cost_loss=cost_loss)
            opt = torch.optim.AdamW([dict(params=m.body.parameters()),dict(params=m.head.parameters())],
                                    lr=a.LR,weight_decay=a.WEIGHT_DECAY)
            opt.param_groups[1]['lr'] = .0025
            with track_gga_calls() as count:
                val = trial.u.terms(m,batch,r,loose,False,cost_loss=cost_loss)
                assert torch.equal(val[1],old_terms[1]) and torch.equal(val,blind)
                val.sum().backward()
            assert (count.nominal_calls,count.other_calls,count.n1_calls)==(21,20,0)
            gn = torch.nn.utils.clip_grad_norm_(m.parameters(),a.GRAD_CLIP,error_if_nonfinite=True)
            opt.step()
            notes.append(dict(task=task,mode=mode,old=old_terms.tolist(),new=val.detach().tolist(),
                           norm=float(gn),calls=count.to_dict()))
            if gn>0:
                assert params(m)!=init[0]
        assert notes[-1]['new']==notes[-2]['new']
    assert any(v['norm']>0 and v['old'][0]!=v['new'][0] for v in notes)
    data = dict(verified=True,device=device,seed_hashes=init,hashes=sources(),checks=notes,
                boundary=tiny.tolist(),absolute=new[:,0].detach().tolist(),derivative=grad[:,0,0].tolist())
    write_result(ROOT/f'gate_{device}.json',data)
    print('PASS',device,[(v['task'],v['mode'],v['old'],v['new']) for v in notes])


def lock():
    for seed in (0,1):
        for mode in ARMS:
            label = mode+str(seed)
            before = OLD_LOCK['runs'][label]
            after = e.read(ROOT/label/'done.json')
            assert before['initial']==after['initial']
            assert all(before['calls'][k]==v for k,v in after['calls'].items() if 'iters' not in k)
            old_log = e.read(OLD/label/'history.json')
            new_log = e.read(ROOT/label/'history.json')
            assert old_log[0]['loss'][1:]==new_log[0]['loss'][1:]
            assert len(old_log)==len(new_log)==192
            for x,y in zip(old_log,new_log,strict=True):
                assert all(x[k]==y[k] for k in ('step','task','ids','nom','head','rate'))
                assert all(torch.isfinite(torch.tensor(y['loss'])))
    trial.lock()


if __name__=='__main__':
    setup()
    cmd = sys.argv[1]
    if cmd=='gate':
        gate(sys.argv[2])
    elif cmd=='train':
        trial.train(sys.argv[2],int(sys.argv[3]))
    elif cmd=='lock':
        lock()
    else:
        raise ValueError(cmd)
