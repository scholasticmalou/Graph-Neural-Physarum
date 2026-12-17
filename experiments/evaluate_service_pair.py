"""Seal training provenance and score the five predeclared synthetic panels."""
from multiprocessing import get_context
from pathlib import Path
import sys
import time

import torch

from audit_frozen_paths import PANELS, STAMP, policies, setup, write_result
from train_service_pair import ARMS, PROTOCOL, a, e, model, rate, u

TAGS = (*PANELS,'holdout')
BASE = ('w1','replay','path','margin','converged')
HOLD = Path('holdout')


def digest_weights(path):
    return a.sha256_tensors(torch.load(path,weights_only=True))


def verify_control(limit):
    for s in (0,1):
        for k in range(limit+1):
            ckpt = torch.load(f'out/control{s}/e{k}.pt',weights_only=True)
            old = {name:t for name,t in ckpt.items() if not name.startswith('service_paths.')}
            assert a.sha256_tensors(old)==digest_weights(f'ref/out/global{s}/e{k}.pt'),(s,k)
            assert all(not value.any() for name,value in ckpt.items() if name not in old)
    print('Control exactly matches E24 through epoch',limit)


def lock():
    verify_control(24)
    result = dict(epoch=24,train=e.digest(Path('train.sha256')),protocol=e.digest(PROTOCOL),
                  common=e.digest(Path('common/seal.json')),witness=e.digest(Path('physics/seal.json')),
                  panels={tag:e.digest(Path(tag)/'seal.json') for tag in TAGS},trials={},weights={})
    for s in (0,1):
        reference=e.read(Path(f'ref/out/global{s}/manifest.json'))
        schedule=e.read(Path(f'prior/out/margin{s}/manifest.json'))['history']*2
        initial=None
        for arm in ARMS:
            label=f'{arm}{s}'
            root=Path('out')/label
            start=digest_weights(root/'e0.pt')
            assert initial is None or initial==start
            initial=start
            meta=e.read(root/'manifest.json')
            info=e.read(root/'trial.json')
            assert info['seed']==s and info['arm']==arm and info['protocol']==result['protocol']
            assert info['witness']==result['witness'] and meta['seed']==s
            assert all(meta[key]==reference[key] for key in ('source','initial','refs'))
            assert meta['history']==e.digest(root/'history.json') and meta['weights']==e.digest(root/'e24.pt')
            for k,(rec,row) in enumerate(zip(e.read(root/'history.json'),schedule,strict=True)):
                assert rec['epoch']==k+1 and rec['task']==row['task']
                plan=[(i.tolist(),j.tolist(),q.tolist(),h) for i,j,q in u.plan(row,'pair') for h in (0,1)]
                assert len(plan)==16
                for j,(step,batch) in enumerate(zip(rec['updates'],plan,strict=True)):
                    assert batch==(step['strict'],step['loose'],step['normal'],step['head'])
                    assert step['head_lr']==rate(k*16+j) and step['body_lr']==.00025
            stats=info['activity']
            grad=torch.tensor([r['gradient'] for r in stats])
            output=torch.tensor([r['output'] for r in stats])
            assert grad.shape==(384,3) and output.shape==(384,30,2)
            assert grad.isfinite().all() and output.isfinite().all()
            enabled=ARMS.index(arm)
            assert (grad.amax(0)>0).tolist()==[j<enabled for j in range(3)]
            assert not output[0].any()
            assert (output.amax((0,1))>0).tolist()==[enabled>0,enabled>1]
            calls=info['calls']
            assert calls['nominal_calls']==(21+16)*384 and calls['other_calls']==35*192 and not calls['n1_calls']
            m=model(arm,s)
            norms=torch.cat([p.detach() for p in m.service_paths.parameters()],1).norm(dim=0)
            result['trials'][label]=dict(start=start,manifest=e.digest(root/'manifest.json'),
                trial=e.digest(root/'trial.json'),file=meta['weights'],seconds=info['seconds'],calls=calls,
                nonzero=(grad>0).sum(0).tolist(),max_output=output.amax((0,1)).tolist(),norm=norms.tolist())
            result['weights'][label]=a.sha256_tensors(m.state_dict())
    write_result(Path('locked.json'),result)
    print('Locked eight E24 weights, 3072 matched updates')


def load(arm,s,locked):
    m=model(arm,s)
    assert a.sha256_tensors(m.state_dict())==locked['weights'][arm+str(s)]
    return m.requires_grad_(False)


def rollout(m,cases):
    out={}
    for task,batch in cases.items():
        t0=time.perf_counter()
        def record(path,trace):
            nonlocal diss
            diss=torch.stack([v[1] for v in trace],1)
        diss=None
        rows=e.evaluate(m,'path',batch,None,trace_sink=record)
        for row,z in zip(rows,diss.tolist(),strict=True):
            row['diss_t']=z
            assert row['diss']==z[-1]
        out[task]=dict(seconds=time.perf_counter()-t0,rows=rows)
    return out


def inputs(i):
    split,h,j=e.JOBS[i%20]
    panel=Path(TAGS[i//20])
    cases=e.inputs(split,h,j,True,folder=panel)
    if i>=60 and 'wide' in cases:
        old,_,x0,x,_=cases['wide']
        cases['loose']=(old,old,x0,x,None)
    return cases


@torch.no_grad()
def baseline(i):
    dest=HOLD/f'ref{i}.json'
    if dest.exists():
        return
    cases=inputs(i)
    out={}
    for s in (0,1):
        for arm in BASE:
            name=arm+str(s)
            m=policies(s)[1] if arm=='converged' else u.c.base(arm,s)
            assert STAMP['weights'][name]==a.sha256_tensors(m.state_dict())
            out[name]=rollout(m,cases)
    write_result(dest,dict(shard=i,outputs=out,seal=e.digest(HOLD/'seal.json')))
    print('reference',i,flush=True)


@torch.no_grad()
def assess(i):
    dest=Path(f'eval/{i}.json')
    key=e.digest(Path('locked.json'))
    if dest.exists():
        assert e.read(dest)['lock']==key
        return
    lock=e.read(Path('locked.json'))
    tag=TAGS[i//20]
    assert lock['panels'][tag]==e.digest(Path(tag)/'seal.json')
    cases=inputs(i)
    split,h,j=e.JOBS[i%20]
    if i<80:
        ref=Path(f'ref/eval/{i}.json')
        assert STAMP['files'][str(i)]==e.digest(ref)
    else:
        ref=HOLD/f'ref{i}.json'
        assert e.read(HOLD/'reference.json')[str(i)]==e.digest(ref)
    saved=e.read(ref)
    assert saved['seal']==lock['panels'][tag]
    out={k:{} for k in cases}
    timings={}
    for s in (0,1):
        for arm in BASE:
            label=arm+str(s)
            for k in cases:
                out[k][label]=(saved['outputs'][k][label] if i<80 else saved['outputs'][label][k]['rows'])
        for arm in ARMS:
            label=arm+str(s)
            m=load(arm,s,lock)
            scored=rollout(m,cases)
            timings[label]={k:v['seconds'] for k,v in scored.items()}
            for k,v in scored.items():
                out[k][label]=v['rows']
                if arm=='control':
                    for row,old in zip(v['rows'],out[k][f'converged{s}'],strict=True):
                        for field in ('obj','diss','path','final','ok','first_service','clean'):
                            assert row[field]==old[field],(i,s,k,field)
            assert a.sha256_tensors(m.state_dict())==lock['weights'][label]
    write_result(dest,dict(shard=i,split=split,head=h,j=j,tag=tag,lock=key,ref=e.digest(ref),
                           seconds=timings,outputs=out))
    print('scored',i,flush=True)


if __name__=='__main__':
    setup()
    cmd=sys.argv[1]
    if cmd=='control':
        verify_control(int(sys.argv[2]))
    elif cmd=='reference':
        with get_context('fork').Pool(12) as pool:
            pool.map(baseline,range(80,100),chunksize=1)
        write_result(HOLD/'reference.json',{i:e.digest(HOLD/f'ref{i}.json') for i in range(80,100)})
    elif cmd=='lock':
        lock()
    elif cmd=='full':
        with get_context('fork').Pool(20) as pool:
            pool.map(assess,sorted(range(100),key=lambda i:i%20>=10),chunksize=1)
