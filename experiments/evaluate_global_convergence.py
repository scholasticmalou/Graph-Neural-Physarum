"""Fixed E24 against archived E12 on identical synthetic cases; no checkpoint selection."""
import json
from pathlib import Path
import sys

import torch
from train_global_service import model, u
from train_global_convergence import rate
from audit_condition_release import branch
import evaluate_condition as ev

a,e = u.a,u.e
REF = Path('e12/GENFP_GLOBAL_SERVICE_2026-12-12.json')
PROTOCOL = Path('experiments/GENFP_GLOBAL_CONVERGENCE_2026-12-12.md')
ARM = 'converged'


def reference():
    assert e.digest(REF)=='ca4e35983aad6f6b4dff0239b124fc40911378df7e9802a0b3fa2b1f81c70088'
    return e.read(REF)


def lock():
    old=reference()
    stamps=dict(old['weights'])
    manifests={}
    for s in (0,1):
        root=Path(f'out/global{s}')
        source=Path(f'prior/out/margin{s}/manifest.json')
        meta=e.read(root/'manifest.json')
        assert meta['arm']=='global' and meta['seed']==s and meta['source']==e.digest(source)
        assert meta['weights']==e.digest(root/'e24.pt')
        assert meta['history']==e.digest(root/'history.json')
        assert all(e.digest(Path(k))==v for k,v in meta['refs'].items())
        original=e.read(Path('e12')/root/'manifest.json')
        assert meta['refs']==original['refs'] and meta['initial']==original['initial']==stamps[f'margin{s}']
        def initial(path):
            return a.sha256_tensors(torch.load(path,weights_only=True))
        assert initial(root/'e0.pt')==initial(Path('e12')/root/'e0.pt')
        schedule=e.read(source)['history']*2
        history=e.read(root/'history.json')
        assert len(history)==24
        for ep,(row,ref) in enumerate(zip(history,schedule,strict=True),1):
            assert row['epoch']==ep and row['task']==ref['task']
            batches=[(i.tolist(),j.tolist(),k.tolist(),h) for i,j,k in u.plan(ref,'pair') for h in (0,1)]
            assert len(row['updates'])==len(batches)==16
            for j,(rec,ids) in enumerate(zip(row['updates'],batches,strict=True)):
                assert ids==(rec['strict'],rec['loose'],rec['normal'],rec['head'])
                assert rec['head_lr']==rate((ep-1)*16+j) and rec['body_lr']==.00025
                assert torch.tensor(rec['ratio']).shape==(15,8)
        stamps[ARM+str(s)]=a.sha256_tensors(model('global',s,24).state_dict())
        manifests[str(s)]=e.digest(root/'manifest.json')
    with Path('locked.json').open('x') as f:
        json.dump(dict(weights=stamps,protocol=e.digest(PROTOCOL),manifests=manifests,epoch=24,
                       training_band_pct=0,reference=e.digest(REF)),f)
    print('Verified training order, rates, references, E0 and E24 for both seeds')


@torch.no_grad()
def run(indices):
    ref=reference()
    lock=e.read(Path('locked.json'))
    assert lock['epoch']==24 and e.digest(PROTOCOL)==lock['protocol']
    hashes=lock['weights']
    models={ARM+str(s):model('global',s,24) for s in (0,1)}
    for i in indices:
        src=Path(f'e12/eval/{i}.json')
        assert ref['files'][str(i)]==e.digest(src)
        raw=e.read(src)
        split,h,j=e.JOBS[i%20]
        assert (raw['split'],raw['head'],raw['j'])==(split,h,j)
        folder=Path(ev.PANELS[i//20])
        assert raw['seal']==e.digest(folder/'seal.json') and raw['hashes']==ref['weights']
        assert all(hashes[k]==v for k,v in raw['hashes'].items())
        cases=e.inputs(split,h,j,True,folder=folder)
        detailed=60<=i<70
        if detailed:
            released=e.read(Path(f'e12/release/{i}.json'))
            assert released['source']==ref['files'][str(i)]
        for name,m in models.items():
            assert hashes[name]==a.sha256_tensors(m.state_dict())
            scored=ev.assess(m,cases,detailed)
            assert set(scored)==set(raw['outputs'])
            for task,rows in scored.items():
                raw['outputs'][task][name]=rows
            if detailed:
                released['rows'][name]={k:branch(m,b,scored[k]) for k,b in cases.items()}
            assert hashes[name]==a.sha256_tensors(m.state_dict())
        raw.update(hashes=hashes,reference=ref['files'][str(i)])
        dest=Path(f'eval/{i}.json')
        dest.write_text(json.dumps(raw,allow_nan=False))
        if detailed:
            released['source']=e.digest(dest)
            Path(f'release/{i}.json').write_text(json.dumps(released,allow_nan=False))
        print('scored',i,flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    a.enable_strict_determinism(0)
    if sys.argv[1]=='lock':
        lock()
    else:
        run(list(map(int,sys.argv[1:])))
