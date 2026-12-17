"""Fixed E12 P0 evaluation. Reuse only the synthetic rollout and scorer from the sealed pair."""
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch

from train_absolute import (ROOT, OLD, ARMS, a, e, u, setup, trial, params,
                            make, digest, write_result, service, TOL, track_gga_calls)
from train_sec import c
import evaluate_sec as prior
from run_genfp_water_w1_independent import topology_keys

EVAL = ROOT/'eval'
TRAIN = ROOT/'training_audit'
ARCHIVE = OLD/'evaluated.json'
assert digest(ARCHIVE)=='73dc31c8bd5969e426862d7ac1a98b2bb6e80c70e0aef1ca03453300847597f9'
INDEX = e.read(ARCHIVE)
assert INDEX['stamp']['seal']==digest(OLD/'sealed.json')


def load(key,folder):
    meta = e.read(folder/'sealed.json')['runs'][key]
    path = folder/key/'e12.pt'
    assert digest(path)==meta['weights']
    model = make(key[:-1],int(key[-1]))
    model.load_state_dict(torch.load(path,weights_only=True))
    assert params(model)==meta['state']
    return model.requires_grad_(False).eval()


def identity():
    return dict(script=digest(Path(__file__)),model=digest(ROOT/'train_absolute.py'),
                evaluation=digest(Path(prior.__file__)),control=digest(ARCHIVE))


@torch.no_grad()
def training_case(job):
    regime,key,h,task = job
    dest = TRAIN/f'{regime}_{key}_{h}_{task}.json'
    m = models[regime,key]
    s = int(key[-1])
    fingerprint = dict(**identity(),weights=params(m),split=digest(Path('train.pt')))
    if dest.exists():
        assert e.read(dest)['source']==fingerprint
        return
    block = a.blocks('train')[h]
    ref_data = torch.load(trial.cache(s,h,task),weights_only=True)
    assert ref_data['model']==trial.STAMP['weights']['margin'+str(s)]
    reference = ref_data['y']
    records = []
    with track_gga_calls() as count:
        for ids in torch.arange(64).split(8):
            # Same paired forward path as training, including the loose half.
            batch = u.twins(block,ids,ids,task)
            head,_,_ = u.run_pair(m,batch)
            g = batch[1].slice(slice(0,len(ids)))
            defic = u.gaps(g,head[:len(ids)])
            gap = defic.amax(-1)
            rel = u.c.excess(defic,reference[ids])
            absolute = service(defic)
            assert torch.equal(absolute==0,gap<=TOL)
            assert not ((rel>0)&(absolute==0)).any()
            for j,topology in enumerate(topology_keys(g)):
                good = gap[j]<=TOL
                first = int(good.nonzero()[0,0])+1 if good.any() else None
                last = int(good.nonzero()[-1,0])+1 if good.any() else None
                worst = int(defic[j,-1].argmax())
                records.append(dict(index=int(ids[j]),key=topology,first=first,last=last,ok=bool(good[-1]),
                    relapse=bool(good.any() and not good[-1]),gap=gap[j].tolist(),
                    old_loss=rel[j].tolist(),abs_loss=absolute[j].tolist(),
                    ref_final=float(reference[ids[j],-1,worst])))
    assert len(records)==len({k['key'] for k in records})==64
    assert (count.nominal_calls,count.other_calls,count.n1_calls)==(168,160*h,0)
    write_result(dest,dict(source=fingerprint,task=task,method=key,regime=regime,head=h,
                           rows=records,calls=count.to_dict()))
    print(dest.name,sum(v['ok'] for v in records),sum(v['relapse'] for v in records),flush=True)


def panel(i):
    path = EVAL/f'{i}.json'
    if path.exists():
        entry = e.read(path)
        assert entry['stamp']==stamp and all(digest(EVAL/r['file'])==r['sha'] for r in entry['rows'])
        return
    frozen = OLD/'eval'/path.name
    assert digest(frozen)==INDEX['files'][str(i)]
    original = e.read(frozen)
    assert original['stamp']==INDEX['stamp']
    src = Path('prev/eval')/path.name
    assert original['source']==digest(src)==c.INDEX['delivery']['files'][str(i)]
    data = c.inputs(i)
    rows = []
    for r in original['rows']:
        task,k,s = r['task'],r['arm'],r['seed']
        assert task in ('wide','tight','nominal') and k in ARMS
        batch = data[task]
        assert list(topology_keys(batch[1]))==original['keys']
        f = OLD/'eval'/r['file']
        assert digest(f)==r['sha']
        m = models['abs',k+str(s)]
        result,clock = prior.run(m,batch,validate=i in (0,10))
        assert params(m)==stamp['states'][k+str(s)]
        with np.load(f) as archive:
            for field in ['target','start_room','start_kw']:
                assert np.array_equal(archive[field],result[field]),field
            assert np.array_equal(result['x'][0],archive['x'][0])
        for name,value in r['clock']['calls'].items():
            if 'iters' not in name:
                assert clock['calls'][name]==value
        # Keep the raw proposal, true trajectory, and (Sec only) pre-action preview.
        keep = ('x','base','actual','target','start_room','start_kw','actual_room','actual_kw',
                'base_room','base_kw','final_obj','pred_room','pred_kw')
        dest = EVAL/r['file']
        np.savez_compressed(dest,**{k:result[k] for k in keep if k in result})
        rows.append(dict(task=task,arm=k,seed=s,file=dest.name,sha=digest(dest),
                         reference=r['sha'],w1=r['w1'],clock=clock))
    write_result(path,dict(stamp=stamp,i=i,tag=original['tag'],split=original['split'],
                 head=original['head'],keys=original['keys'],source=digest(frozen),rows=rows))
    print('SCORED',i,len(rows),flush=True)


def evaluate(mode,workers):
    global models,stamp
    setup()
    trial.check()
    models = {}
    if mode=='relative':
        folder = OLD
        which = 'rel'
    elif mode=='absolute':
        assert e.read(ROOT/'sealed.json')['gate']==trial.check()
        folder = ROOT
        which = 'abs'
    else:
        raise ValueError(mode)
    for k in ARMS:
        for s in (0,1):
            models[which,k+str(s)] = load(k+str(s),folder)
    stamp = dict(**identity(),seal=digest(folder/'sealed.json'),
                 states={k:params(v) for (_,k),v in models.items()})
    TRAIN.mkdir(exist_ok=True)
    jobs = [(regime,key,h,t) for regime,key in models for h in (0,1) for t in ('tight','wide')]
    with get_context('fork').Pool(workers) as pool:
        pool.map(training_case,jobs,chunksize=1)
        if mode=='absolute':
            EVAL.mkdir(exist_ok=True)
            pool.map(panel,range(100),chunksize=1)
    files = {f.name:digest(f) for f in TRAIN.glob(which+'_*.json')}
    assert len(files)==16
    write_result(ROOT/f'{mode}_audit.json',dict(stamp=stamp,files=files))
    if mode=='absolute':
        write_result(ROOT/'evaluated.json',dict(stamp=stamp,files={str(i):digest(EVAL/f'{i}.json') for i in range(100)}))
    print('VERIFIED',which,flush=True)


if __name__=='__main__':
    evaluate(sys.argv[1],int(sys.argv[2]))
