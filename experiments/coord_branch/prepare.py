"""Feature cache from the same real steps for Point and Coord."""
from multiprocessing import get_context
from pathlib import Path
import torch

from frozen import ROOT, CACHE, NAME, TASKS, a, e, digest, write_result, setup, source, bank
import genfp_coord_branch as nnbranch

FEAT = ROOT/'features'
LOCK = ROOT/'frozen.json'


def identity():
    f = e.read(LOCK)
    assert f['code']==source()
    return {k.name:digest(k) for k in (Path(__file__),Path(nnbranch.__file__),LOCK)}


def flatten(raw,ids):
    return {k:v[ids].flatten(0,1) for k,v in raw.items()}


@torch.no_grad()
def prepare(job):
    s,h,task = job
    f = CACHE/f'{s}_{h}_{task}.pt'
    assert digest(f)==index['files'][f.name]['sha']
    raw = torch.load(f,weights_only=True)
    graph = graphs[h,task][1]
    batch = []
    for ids in torch.arange(64).split(8):
        g = graph.slice(ids.repeat_interleave(15))
        co = a.ADAPTER.coordinates(g)
        top = a.prepare_topology(g)
        rows = flatten(raw,ids)
        item = nnbranch.frozen_features(g,top,co,rows)
        item['ref_kw'] = rows['ref_kw']
        item['ref_room'] = rows['ref_room']
        assert all(torch.isfinite(v).all() for v in item.values())
        assert torch.equal(nnbranch.distribute(item,torch.zeros_like(item['orig'])),rows['z'])
        batch.append(item)
    pack = {k:torch.cat([v[k] for v in batch]).unflatten(0,(64,15)) for k in item}
    path = FEAT/f.name
    torch.save(pack,path)
    count = int((pack['gate']>0).sum())
    print(path.name,count,flush=True)
    return path.name,dict(active=count,sha=digest(path))


if __name__=='__main__':
    setup()
    FEAT.mkdir(exist_ok=True)
    graphs = bank()
    index = e.read(LOCK)
    mark = identity()
    jobs = [(s,h,k) for s in (0,1) for h in (0,1) for k in TASKS]
    with get_context('fork').Pool(6) as pool:
        manifest = dict(pool.map(prepare,jobs))
    write_result(ROOT/'features.json',dict(stamp=mark,files=manifest))
    print('FEATURES VERIFIED')
