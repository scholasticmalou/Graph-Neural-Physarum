"""Replay archived synthetic decisions only; store inputs and prior alternatives by case ID."""
from pathlib import Path
import hashlib
import json
import sys
import time
import torch

ROOT = Path(__file__).resolve().parent


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def water(tag, seed):
    import formal_water_score as f
    f.enable_strict_determinism(3+100*seed)
    net, weights = f.lock('plain', seed)
    panel = Path('test/seal.json')
    assert digest(panel) == f.PANEL
    keys = f.t.read(panel)[tag]['keys']
    provenance = dict(panel=f.PANEL, weights=weights)
    archive = {}
    for name in ['plain0','plain1','fs0','fs1','pi0','pi1']:
        prefix = Path('eval') / (name+'_'+tag)
        rows = f.t.read(prefix.with_suffix('.json'))
        path = prefix.with_suffix('.pt')
        assert digest(path) == rows['designs'] and rows['panel'] == f.PANEL
        provenance[name] = [digest(prefix.with_suffix('.json')), digest(path)]
        archive[name] = {(r['key'],r['head'],r['task']):(r,x)
                         for r,x in zip(rows['records'],torch.load(path,weights_only=True),strict=True)}
    own = 'plain'+str(seed)
    assert f.t.read('eval/'+own+'_'+tag+'.json')['weights'] == weights
    for h in range(2):
        base = torch.load(Path('test')/(tag+'.pt'),weights_only=True)['blocks'][h]
        for j in range(0,len(keys),8):
            for task, (old,g,x0,x,_) in f.comp.inputs(tag,h,j,True,folder=Path('test')).items():
                ids = [(k,h,task) for k in keys[j:j+8]]
                alt = {}
                for name,lookup in archive.items():
                    ys = [lookup[i][1] for i in ids]
                    if name != own:
                        alt[name] = torch.cat([v if v is not None else x[n:n+1] for n,v in enumerate(ys)])
                if task != 'nominal':
                    alt['w'] = base['w'][j:j+8]
                target = torch.cat([archive[own][i][1] for i in ids])
                path = torch.stack(f.comp.train.steps(net,'path',old,g,x0,x)[0],1)
                drift = (target-path[:,-1]).abs().amax(1)
                fallback = int((drift > 1e-11).sum())
                for n in (drift > 1e-11).nonzero().flatten().tolist():
                    sl = slice(n,n+1)
                    sub = old.slice(sl) if old is not None else None
                    path[n:n+1] = torch.stack(f.comp.train.steps(net,'path',sub,g.slice(sl),x0[sl],x[sl])[0],1)
                torch.testing.assert_close(path[:,-1],target,rtol=0,atol=1e-10)
                for n,i in enumerate(ids):
                    assert f.batch_fingerprint(g.slice(slice(n,n+1))) == archive[own][i][0]['graph']
                    assert f.sha256_tensors({'start':x[n:n+1]}) == archive[own][i][0]['init']
                yield dict(domain='water',tag=tag,task=task,h=h,seed=seed,keys=keys[j:j+8],
                    graph=vars(g),occ=None,path=path,alt=alt,drift=float((path[:,-1]-target).abs().max()),
                    fallback=fallback,source=provenance,ref=[archive[own][i][0] for i in ids])


def micro():
    import evaluate_micro_o as ev
    pack, models = ev.archive(), ev.population()
    for tag in ['id_24','ood_42','equal_pressure_24','event_id_24','event_ood_42']:
        src = ev.DIR/(tag+'.json')
        raw = ev.read(src)
        assert raw['stamp']['seal'] == digest(ev.LOCK)
        name = tag.removeprefix('event_')
        g = ev.data(pack,name)
        occ = None
        keys = [name+':'+str(i) for i in range(g.batch_size)]
        if tag.startswith('event'):
            events = pack['thrombosis_events'][name]
            assert raw['events'] == events
            g,occ = ev.damaged(g, events)
            keys = [name+':'+str(i['graph_idx'])+':'+str(i['occluded_edge']) for i in events]
        for s in range(2):
            own = 'o'+str(s)
            assert ev.sha256_tensors(models[own].state_dict()) == raw['stamp']['hashes'][own]
            path = torch.stack([r.x for r in ev.rollout(models[own],g,occ)],1)
            alt = {k:path.new_tensor([r['final'] for r in run['rows']]) for k,run in raw['runs'].items()}
            target = alt.pop(own)
            torch.testing.assert_close(path[:,-1],target,rtol=0,atol=1e-10)
            yield dict(domain='micro',tag=tag,task='event' if occ is not None else name,h=-1,
                seed=s,keys=keys,graph=vars(g),occ=occ,path=path,alt=alt,
                source=dict(seal=digest(ev.LOCK),eval=digest(src),weights=raw['stamp']['hashes'][own]),
                drift=float((path[:,-1]-target).abs().max()),fallback=0,
                ref=[{k:r[k] for k in ('ok','gap','power','power_t','gap_t')} for r in raw['runs'][own]['rows']])


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    label = sys.argv[1]
    path = ROOT/'frozen'
    path.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    stream = micro() if label == 'micro' else water(label[:-1],int(label[-1]))
    records = []
    for i,b in enumerate(stream):
        assert b['path'].dtype == torch.float64 and b['path'].size(1) == 16
        f = path/f'{label}.{i}.pt'
        torch.save(b, f)
        records.append(dict(file=f.name,n=len(b['keys']),task=b['task'],sha=digest(f),
                            drift=b['drift'],fallback=b['fallback'],source=b['source']))
        print(f.name,b['task'],len(b['keys']),b['drift'],b['fallback'],flush=True)
    meta = dict(code=digest(__file__),python=sys.version,torch=torch.__version__,
                seconds=time.perf_counter()-t0,runs=records)
    (path/(label+'.json')).write_text(json.dumps(meta,indent=1))
    print('VERIFIED',label,len(records),meta['seconds'])


if __name__ == '__main__':
    main()
