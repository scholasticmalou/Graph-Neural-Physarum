"""Confirm alarm/readout separation on a sealed independent panel. No training."""
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
import sys
import time

import torch

from audit_warning_recovery import (EDGE, ROOT, OLD, LOCK, TOL, c, a, e, State,
                                    digest, write_result, setup, gap, model, rolled, track_gga_calls)
from freeze_competition import paired_panel, topology_keys, load_panels, WaterNetworkBatch
from src.neural_physarum_v2 import uniform_native_shares

LEVELS=(.021,.020,.019,.015,.010,.005,.001)
CHECK=(.001,.005,.010)
DATA=ROOT/'fresh'
SPECS=[(24,18,26,1154241+i*10000) if j==0 else (16,38,46,1154341+i*10000)
       for i in range(5) for j in (0,1)]


def design(graph):
    st=State(graph)
    x=uniform_native_shares(st.co)
    obs,sol=st.observe(x)
    H=sol['H'].amin(1)
    b=graph.effective_h_min()
    anchor=b.masked_fill(~st.top.free,torch.inf).argmin(1)
    hi=graph.effective_res_heads().masked_fill(~st.top.fixed,-torch.inf).amax(1)
    ids,thresholds,users=[],[],[]
    for j in range(len(x)):
        margin=obs.service_margin[j].masked_fill(~st.top.free[j],torch.inf)
        scale=(hi[j]-b[j,anchor[j]]).abs().clamp_min(1e-6)
        for p in margin.argsort(stable=True).tolist():
            if not st.top.free[j,p] or p==anchor[j] or margin.min()<.021:
                continue
            required=H[j,p]-scale*x.new_tensor(LEVELS)
            floor=graph.elevations[j,p] if graph.elevations is not None else 0.
            if required.min()<max(floor,b[j,p]) or required.max()>hi[j]:
                continue
            full=b[j].repeat(len(LEVELS),1)
            full[:,p]=required
            ids.append(j)
            users.append(p)
            thresholds.append(full)
            break
    return dict(ids=ids,users=users,thresholds=torch.stack(thresholds))


@torch.no_grad()
def generate(i):
    _,g=paired_panel(SPECS[i])
    item=design(g)
    path=DATA/f'{i}.pt'
    torch.save(dict(graph=vars(g),**item),path)
    return dict(spec=SPECS[i],sha=digest(path),keys=list(topology_keys(g)),
                ids=item['ids'],users=item['users'])


def seal():
    DATA.mkdir(exist_ok=False)
    used=set()
    for folder in ('independent','confirm','final','next','holdout'):
        for v in e.read(Path(folder)/'seal.json').values():
            used.update(v['keys'])
    assert len(used)==400
    for v in e.read(Path('frozen.json')).values():
        used.update(v['keys'])
    for pair in load_panels(Path('panels.pt'),'cpu')[0].values():
        used.update(topology_keys(pair[0]))
    with get_context('fork').Pool(8) as pool:
        fresh=pool.map(generate,range(len(SPECS)))
    keys=[k for item in fresh for k in item['keys']]
    assert len(keys)==len(set(keys))==200 and not used.intersection(keys)
    # Reproduce stored thresholds and the entire acceptance mask before new scoring.
    for i in EDGE:
        _,g,_,_,_=c.inputs(i)['nominal']
        expected=torch.load(f'edge/{i}.pt',weights_only=True)
        check=design(g)
        assert check['ids']==expected['ids'].tolist()
        torch.testing.assert_close(torch.cat(list(check['thresholds'])),expected['b'],rtol=0,atol=1e-10)
    write_result(DATA/'seal.json',dict(used=len(used),fresh=fresh,code=digest(Path(__file__))))
    print('SEALED',len(used),len(keys),sum(len(v['ids']) for v in fresh),digest(DATA/'seal.json'))


def get_batch(label,i,offset):
    if label=='prior':
        ((_,g,_,x,_),ids)=c.edge_batch(i)
        sub=[j for j in range(len(ids)) if LEVELS[j%7] in CHECK]
        base=e.read(Path('scores')/f'edge{i}.json')['rows']
        labs=[z for z in base if z['seed']==0]
        return g.slice(sub),x[sub],[(labs[j]['key'],labs[j]['level']) for j in sub]
    item=e.read(DATA/'seal.json')['fresh'][i]
    path=DATA/f'{i}.pt'
    assert digest(path)==item['sha']
    pack=torch.load(path,weights_only=True)
    graph=WaterNetworkBatch(**pack['graph'])
    ix=[j for j,k in enumerate(item['ids']) if offset<=k<offset+8]
    ids=[item['ids'][j] for j in ix]
    b=pack['thresholds'][ix][:,[LEVELS.index(t) for t in CHECK]]
    g=replace(graph.slice([j for j in ids for _ in CHECK]),h_min_node=b.flatten(0,1))
    return g,uniform_native_shares(a.ADAPTER.coordinates(g)),[(item['keys'][j],t) for j in ids for t in CHECK]

if __name__=='__main__':
    setup()
    if sys.argv[1]=='seal':
        seal()
