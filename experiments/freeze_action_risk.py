"""Seal new graph-disjoint offline proposal-risk samples before generating labels."""
from multiprocessing import get_context
from pathlib import Path
import sys
import torch

from confirm_warning_recovery import (design, paired_panel, load_panels, topology_keys,
                                      WaterNetworkBatch, uniform_native_shares, LEVELS)
from audit_warning_recovery import ROOT, a, digest, e, setup, write_result, LOCK

TITLE='GENFP_ACTION_RISK_GATE_2026-12-13'
GRAPH=ROOT/'graphs'
SELECT=(.001,.005,.010)
RANGES={'train':range(30),'cal':range(30,40),'val':range(40,60)}
SPECS={2*i+j: (part,(24,18,26,2154241+10000*i) if j==0 else
                    (16,38,46,2154341+10000*i))
       for part,ids in RANGES.items() for i in ids for j in (0,1)}


@torch.no_grad()
def generate(i):
    split,spec=SPECS[i]
    _,graph=paired_panel(spec)
    selected=design(graph)
    dest=GRAPH/f'{i}.pt'
    torch.save(dict(graph=vars(graph),ids=selected['ids'],thresholds=selected['thresholds']),dest)
    return dict(i=i,split=split,spec=spec,ids=selected['ids'],users=selected['users'],
                keys=list(topology_keys(graph)),sha=digest(dest))


def seal(prior_keys):
    assert not (ROOT/'graphs.json').exists()
    GRAPH.mkdir(exist_ok=True)
    used=set()
    for folder in ('independent','confirm','final','next','holdout'):
        for item in e.read(Path(folder)/'seal.json').values():
            used.update(item['keys'])
    assert len(used)==400
    for row in e.read(Path('frozen.json')).values():
        used.update(row['keys'])
    for pair in load_panels(Path('panels.pt'),'cpu')[0].values():
        used.update(topology_keys(pair[0]))
    # Only the topology-key blocklist is needed. No previous feature/label files.
    assert digest(Path(prior_keys))=='f1d22bac96ea935090423aae7f122948592d8192c106e71bbc6259db271be3b2'
    excluded={k for item in e.read(Path(prior_keys))['fresh'] for k in item['keys']}
    assert len(excluded)==200 and used.isdisjoint(excluded)
    used.update(excluded)
    with get_context('fork').Pool(10) as pool:
        records=pool.map(generate,SPECS)
    all_keys=[key for item in records for key in item['keys']]
    assert len(set(all_keys))==len(all_keys)==2400 and used.isdisjoint(all_keys)
    counts={part:sum(len(v['ids']) for v in records if v['split']==part) for part in RANGES}
    write_result(ROOT/'graphs.json',dict(items=records,counts=counts,excluded=len(used),lock=LOCK,
            generator=digest(Path(__file__)),protocol=digest(ROOT/(TITLE+'.md'))))
    print('SEALED',len(used),counts,digest(ROOT/'graphs.json'))


def load_batch(i,offset):
    seal=e.read(ROOT/'graphs.json')
    item=seal['items'][i]
    assert item['i']==i and item['split']==SPECS[i][0]
    path=GRAPH/f'{i}.pt'
    assert digest(path)==item['sha']
    data=torch.load(path,weights_only=True)
    assert data['ids']==item['ids']
    g=WaterNetworkBatch(**data['graph'])
    ix=[j for j,k in enumerate(item['ids']) if offset<=k<offset+8]
    ids=[item['ids'][j] for j in ix]
    assert ids
    from dataclasses import replace
    b=data['thresholds'][ix][:,[LEVELS.index(v) for v in SELECT]]
    new=replace(g.slice([j for j in ids for _ in SELECT]),h_min_node=b.flatten(0,1))
    keys=[(item['keys'][j],lv) for j in ids for lv in SELECT]
    return new,uniform_native_shares(a.ADAPTER.coordinates(new)),keys


if __name__=='__main__':
    setup()
    seal(sys.argv[1])
