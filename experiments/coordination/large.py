"""Reuse N352 archived S states with no new physical solves. Keep separate from Plain."""
import itertools
import json
from pathlib import Path
import numpy as np
import torch

from audit import Domain, ROOT, digest


C = Path('/mnt/data01/Zhangxuheng')
REL = C/'bioai_service_relapse_20261213_XkkQct'
REF = C/'bioai_resolution_20261213_GpjGut'


def check(j,r,s,meta,records):
    src = REF/'geometries'/f'352_{j}.pt'
    saved = REL/'states'/f'{j}_{r}_{s}.pt'
    assert digest(src)==records[src.name]['sha']
    assert digest(saved)==meta[saved.name]['sha']
    data = torch.load(src,weights_only=True)
    hist = torch.load(saved,weights_only=True)
    assert data['keys']==hist['keys']
    panel = data['packs'][r,1]
    D = Domain(dict(domain='water',graph=dict(panel['graph'],h_min_node=panel['wide']),
                    path=hist['wide'][0]['x'],occ=None))
    ids = torch.arange(len(data['keys']))
    def unpack(z):
        u,v = D.g.edge_index.masked_fill(~D.g.edge_mask[:,None],0).unbind(1)
        p,q = z['H'],z['Q']
        h = p.gather(2,u[:,None].expand_as(q))-p.gather(2,v[:,None].expand_as(q))
        torch.testing.assert_close(z['kw'],D.power(h,q))
        torch.testing.assert_close(z['room'],D.margin(ids,p,q))
        return dict(p=p,q=q,h=h,x=z['x'],power=z['kw'],r=z['room'])
    old = unpack(hist['wide'][0])
    for t in range(15):
        new = unpack(hist['wide'][t+1])
        D.compare(ids,old,new,['actual']*len(ids),torch.full_like(ids,t+1))
        old = new
    out = {k:np.concatenate([z[k] for z in D.data]) for k in D.data[0]}
    tab = hist['tab']
    sel = (tab['case'][out['i']] & (tab['onset'][out['i']]==torch.tensor(out['step'])[:,None]-1)).numpy()
    assert sel.sum()==meta[saved.name]['counts']['case']
    assert np.all((out['r0'][sel]>=-D.tol)&(out['r'][sel]<-D.tol))
    out.update(domain='large',task='N352',tag='R'+str(r),keys=hist['keys'],seed=s,h=1,onset=sel,
               target=D.targets.numpy(),scale=D.scale.numpy(),tol=D.tol)
    dest = ROOT/'moves'/('large.'+saved.stem+'.npz')
    np.savez_compressed(dest,**out)
    print(saved.name,'users',int(sel.sum()),flush=True)
    return dict(clock=D.clock,source=digest(saved),file=dest.name,sha=digest(dest),users=int(sel.sum()))


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    assert digest(REL/'events.json')=='ca62d8cc54895e45ccc01f99550f32759cf8038c2719445f405c273e1ab1cea5'
    assert digest(REF/'scale_lock.json')=='2a28a28bf1ab4ab44bba391a71fe5cd091154fe07c200729590193eb79a4af5e'
    meta = json.loads((REL/'events.json').read_text())['files']
    records = json.loads((REF/'scale_lock.json').read_text())['records']
    runs = [check(*job,meta,records) for job in itertools.product(range(4),(2,4),(0,1))]
    assert sum(z['users'] for z in runs)==306
    (ROOT/'moves/large.json').write_text(json.dumps(dict(runs=runs,script=digest(__file__),
        analysis=digest(ROOT/'audit.py'),physics=digest(ROOT/'preview.py')),indent=1))
    print('VERIFIED N352 306')


if __name__=='__main__':
    main()
