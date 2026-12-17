"""Reproduce broad runs with the original observation entry and count individual deficits."""
from multiprocessing import get_context
from pathlib import Path
import csv
import sys

import torch
from evaluate_service_gates import a, c, e, model, State, setup, digest, write_result, track_gga_calls
from src.hanoi_hydraulics import WaterNetworkBatch
from dataclasses import replace

ROOT=Path(__file__).resolve().parent
NAME='GENFP_SERVICE_RESOLUTION_2026-12-13'
MAIN=ROOT/(NAME+'.json')
assert digest(MAIN)=='ada0af88c0d801c7200f7c5bfa1eb280d13e7f6619e23a05278e1d1f67c47bad'
DONE=e.read(ROOT/'scale_done.json')
LOCK=e.read(ROOT/'scale_lock.json')
assert DONE['seal']==digest(ROOT/'scale_lock.json')


def heads(st,sol):
    return (sol['H'].amin(1)-st.g.effective_h_min()).masked_fill(~st.top.free,torch.inf)


@torch.no_grad()
def check(arg):
    n,j,r,head,s=arg
    p=ROOT/'geometries'/f'{n}_{j}.pt'
    assert digest(p)==LOCK['records'][p.name]['sha']
    pack=torch.load(p,weights_only=True)['packs'][r,head]
    orig=WaterNetworkBatch(**pack['graph'])
    g=replace(orig,h_min_node=pack['wide'])
    assert pack['valid']['wide'].all()
    x0,x,w=pack['start'],pack['x'],pack['w']
    path=ROOT/'scale'/f'{n}_{j}_{r}_{head}.json'
    assert digest(path)==DONE['files'][path.name]
    cases=[v for v in e.read(path)['rows'] if v['seed']==s and v['task']=='wide']
    assert len(cases)==4
    st=State(g)
    m=model('shared',s)
    assert a.sha256_tensors(m.state_dict())==LOCK['weights'][str(s)]
    actor=m.bind_graph(g,st.top)
    init=x
    errors=[]
    records=[]
    with track_gga_calls() as calls:
        witness=st.solve(w)
        relative=heads(st,witness)
        assert (relative[st.top.free]>=-e.TOL).all()
        h=a.prefix(m,orig,x0,x,st.co,st.top)
        for t in range(16):
            if t==15:
                sol=st.solve(x)
            else:
                obs,sol=st.observe(x)
            room=heads(st,sol)
            if t==0:
                start=room
            fail=room<-e.TOL
            if t==0:
                first_fail=fail
                eligible=~fail & st.top.free
            if t==1:
                first_fail=fail
            relapsed=fail & eligible
            eligible=eligible | (~fail & st.top.free)
            if t<15:
                act,h=actor(obs,st.top,h,st.co,x,init)
                y=a.propose(x,act,st.co)
            for k,v in enumerate(cases):
                ref=v['out']
                low,idx=room[k].min(0)
                de=abs(float(low)-ref['room'][t])
                pe=abs(float(sol['mean_diss_kw'][k])/ref['power'][t]-1.)
                assert de<1e-7 and pe<1e-8 and (float(low)>=-e.TOL)==(ref['room'][t]>=-e.TOL)
                if t<15:
                    assert abs(float(a.tv(x,y)[k])-ref['moves'][t])<1e-9
                users=st.top.free[k]
                p=int(idx)
                worst=fail[k]
                entry=dict(key=v['key'],seed=s,reservoirs=r,step=t,users=int(users.sum()),
                    unserved=int(worst.sum()),new=int((worst&(start[k]>=-e.TOL)).sum()),
                    original=int((worst&(start[k]<-e.TOL)).sum()),minimum=float(low),
                    witness_min=float(relative[k].min()),witness_tight=int((relative[k]<.05).sum()),
                    failed_witness_tight=int((worst&(relative[k]<.05)).sum()),
                    user=p,user_start=float(start[k,p]),user_witness=float(relative[k,p]),
                    power=float(sol['mean_diss_kw'][k]),witness_power=float(witness['mean_diss_kw'][k]),
                    tv_to_proof=float(a.tv(x,w)[k]),active=float(ref['gate'][t]) if t<15 else None,
                    max_error=de,relative_diss_error=pe)
                if EXTENDED:
                    entry.update(n=n,head=head,post_first=int((worst&~first_fail[k]).sum()),
                                 relapsed=int(relapsed[k].sum()),
                                 never_met=int((worst&~eligible[k]).sum()))
                records.append(entry)
                errors.append(de)
            if t<15:
                x=y
    print('verified',arg,max(errors),flush=True)
    return records,calls.to_dict()


EXTENDED='users' in sys.argv[1:]

if __name__=='__main__':
    setup()
    sizes=(352,160,80,42,22) if EXTENDED else (352,)
    args=[(n,j,r,h,s) for n in sizes for j in range(4) for r in (2,4)
          for h in ((0,1) if EXTENDED else (1,)) for s in (0,1)]
    with get_context('fork').Pool(16) as pool:
        outputs=pool.map(check,args,chunksize=1)
    rows=[v for batch,_ in outputs for v in batch]
    assert len(rows)==len(args)*4*16
    label='users' if EXTENDED else 'full'
    dest=ROOT/(NAME+'_'+label+'.csv')
    with dest.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_result(ROOT/(label+'_check.json'),dict(main=digest(MAIN),table=digest(dest),code=digest(Path(__file__)),
        tested=len(rows),calls=[v for _,v in outputs],error=max(v['max_error'] for v in rows),
        relative_power_error=max(v['relative_diss_error'] for v in rows)))
    print('FULL',len(rows),digest(dest))
