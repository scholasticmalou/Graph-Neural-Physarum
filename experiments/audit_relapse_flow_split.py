"""Post-hoc split of reflow on locked action endpoints, no new policy or hydraulic solves."""
from collections import defaultdict, Counter
from multiprocessing import get_context
import time
import sys

import torch

from audit_service_relapse import (ROOT, OUT, STUDY, setup, file, inputs, State, replace, Supply, reservoirs,
                                     digest, e, write_result, JOBS, _compute_resistance_coeff, _headloss_and_deriv_q)

CHECK=e.read(ROOT/'audit_done.json')
assert CHECK['study']==STUDY
STAGE=dict(input=digest(ROOT/'audit_done.json'),code=digest(ROOT/'audit_relapse_flow_split.py'))
DIR=ROOT/'split'


def project(st,z,nxt,B,water):
    valid=st.top.edge_mask
    ids,heads,_,_=water
    x,y=z['x'],nxt['x']
    def physics(z):
        R=_compute_resistance_coeff(st.co.to_native(z['x']),st.g.lengths,st.g.roughness,valid)
        f,g,_=_headloss_and_deriv_q(z['Q'],torch.ones_like(R),valid)
        return R[:,None],f,g
    R0,f0,g0=physics(z)
    R1,f1,g1=physics(nxt)
    dq=nxt['Q']-z['Q']
    dc=torch.where(dq.abs()>1e-10*torch.maximum(nxt['Q'].abs(),z['Q'].abs()),
                   (f1-f0)/dq,(g0+g1)*.5)
    stiff=(R1*dc).masked_fill(~valid[:,None],1.)
    d=(R1-R0)*f0
    rate=1/stiff
    lap=(B[:,None]*rate[:,:,None])@B[:,None].transpose(2,3)
    boundary=(B[:,None]@dq[...,None]).squeeze(-1)
    mass_error=float(boundary.masked_fill(~st.top.free[:,None],0.).abs().max())
    assert mass_error<1e-8
    # D-orthogonal projection onto potential flows with the observed net supply change.
    ground=torch.zeros_like(st.top.free)
    ground.scatter_(1,ids[:,:1],True)
    def inverse(fixed,rhs):
        a=lap.masked_fill(fixed[:,None,None,:]|fixed[:,None,:,None],0.)+torch.diag_embed(fixed.double())[:,None]
        return torch.linalg.solve(a,rhs.masked_fill(fixed[:,None,:,None],0.))
    pot=inverse(ground,boundary[...,None])
    grad=(B[:,None].transpose(2,3)@pot).squeeze(-1)
    cycle=dq-rate*grad
    err=float((B[:,None]@cycle[...,None]).abs().max())
    assert err<1.e-7,err
    orth=float((grad*cycle).sum(-1).abs().max())
    assert orth<1.e-6,orth
    # Edge attribution of the head DROP; zero potential change at all fixed reservoirs.
    dual=inverse(st.top.fixed,B[:,None]*rate[:,:,None])
    pieces=-dual*d[:,:,None]
    head_error=float((pieces.sum(3)-(z['H']-nxt['H'])).abs().max())
    assert head_error<1e-6,head_error
    return grad,stiff*cycle,boundary,pieces,dict(mass=mass_error,projection=err,orth=orth,head=head_error)


@torch.no_grad()
def split(job):
    tic=time.monotonic()
    name=file(job).stem+'.json'
    dest=DIR/name
    if dest.exists():
        assert e.read(dest)['stage']==STAGE
        return
    assert digest(OUT/name)==CHECK['files'][name]
    data=e.read(OUT/name)
    m,old,pack,keys,_=inputs(*job)
    series=torch.load(file(job),weights_only=True)['wide']
    st=State(replace(old,h_min_node=pack['wide']))
    water=reservoirs(st)
    ids,heads,_,_=water
    B=st.top.full_incidence(torch.double).transpose(1,2)
    errors=Counter()
    samples=defaultdict(list)
    for label in ('onset','posts'):
        for w in data[label]:
            b=keys.index(w['key'])
            samples[w['t']].append((b,label,w,w['user']))
            if label=='onset':
                for name2 in ('recovered','stable'):
                    if name2 in w:
                        samples[w['t']].append((b,name2,w[name2],w['user']))
    out=[]
    for t,items in samples.items():
        z,nxt=series[t:t+2]
        sup=Supply(st,z,ids)
        grad,loop,boundary,parts,err=project(st,z,nxt,B,water)
        errors |= Counter(err)
        for b,kind,w,parent in items:
            sc=w['sc']
            u,p=w['user'],w['main']
            K=sup.K[b,sc,u]
            orient=z['Q'][b,sc].sign()
            dx=nxt['x'][b]-z['x'][b]
            x,y=z['x'][b],nxt['x'][b]
            lo,hi=st.co.lower[b],st.co.upper[b]
            top=(hi-x<1.e-10)
            end=(hi-y<1.e-10)
            effect=parts[b,sc,u]
            on=K>1.e-10
            arr=boundary[b,sc,ids[b]]
            dominant=int(sup.pi[b,sc,u].argmax())
            inc=float(arr[dominant])
            zh=float((K*orient*grad[b,sc]).sum())
            zl=float((K*orient*loop[b,sc]).sum())
            err=abs(w['Z']-zh-zl)
            assert err<1e-6,err
            errors['z']=max(errors['z'],err)
            credit={}
            for k,sel in [('on',on),('off',~on)]:
                credit[k]=float(effect[sel].sum())
                credit[k+'_take']=float(effect[sel&(dx<0)].sum())
                credit[k+'_add']=float(effect[sel&(dx>0)].sum())
            v=dict(kind=kind,key=w.get('key',keys[b]),seed=job[2],res=job[1],t=t,parent=parent,
                   user=u,sc=sc,part=w.get('group',''),main=p,from_interior=w['main_inner'],
                   start_top=bool(top[p]),end_top=bool(end[p]),end_bottom=bool(y[p]-lo[p]<1.e-10),
                   stuck=bool(top[p]&end[p]),idle=bool((hi[p]-x[p])>1.e-10 and abs(float(dx[p]))<=1.e-10),
                   path_top=float((K*top).sum()/K.sum()),path_all=bool(top[on].all()),
                   path_end_all=bool(end[on].all()),direct_all=bool(top[(sup.v[b,sc]==u)&(sup.w[b,sc]>0)].all()),
                   dom_head=float(heads[b,dominant]),dom_source=int(ids[b,dominant]),dsource=inc,high=float(arr[-1]),
                   low=float(arr[0]),cross=zh,loop=zl,**credit,
                   net_drop=w['drop'],room=w['room'],worse=w['worse'],C=w['C'],Z=w['Z'],main_dx=float(dx[p]),
                   adverse=bool(w['main_price']<0),protect=bool(w['main_price']>0),
                   peak_user=bool(top[p] and w['main_price']>0),
                   pressure_topup=float(hi[p]-x[p]),proof_main=float(pack['w'][b,p]-x[p]))
            assert abs(v['on']+v['off']-w['drop'])<1e-6
            out.append(v)
    write_result(dest,dict(stage=STAGE,rows=out,error=errors,seconds=time.monotonic()-tic))
    print('split',job,len(out),dict(errors),flush=True)


if __name__=='__main__':
    setup()
    DIR.mkdir(exist_ok=True)
    with get_context('fork').Pool(12) as pool:
        pool.map(split,JOBS,chunksize=1)
    files={p.name:digest(p) for p in sorted(DIR.glob('*.json'))}
    assert len(files)==16
    write_result(ROOT/'split_done.json',dict(files=files,stage=STAGE))
    print('RECONSTRUCTED',digest(ROOT/'split_done.json'))
