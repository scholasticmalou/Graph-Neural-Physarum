"""Frozen redistribution of off-path increments. Run with the archived S environment."""
from pathlib import Path
from multiprocessing import get_context
from collections import Counter
import sys
import time
import torch

ROOT=Path(__file__).resolve().parent
SRC=Path('/mnt/data01/Zhangxuheng/bioai_service_relapse_20261213_XkkQct')
sys.path.insert(0,str(SRC))
from audit_relapse_flow_split import (setup, inputs, file, JOBS, project, State, Supply,
                                     reservoirs, replace, e, digest, write_result)
from audit_service_relapse import route, track_gga_calls, a, TOL
from freeze_service_relapse import SEAL

NAME='GENFP_OFFPATH_TRANSFER_2026-12-13'
INDEX=e.read(SEAL)
assert digest(SEAL)=='ca62d8cc54895e45ccc01f99550f32759cf8038c2719445f405c273e1ab1cea5'
assert digest(SRC/'split_done.json')=='73bd709407cf6bae0b33688bad245f4398b0ad9630b56fc2b2174740231a226f'
LOCK=e.read(SRC/'split_done.json')
assert digest(SRC/'audit_relapse_flow_split.py')==LOCK['stage']['code']
STAMP=dict(code=digest(Path(__file__)),protocol=digest(ROOT/(NAME+'.md')),lock=digest(SEAL),
           split=digest(SRC/'split_done.json'))
DEST=ROOT/'blocks'


def downstream(z,sup,top):
    # A[downstream node, origin] transports an uncompressed nodal source.
    H,Q=z['H'],z['Q']
    b,k,n=H.shape
    send,recv=sup.u,sup.v
    valid=top.edge_mask[:,None]&(Q!=0)&(sup.dh>0)
    q=Q.abs().masked_fill(~valid,0.)
    total=torch.zeros_like(H).scatter_add(2,send,q)
    w=q/total.masked_fill(total==0,1.).gather(2,send)
    w*=top.free[:,None].expand_as(H).gather(2,send)
    order=H.argsort(dim=2,descending=True)
    rank=order.argsort(2)
    idx=rank.gather(2,recv)*n+rank.gather(2,send)
    L=H.new_zeros(b,k,n*n).scatter_add_(2,idx,-w).unflatten(-1,(n,n))
    A=torch.linalg.solve_triangular(L,torch.eye(n,dtype=H.dtype).expand(b,k,n,n),upper=False,unitriangular=True)
    A=A.gather(2,rank[:,:,:,None].expand_as(A)).gather(3,rank[:,:,None,:].expand_as(A))
    kernel=A.transpose(2,3).gather(3,send[:,:,None].expand(b,k,n,-1))*w[:,:,None]
    actual=route(sup.strength,Q,H,top.edge_index,top.edge_mask,top.free,downstream=True)
    diff=(actual-torch.einsum('bsne,bsn->bse',kernel,sup.strength)).abs().max()
    assert diff<1e-9
    return kernel,actual,float(diff)


def fill(room,weight,amount):
    available=room.masked_fill(weight<=0,0.)
    assert available.sum()>=amount-1e-12
    if float(available.sum())<=amount:
        return available
    out=torch.zeros_like(room)
    for _ in range(len(room)+1):
        left=amount-out.sum()
        if left<=1e-15:
            break
        score=(available-out)*weight
        assert score.sum()>0
        out+=torch.minimum(available-out,left*score/score.sum())
    assert abs(out.sum()-amount)<1e-12
    return out


def redirect(st,b,z,nxt,sup,parts,targets,rand):
    x,y=z['x'][b],nxt['x'][b]
    dx=y-x
    off=torch.stack([sup.K[b,v['sc'],v['user']]<=1e-10 for v in targets]).all(0)
    effect=torch.stack([parts[b,v['sc'],v['user']] for v in targets]).mean(0)
    harm=off&(dx>0)&(effect>1e-10)&st.top.edge_mask[b]
    shares=[]
    for v in targets:
        sc,p=v['sc'],v['user']
        dom=sup.pi[b,sc,p].argmax()
        ok=(sup.dh[b,sc]>0)&st.top.free[b,sup.v[b,sc]]
        weight=(1.-sup.pi[b,sc,sup.u[b,sc],dom]).clamp(0.,1.)
        shares.append(weight.masked_fill(~ok,0.))
    share=torch.stack(shares).mean(0)
    live=torch.stack([(sup.dh[b,v['sc']]>0)&st.top.free[b,sup.v[b,v['sc']]] for v in targets]).any(0)
    accept=off&~harm&(dx>=0)&live&st.top.edge_mask[b]
    room=(st.co.upper[b]-y).clamp_min(0.).masked_fill(~accept,0.)
    w=share.masked_fill(share<.05,0.)
    raw=dx.masked_fill(~harm,0.)
    target=torch.minimum(raw.sum(),room[w>0].sum())
    if target<1e-13:
        target=target*0
    removed=raw*(target/raw.sum().clamp_min(1e-16))
    direct=fill(room,w,target)
    control=fill(room,rand,target)
    actions=torch.stack((y-removed+control,y-removed+direct))
    assert (actions.sum(1)-1.).abs().max()<1e-10
    assert ((actions-x).clamp_max(0)-dx.clamp_max(0)).abs().max()<1e-12
    assert (actions>=st.co.lower[b]-1e-12).all() and (actions<=st.co.upper[b]+1e-12).all()
    assert (a.tv(actions,x)-a.tv(y,x)).abs().max()<1e-10
    assert (a.tv(actions,y)-target).abs().max()<1e-10
    assert not ((actions-y)[:,~off].abs()>1e-12).any()
    return actions,removed,dict(amount=float(target),original=float(raw.sum()),tv=float(a.tv(x,y)),
         fraction=float(target/a.tv(x,y)),harms=int(harm.sum()),eligible=int((room>1e-13).sum()),
         destinations=int(((room>1e-13)&(w>0)).sum()),different=float(a.tv(actions[0],actions[1])),
         partial=bool(target<raw.sum()-1e-10),alt_share=float((direct*share).sum()/target.clamp_min(1e-16)),
         random_share=float((control*share).sum()/target.clamp_min(1e-16)))


def overlap(st,b,z,nxt,sup,parts,down,raw,v,removed):
    sc,p=v['sc'],v['user']
    inc=(nxt['x'][b]-z['x'][b]).relu()
    impact=parts[b,sc,p]
    off=(sup.K[b,sc,p]<=1e-10)&(inc>0)&st.top.edge_mask[b]
    harm=off&(impact>1e-10)
    true=down[b,:,p]*sup.strength[b,:,p,None]
    total=raw[b].amax(0)
    minus=(raw[b]-true).clamp_min(0.).amax(0)
    margin=(total-minus)/((1+total)*(1+minus))
    peak=impact.masked_fill(~harm,-torch.inf).argmax()
    out=dict(harm=float(impact[harm].sum()),count=int(harm.sum()),outside=int(off.sum()),
             added=float(inc[harm].sum()),source=float(sup.strength[b,sc,p]),
             moved_harm=float((removed*harm).sum()),moved=float(removed.sum()),
             Dpeak=float(margin[peak]) if harm.any() else None)
    assert abs(float(impact[off].sum())-v['off_add'])<1e-7
    for label,ok in [('reach',down[b,sc,p]>1e-10),('stim',true[sc]>1e-10),('visible',margin>1e-8)]:
        use=ok&harm
        out.update({label+'_n':int(use.sum()),label+'_all':int((off&ok).sum()),
                    label+'_harm':float(impact[use].sum()),label+'_add':float(inc[use].sum()),
                    label+'_move':float(removed[ok].sum()),label+'_peak':bool(ok[peak] and harm.any())})
    return out


def fate(sol,st,b):
    h=sol['H'][b]
    B=st.top.full_incidence(torch.double)[b]
    flow=sol['Q'][b]@B
    return dict(room=(h.amin(0)-st.g.effective_h_min()[b]).masked_fill(~st.top.free[b],torch.inf),
                flow=flow,kw=float(sol['mean_diss_kw'][b]))


def report(spec,st,b,z,nxt,after):
    v=spec['users']
    rec=spec['rec']
    old=after[1]['room']
    start=z['room'][b]
    free=st.top.free[b]
    out=[]
    for label,h in zip(('current','base','random','direct'),after,strict=True):
        room=h['room']
        ok=room>=-TOL
        rec.update({label+'_'+k:q for k,q in dict(ok=bool(ok.all()),short=int((~ok).sum()),
           gap=float((-room.min()).relu()),power=h['kw'],
           harm=int(((old>=-TOL)&~ok).sum()),new=int(((start>=-TOL)&~ok&free).sum()),
           harm0=int(((start>=-TOL)&(old>=-TOL)&~ok&free).sum()),
           helped=int(((old< -TOL)&ok).sum()),
           loss=float((-room[free]).relu().sum())).items()})
    for item in v:
        sc,p,dom=item['sc'],item['user'],item['dom_source']
        base=dict(**{k:rec[k] for k in ('key','j','res','seed','t','phase','amount')},
                  **{k:item[k] for k in ('user','sc','dom_source','dom_head','path_all','stuck')},**item['overlap'])
        for label,h in zip(('current','base','random','direct'),after,strict=True):
            base[label+'_margin']=float(h['room'][p])
            base[label+'_source']=float(h['flow'][sc,dom])
        assert abs(base['base_source']-base['current_source']-item['dsource'])<1e-8
        assert base['base_margin']< -TOL if rec['phase']=='first' else base['current_margin']< -TOL
        out.append(base)
    rec['targets']=len(out)
    for label in ('base','random','direct'):
        rec[label+'_all_targets']=all(v[label+'_margin']>=-TOL for v in out)
        rec[label+'_target_mean']=sum(v[label+'_margin'] for v in out)/len(out)
        rec[label+'_source']=sum(v[label+'_source'] for v in out)/len(out)
        rec[label+'_inj_delta']=sum(v[label+'_source']-v['current_source'] for v in out)/len(out)
    return rec,out


@torch.no_grad()
def run(job,verify=False):
    start=time.monotonic()
    name=file(job).stem+'.json'
    path=DEST/name
    if not verify and path.exists():
        assert e.read(path)['stamp']==STAMP
        return
    assert digest(file(job))==INDEX['files'][file(job).name]['sha']
    rawpath=SRC/'split'/name
    assert digest(rawpath)==LOCK['files'][name]
    archive=e.read(rawpath)
    m,old,pack,keys,refs=inputs(*job)
    state=torch.load(file(job),weights_only=True)
    seq=state['wide']
    st=State(replace(old,h_min_node=pack['wide']))
    water=reservoirs(st)
    B=st.top.full_incidence(torch.double).transpose(1,2)
    samples={}
    for v in archive['rows']:
        if v['kind']=='onset':
            phase='first'
        elif v['part']=='case':
            phase='post'
        else:
            continue
        samples.setdefault(v['t'],{}).setdefault((keys.index(v['key']),phase),[]).append(v)
    decisions=[]
    users=[]
    err=0.
    moves={}
    with track_gga_calls() as count:
        for t,group in sorted(samples.items()):
            z,nxt=seq[t:t+2]
            sup=Supply(st,z,water[0])
            *_,parts,_=project(st,z,nxt,B,water)
            down,raw,test=downstream(z,sup,st.top)
            err=max(err,test)
            designs=[]
            batch=[]
            selections=[]
            for (b,phase),v in sorted(group.items()):
                seed=131271+job[0]*100000+job[1]*10000+job[2]*1000+100*b+2*t+int(phase=='post')
                rand=torch.rand(z['x'].size(1),generator=torch.Generator().manual_seed(seed),dtype=torch.double)
                point,removed,rec=redirect(st,b,z,nxt,sup,parts,v,rand)
                rec.update(key=keys[b],j=job[0],seed=job[2],res=job[1],b=b,t=t,phase=phase,rand=seed)
                for row in v:
                    row['overlap']=overlap(st,b,z,nxt,sup,parts,down,raw,row,removed)
                if rec['amount']>0:
                    loc=len(batch)
                    batch.extend([b,b])
                    designs.append(point)
                    moves[seed]=point
                else:
                    loc=None
                selections.append(dict(users=v,rec=rec,index=loc))
            if batch:
                env=State(st.g.slice(batch))
                solved=env.solve(torch.cat(designs))
            for spec in selections:
                b=spec['rec']['b']
                cur,base=[fate(dict(H=q['H'],Q=q['Q'],mean_diss_kw=q['kw']),st,b) for q in (z,nxt)]
                loc=spec['index']
                if loc is None:
                    after=[cur,base,base,base]
                else:
                    after=[cur,base,fate(solved,env,loc),fate(solved,env,loc+1)]
                d,w=report(spec,st,b,z,nxt,after)
                decisions.append(d)
                users.extend(w)
    print('gate' if verify else 'done',job,len(users),len(decisions),len(moves),err,round(time.monotonic()-start,1),flush=True)
    if not verify:
        torch.save(moves,path.with_suffix('.pt'))
        write_result(path,dict(stamp=STAMP,decisions=decisions,users=users,dual=err,
                     calls=count.to_dict(),positions=digest(path.with_suffix('.pt'))))
    return dict(job=job,entries=len(users),steps=len(decisions),changed=len(moves),dual=err)


if __name__=='__main__':
    setup()
    DEST.mkdir(exist_ok=True)
    if sys.argv[1]=='gate':
        with get_context('fork').Pool(2) as pool:
            checks=pool.starmap(run,[((0,2,0),True),((1,4,1),True)])
        write_result(ROOT/'gate.json',dict(stamp=STAMP,checks=checks))
    elif sys.argv[1]=='run':
        assert e.read(ROOT/'gate.json')['stamp']==STAMP
        with get_context('fork').Pool(16) as pool:
            pool.map(run,JOBS,chunksize=1)
        files={p.name:digest(p) for p in sorted(DEST.glob('*.json'))}
        assert len(files)==16
        write_result(ROOT/'done.json',dict(stamp=STAMP,files=files))
        print('COMPLETE',digest(ROOT/'done.json'))
    else:
        raise ValueError(sys.argv[1])
