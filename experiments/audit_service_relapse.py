"""Current-state measurements, exact finite-step accounting and isolated action replays."""
from collections import Counter
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
import sys
import time

import networkx as nx
import torch

from freeze_service_relapse import (ROOT, JOBS, SEAL, TOL, STAMP, file, inputs, digest, e, a,
        State, setup, write_result, track_gga_calls)
from src.genfp_service_paths import route
from src.genfp_global_service import service_features
from src.physical_observables import Observations
from src.hanoi_hydraulics import HW_KAPPA, _compute_resistance_coeff, _headloss_and_deriv_q

META=e.read(SEAL)
assert META['stamp']==STAMP
STUDY=dict(code=digest(Path(__file__)),source=digest(SEAL))
OUT=ROOT/'audit'
EPS=1.e-10


class Supply:
    """Per-scenario mixing representation. Columns P represent source tracers."""
    def __init__(self,st,z,res):
        H=z['H']
        Q=z['Q']
        b,k,n=H.shape
        top=st.top
        i,j=[idx[:,None].expand_as(Q) for idx in top.edge_index.unbind(1)]
        u,v=torch.where(Q>0,i,j),torch.where(Q>0,j,i)
        dh=H.gather(2,u)-H.gather(2,v)
        live=top.edge_mask[:,None] & (dh>0)&(Q!=0)
        flow=Q.abs().masked_fill(~live,0.)
        total=torch.zeros_like(H).scatter_add(2,v,flow)
        assert (total.masked_fill(~top.free[:,None],1.)>0).all()
        w=flow/total.masked_fill(total==0,1.).gather(2,v)
        w*=top.free[:,None].expand_as(H).gather(2,v)
        order=H.argsort(2,descending=True)
        rank=order.argsort(2)
        ix=rank.gather(2,v)*n+rank.gather(2,u)
        tri=H.new_zeros(b,k,n*n).scatter_add_(2,ix,-w).reshape(b,k,n,n)
        rhs=torch.eye(n,dtype=H.dtype).expand(b,k,n,n)
        response=torch.linalg.solve_triangular(tri,rhs,upper=False,unitriangular=True)
        A=response.gather(2,rank[:,:,:,None].expand_as(response)).gather(3,rank[:,:,None,:].expand_as(response))
        self.pi=A.gather(3,res[:,None,None,:].expand(b,k,n,-1))
        assert (self.pi.sum(-1)-1).abs()[top.node_mask[:,None].expand_as(H)].max()<1.e-9
        self.K=A.gather(3,v[:,:,None,:].expand(b,k,n,-1))*w[:,:,None,:]
        self.w,self.u,self.v,self.dh=w,u,v,dh.masked_fill(~live,0.)
        scale=scale_of(st)
        self.margin=(H-st.g.effective_h_min()[:,None])/scale[:,None,None]
        self.strength=source(self.margin,top.free)
        self.up=route(self.strength,Q,H,top.edge_index,top.edge_mask,top.free,downstream=False)
        check=torch.einsum('bsne,bsn->bse',self.K,self.strength)
        assert (self.up-check).abs().max()<1.e-9
        self.umax=self.up.amax(1)


def source(margin,free):
    gap=(.02-margin).relu().masked_fill(~free[:,None],0.)
    return gap/torch.hypot(gap,gap.new_full((),.02))


def scale_of(st):
    top=st.top
    hi=st.g.effective_res_heads().masked_fill(~top.fixed,-torch.inf).amax(1)
    lo=st.g.effective_h_min().masked_fill(~top.free,torch.inf).amin(1)
    return (hi-lo).abs().clamp_min(1.e-6)


def reservoirs(st):
    h=st.g.effective_res_heads()
    mask=st.top.fixed
    ids=h.masked_fill(~mask,torch.inf).argsort(1)[:,:int(mask[0].sum())]
    heads=h.gather(1,ids)
    assert (heads[:,0]==85).all() and (heads[:,-1]==115).all()
    geo=[]
    for b in range(len(h)):
        g=nx.Graph()
        g.add_edges_from(st.top.edge_index[b,:,st.top.edge_mask[b]].T.tolist())
        d=[]
        for i in ids[b].tolist():
            ds=nx.single_source_shortest_path_length(g,i)
            d.append([ds[j] for j in range(h.size(1))])
        geo.append(d)
    dist=torch.tensor(geo).transpose(1,2)
    both=(dist[:,:,0]-dist[:,:,-1]).abs()<=1
    if ids.size(1)>2:
        both &= torch.maximum(dist[:,:,0],dist[:,:,-1])<=dist[:,:,1:-1].amin(2)
    return ids,heads,dist.amin(2),both


def reference(st,z,nxt):
    x,y,act=z['x'],nxt['x'],z['act']
    em=st.top.edge_mask
    interior=em&(y>st.co.lower+1e-10)&(y<st.co.upper-1e-10)
    assert interior.any(1).all()
    price=act-(y.masked_fill(~em,1.)/x.masked_fill(~em,1.)).log()
    tau=price.masked_fill(~interior,0.).sum(1)/interior.sum(1)
    assert (price-tau[:,None]).abs()[interior].max()<1.e-8
    restored=(x*(act-tau[:,None]).exp()).maximum(st.co.lower).minimum(st.co.upper)
    assert (restored-y).abs().max()<1.e-9
    return tau,(act*x).sum(1),interior


def deltas(st,z,nxt,sup):
    x,y=z['x'],nxt['x']
    valid=st.top.edge_mask
    ratio=y.masked_fill(~valid,1.)/x.masked_fill(~valid,1.)
    delta=sup.dh*torch.expm1((-HW_KAPPA/st.co.exponent)*ratio.log())[:,None]
    R=_compute_resistance_coeff(st.co.to_native(y),st.g.lengths,st.g.roughness,valid)
    def loss(q):
        return _headloss_and_deriv_q(q,R,valid)[0]
    other=(loss(nxt['Q'])-loss(z['Q']))*z['Q'].sign()
    C=torch.einsum('bsne,bse->bsn',sup.K,delta)
    Z=torch.einsum('bsne,bse->bsn',sup.K,other)
    err=((z['H']-nxt['H'])-C-Z).abs().masked_fill(~st.top.free[:,None],0.)
    assert err.max()<1e-6,err.max()
    return delta,C,Z,float(err.max())


def source_stats(pi):
    sort=pi.sort(descending=True).values
    return dict(low=float(pi[0]),high=float(pi[-1]),second=float(sort[1]),
                mixed=bool(sort[1]>=.05),extremes=bool(min(pi[0],pi[-1])>=.05),
                single=bool(sort[0]>1.-1e-8))


def row_metrics(st,z,nxt,sup,after,water,price,h_delta,b,v,kind,t):
    _,heads,dist,geo=water
    tau,mean,inner=price
    delta,C,Z,_=h_delta
    before=int(z['H'][b,:,v].argmin())
    changed=int(nxt['H'][b,:,v].argmin())
    s=before if kind=='post' else changed
    src=sup.pi[b,s,v]
    dest=after.pi[b,s,v]
    K=sup.K[b,s,v]
    incoming=sup.v[b,s]==v
    direct=sup.w[b,s]*incoming
    assert abs(float(direct.sum())-1)<1e-9
    parent=torch.zeros_like(z['room'][b]).scatter_add_(0,sup.u[b,s],direct)
    second=parent[sup.v[b,s]]*sup.w[b,s]
    near=direct+second
    far=K-near
    assert far.min()>-1e-9
    u=int(direct.argmax())
    x,y=z['x'][b],nxt['x'][b]
    move=y-x
    valid=st.top.edge_mask[b]
    act=z['act'][b]
    adv=act-tau[b]
    d=delta[b,s]
    flowdrop=float(C[b,s,v]+Z[b,s,v])
    current=float(z['room'][b,v])
    upcoming=float(nxt['room'][b,v])
    price_shift=float(tau[b]-mean[b])
    # Removing a single user's source is exactly linear before maximum and compression.
    contribution=sup.K[b,:,v]*sup.strength[b,:,v,None]
    leftover=(sup.up[b]-contribution).clamp_min(0.).amax(0)
    raw=sup.umax[b]
    diff=(raw-leftover).clamp_min(0.)
    out=dict(t=t,user=v,sc=s,switched=before!=changed,room=current,room1=upcoming,
             net_drop=current-upcoming,drop=flowdrop,switch=(current-upcoming)-flowdrop,
             restored=upcoming>=-TOL,improved=upcoming-current>1e-6,worse=current-upcoming>1e-6,
             gate=float(z['gate'][b]),alpha=float(z['alpha'][b]),nearest=int(dist[b,v]),
             watershed=bool(geo[b,v]),Klen=float(K.sum()),mult=int((direct>0).sum()),
             mix_delta=float(.5*(src-dest).abs().sum()),mix_head=float(((src-dest)*heads[b]).sum()),
             source_changed=bool(src.argmax()!=dest.argmax()),
             C=float(C[b,s,v]),Z=float(Z[b,s,v]),
             withdrawal=float((K*d.relu()).sum()),addition=float((K*(-d).relu()).sum()),
             C_near=float((near*d).sum()),C_far=float((far*d).sum()),
             supply=float(move[direct>0].sum()),in_material=float(x[direct>0].sum()),
             supply_rel=float(move[direct>0].sum()/x[direct>0].sum()),
             flow_weighted=float((move*direct).sum()),weighted_path=float((move*K).sum()),
             weighted_near=float((move*near).sum()),weighted_far=float((move*far).sum()),
             main=u,main_in=float(direct[u]),main_dx=float(move[u]),main_step=float(move[u]/x[u]),
             main_inner=bool(inner[b,u]),main_price=float(adv[u]),main_centered=float(act[u]-mean[b]),
             tau=float(tau[b]),avg=float(mean[b]),tau_gap=price_shift,
             rank=float((act[valid]<act[u]).double().mean()),local=float(sup.strength[b,s,v]),
             main_K=float(K[u]),main_U=float(raw[u]),main_dU=float(diff[u]),
             main_dz=float(diff[u]/((1+raw[u])*(1+leftover[u]))),
             peak_height=float(sup.margin[b,s,v]),**source_stats(src))
    for name,k in [('direct',direct),('far',far.clamp_min(0.))]:
        mass=k.sum()
        valid=mass>1e-8
        # Means along the target's own flow-tracing distribution.
        for label,values in [('K',k),('raw',raw),('solo',contribution.amax(0)),
                              ('dU',diff),('dz',diff/((1+raw)*(1+leftover))),
                              ('slope',1/(1+raw).square()),('price',adv)]:
            out[name+'_'+label]=float((values*k).sum()/mass) if valid else None
    return out


def contexts(st,seq,wide,b,t):
    z=seq[t]
    free=st.top.free[b]
    m=z['room'][b,free]
    norm=m/scale_of(st)[b]
    safe=m>=-TOL
    case=wide['case'][b,free]
    first=wide['bad'][0,b,free]
    out=dict(failed=int((~safe).sum()),minor=int(free.sum()),zero_one=float((safe&(m<=1)).double().mean()),
             thin=float((safe&(norm<.02)).double().mean()),tail=float((norm<.02).double().mean()),
             mean=float(m.mean()),min=float(m.min()),p10=float(torch.quantile(m,.1)),
             median=float(m.median()),g=float(z['gate'][b]),alpha=float(z['alpha'][b]),
             D=int(first.sum()),N=int(case.sum()),norm=float(scale_of(st)[b]),
             **{'G'+str(i):float(k) for i,k in enumerate(z['G'][b])})
    return out


def match(tab,z,t,b,p,original):
    # At risk at the same decision and never subsequently failed. Match on raw metres.
    cand=~tab['bad'][t:,b].any(0) & original
    if not cand.any():
        return None
    gap=(z['room'][b]-z['room'][b,p]).abs().masked_fill(~cand,torch.inf)
    return int(gap.argmin())


def graph_features(st,z,sup,deficit):
    # Reweight only two aggregate features. Keep both minimum features unchanged.
    mask=st.top.free
    m=sup.margin.amin(1)
    n=mask.sum(1)
    count=deficit.sum(1)
    frac=count/n.double()
    share=torch.where(count>0,frac.clamp_min(.05),frac)
    w=torch.where(deficit,share[:,None]/count.clamp_min(1)[:,None],
                  (1-share[:,None])/(n-count).clamp_min(1)[:,None])*mask
    avg=(m*w).sum(1)
    G=z['G'].clone()
    G[:,2]=avg/torch.hypot(avg,avg.new_tensor(.1))
    G[:,3]=(((-m/.02).sigmoid())*w).sum(1)
    assert torch.equal(G[:,:2],z['G'][:,:2])
    return G


def predict(m,actor,st,z,sup,deficit):
    obs=Observations(z['edge'],z['node'],None,None,None,
             service_margin=sup.margin.amin(1).masked_fill(~st.top.free,0.),
             service_state=(z['H'],z['Q'],sup.margin))
    def call(slots):
        return m(obs,st.top,z['hidden'],slots,actor.load.base)[0]
    slots=z['slots']
    natural=call(slots)
    torch.testing.assert_close(natural,z['act'],rtol=0,atol=1e-10)
    alt={'no_load':call(torch.zeros_like(slots))}
    G=graph_features(st,z,sup,deficit)
    hook=m.global_service.net.register_forward_pre_hook(lambda mod,args:(G,))
    try:
        alt['G20']=call(slots)
    finally:
        hook.remove()
    original=sup.umax/(1+sup.umax)
    contrib=route(sup.strength*deficit[:,None],z['Q'],z['H'],st.top.edge_index,st.top.edge_mask,
                  st.top.free,downstream=False)
    for which,raw in [('no_def_U',(sup.up-contrib).clamp_min(0.)),('only_def_U',contrib)]:
        v=raw.amax(1)
        def modify(mod,args,output):
            node,edge=output
            # Reconstruct the two inputs, replacing only U and keeping D unchanged.
            down=route(sup.strength,z['Q'],z['H'],st.top.edge_index,st.top.edge_mask,
                       st.top.free,downstream=True).amax(1)
            slots=torch.stack((original,down/(1+down)),dim=-1).to(mod.edge)
            torch.testing.assert_close(torch.nn.functional.linear(slots,mod.edge),edge,rtol=0,atol=1e-12)
            slots[:,:,0]=v/(1+v)
            return node,torch.nn.functional.linear(slots,mod.edge)
        hook=m.paths.register_forward_hook(modify)
        try:
            alt[which]=call(slots)
        finally:
            hook.remove()
    return {k:a.propose(z['x'],v,st.co) for k,v in alt.items()},G


def checks(st,z,nxt,changed,G,deficit,sub,details,sup,t):
    x=z['x']
    y=nxt['x']
    active=deficit.any(1)&(z['gate']==1)
    assert torch.equal(active,deficit.any(1))
    rows=[]
    scen=z['H'].argmin(1)
    links=(sup.w>0)&deficit[:,None].expand_as(z['H']).gather(2,sup.v)
    incoming=(links&(scen[:,None].expand_as(z['H']).gather(2,sup.v)==torch.arange(z['H'].size(1))[None,:,None])).any(1)
    take=incoming&(y<x)
    pool=(y<x)&~incoming&st.top.edge_mask
    need=((x-y)*take).sum(1)
    spare=(y-st.co.lower)*pool
    enough=spare.sum(1)+1.e-12>=need
    replacement=y+(x-y)*take-spare*(need/spare.sum(1).clamp_min(1.e-16))[:,None]
    changed['protect']=torch.where(enough[:,None],replacement,y)
    assert (a.tv(x,y)-a.tv(x,changed['protect'])).abs().max()<1e-9
    assert ((changed['protect']-x).relu()-(y-x).relu()).abs().max()<1e-9
    def stats(i,room,power,point,base):
        d=deficit[i]
        u=st.top.free[i]
        others=u&~d
        r=room[i]
        main=sub[i]
        return dict(ok=bool(r[u].min()>=-TOL),gap=float((-r[u].min()).relu()),
            remain=int(((r<-TOL)&d).sum()),new=int(((r<-TOL)&others).sum()),total=int(((r<-TOL)&u).sum()),
            affected=float(r[d].mean()),room=float(r[u].min()),subset=int(((r<-TOL)&main).sum()),
            subset_room=float(r[main].mean()) if main.any() else None,
            tv=float(a.tv(x,point)[i]),net_in=float((point[i]-x[i])[incoming[i]].sum()),
            power=float(power[i]),same=base)
    for arm,point in changed.items():
        tv0=a.tv(x,y)
        tv1=a.tv(x,point)
        tv=torch.minimum(tv0,tv1)
        f0=tv/tv0.clamp_min(1e-18)
        f1=tv/tv1.clamp_min(1e-18)
        ref=x+(y-x)*f0[:,None]
        mod=x+(point-x)*f1[:,None]
        same=(mod-ref).abs().sum(1)<1e-11
        if arm=='protect':
            ref=y
            mod=point
        assert (a.tv(x,ref)-a.tv(x,mod)).abs().max()<1.e-10
        mask=active if arm!='protect' else active&enough
        # Reuse the already recorded physical state when the full proposed action is unchanged.
        def evaluate(test):
            pick=mask&((test-y).abs().sum(1)>1e-11)
            room=nxt['room'].clone()
            power=nxt['kw'].clone()
            if pick.any():
                env=State(st.g.slice(pick))
                sol=env.solve(test[pick])
                room[pick]=(sol['H'].amin(1)-env.g.effective_h_min()).masked_fill(~env.top.free,0.)
                power[pick]=sol['mean_diss_kw']
            return room,power
        r0,p0=evaluate(ref)
        r1,p1=evaluate(mod)
        for k in mask.nonzero().flatten().tolist():
            rec=dict(b=k,t=t,arm=arm,warned=int(deficit[k].sum()),ncase=int(sub[k].sum()),
                     origin_tv=float(tv0[k]),native_tv=float(tv1[k]),native_in=float((point[k]-x[k])[incoming[k]].sum()),
                     rescued=float(need[k]),shift=float(a.tv(ref,mod)[k]),
                     Gchange=float((G[k]-z['G'][k]).norm()),valid=bool(enough[k]))
            rec.update({'ref_'+f:v for f,v in stats(k,r0,p0,ref,True).items()})
            rec.update({'alt_'+f:v for f,v in stats(k,r1,p1,mod,False).items()})
            rows.append(rec)
            for w in details[k]:
                p=w['user']
                w[arm+'_ref']=float(r0[k,p])
                w[arm+'_alt']=float(r1[k,p])
                v=sup.v[k,w['sc']]
                inbound=(v==p)&(sup.w[k,w['sc']]>0)
                w[arm+'_refin']=float((ref[k]-x[k])[inbound].sum())
                w[arm+'_altin']=float((mod[k]-x[k])[inbound].sum())
    return rows, int((~enough&active).sum())


def position(st,z,sup,water,tab,b):
    _,heads,dist,geo=water
    sc=z['H'][b].argmin(0)
    idx=torch.arange(len(sc))
    pi=sup.pi[b,sc,idx]
    edges=st.top.edge_index[b,:,st.top.edge_mask[b]]
    u,v=edges
    zone=pi.argmax(1)
    cut=zone[u]!=zone[v]
    border=torch.zeros_like(zone,dtype=torch.bool)
    border[edges[:,cut].flatten()]=True
    result=[]
    for i in st.top.free[b].nonzero().flatten().tolist():
        result.append(dict(user=i,ever_bad=bool(tab['bad'][0,b,i]),bad=bool(tab['bad'][1,b,i]),
            case=bool(tab['case'][b,i]),never=bool(tab['never'][b,i]),transient=bool(tab['transient'][b,i]),
            distance=int(dist[b,i]),geo=bool(geo[b,i]),interface=bool(border[i]),dom=int(zone[i]),
            room=float(z['room'][b,i]),**source_stats(pi[i])))
    return result


@torch.no_grad()
def run(job,verify=False):
    tic=time.monotonic()
    j,r,s=job
    dest=OUT/(file(job).stem+'.json')
    if dest.exists() and not verify:
        assert e.read(dest)['study']==STUDY
        return
    assert digest(file(job))==META['files'][file(job).name]['sha']
    data=torch.load(file(job),weights_only=True)
    m,old,pack,keys,_=inputs(*job)
    assert data['keys']==keys
    ids=[dict(key=k,j=j,index=j*4+b,res=r,seed=s) for b,k in enumerate(keys)]
    st=State(replace(old,h_min_node=pack['wide']))
    local=State(replace(old,h_min_node=pack['tight']))
    actor=m.bind_graph(st.g,st.top)
    seq,tab=data['wide'],data['tab']
    water=reservoirs(st)
    free=st.top.free
    out={k:[] for k in ('states','positions','onset','posts','interventions')}
    err=0.
    skips=0
    for b,meta in enumerate(ids):
        for task,trace,engine in [('tight',data['tight'],local),('wide',seq,st)]:
            v=contexts(engine,trace,tab,b,1)
            H=trace[1]['H'][b].amin(0)
            v['head_mean']=float(H[free[b]].mean())
            v['threshold_mean']=float(pack[task][b,free[b]].mean())
            for group,sel in [('case',tab['case'][b]),('original',tab['bad'][0,b]),('stable',~tab['bad'][0,b]&free[b])]:
                if sel.any():
                    v[group+'_H']=float(H[sel].mean())
                    v[group+'_threshold']=float(pack[task][b,sel].mean())
                    v[group+'_room']=float(trace[1]['room'][b,sel].mean())
            out['states'].append(dict(**meta,task=task,**v))
    sup=Supply(st,seq[1],water[0])
    for b,meta in enumerate(ids):
        for v in position(st,seq[1],sup,water,tab,b):
            out['positions'].append(dict(**meta,**v))
    with track_gga_calls() as count:
        for t in range(1,15):
            z,nxt=seq[t],seq[t+1]
            price=reference(st,z,nxt)
            after=Supply(st,nxt,water[0])
            hd=deltas(st,z,nxt,sup)
            err=max(err,hd[3])
            target=tab['case']&(tab['onset']==t)
            for b,p in target.nonzero().tolist():
                def describe(q):
                    return row_metrics(st,z,nxt,sup,after,water,price,hd,b,q,'cross',t)
                v=describe(p)
                assert v['room']>=-TOL and v['room1']<-TOL
                v.update(ids[b])
                v.update(critical=float(st.g.effective_h_min()[b,p]),initial=float(seq[0]['room'][b,p]),
                         end=float(seq[-1]['room'][b,p]),T1=float(seq[1]['room'][b,p]))
                for name,group in [('recovered',tab['bad'][0,b]),('stable',~tab['bad'][0,b])]:
                    q=match(tab,z,t,b,p,free[b]&group)
                    if q is not None:
                        v[name]=describe(q)
                        v[name]['match_distance']=abs(v['room']-v[name]['room'])
                out['onset'].append(v)
            if t>=5:
                mask=tab['bad'][t] & (z['gate']==1)[:,None]
                assert torch.equal(mask,tab['bad'][t])
                if mask.any():
                    samples=[[] for _ in keys]
                    for b,p in mask.nonzero().tolist():
                        v=row_metrics(st,z,nxt,sup,after,water,price,hd,b,p,'post',t)
                        v.update(ids[b])
                        v['group']='case' if tab['case'][b,p] else 'never' if tab['never'][b,p] else 'transient'
                        assert v['room']<-TOL
                        samples[b].append(v)
                    changed,G=predict(m,actor,st,z,sup,mask)
                    trials,missing=checks(st,z,nxt,changed,G,mask,mask&tab['case'],samples,sup,t)
                    skips+=missing
                    for v in trials:
                        out['interventions'].append(dict(**v,**ids[v['b']]))
                    for sample in samples:
                        out['posts'].extend(sample)
            sup=after
    assert len(out['onset'])==data['counts']['case']
    assert len(out['posts'])==int(tab['bad'][5:15].sum())
    assert len(out['interventions'])+skips==int(tab['bad'][5:15].any(2).sum())*5
    result=dict(study=STUDY,error=err,skips=skips,source=file(job).name,seconds=time.monotonic()-tic,
                calls=count.to_dict(),**out)
    if not verify:
        write_result(dest,result)
    print('checked' if verify else 'finished',job,len(out['onset']),len(out['posts']),len(out['interventions']),
          skips,err,round(result['seconds'],1),flush=True)
    return {k:len(v) for k,v in out.items()}


if __name__=='__main__':
    setup()
    OUT.mkdir(exist_ok=True)
    mode=sys.argv[1]
    if mode=='gate':
        with get_context('fork').Pool(2) as pool:
            facts=pool.starmap(run,[((0,2,0),True),((1,4,1),True)])
        write_result(ROOT/'gate.json',dict(study=STUDY,checked=facts))
    elif mode=='all':
        assert e.read(ROOT/'gate.json')['study']==STUDY
        with get_context('fork').Pool(16) as pool:
            pool.map(run,JOBS,chunksize=1)
        files={p.name:digest(p) for p in sorted(OUT.glob('*.json'))}
        assert len(files)==16
        write_result(ROOT/'audit_done.json',dict(study=STUDY,files=files))
        print('AUDITED',digest(ROOT/'audit_done.json'))
    else:
        raise ValueError(mode)
