"""Two read-only diagnostics, running from the archived shared policy's CPU environment."""
from collections import Counter
from multiprocessing import get_context
from pathlib import Path
import csv
import sys
import time

import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
NAME='GENFP_SERVICE_CARRY_DAG_2026-12-13'
ALLOC=Path('/mnt/data01/Zhangxuheng/bioai_service_allocation_20261213_BkPUfE')
RISK=Path('/mnt/data01/Zhangxuheng/bioai_risk_gate_20261213_dzLT73')
sys.path[:0]=[str(ALLOC),str(RISK)]
import audit_service_allocation as sa
import extract_action_risk as risk
from audit_warning_recovery import (a,c,e,OLD,LOCK,State,setup,model,digest,TOL,
                                     track_gga_calls,write_result)
from src.genfp_service_paths import route
from src.hanoi_hydraulics import HW_KAPPA, _compute_resistance_coeff, _headloss_and_deriv_q

FNAME=ALLOC/(sa.NAME+'.json')
MNAME=ALLOC/(sa.NAME+'_match.json')
RNAME=RISK/(risk.TITLE+'.json')
assert digest(FNAME)=='9f352293b75244c4d2b20bf13d8464f7f077a1a29c1f6e42e0b08096f4e05bdd'
assert digest(MNAME)=='0a075651c9f2f6cc4fb149bdc4274ad9ad4a084dd0853c7d66dd6a1921df2ea4'
assert digest(RNAME)=='7cfa7071aca7141a1d3fd5f56d9fe91f5fd525496cb112363b6ece851a4fbc5f'
FROZEN, MATCH, VALID=e.read(FNAME),e.read(MNAME),e.read(RNAME)
assert FROZEN['code']==sa.CODE and FROZEN['inputs']['shared']==LOCK==risk.PLAN['lock']
assert VALID['pre']['gate']['code']==digest(Path(risk.__file__))
assert digest(RISK/(risk.TITLE+'_scores.csv'))==VALID['csv']
assert digest(ALLOC/(sa.NAME+'_match.csv'))==MATCH['table']
STAMP=dict(protocol=digest(ROOT/(NAME+'.md')),code=digest(Path(__file__)),shared=LOCK,
           reference=digest(FNAME),match=digest(MNAME),risk=digest(RNAME))
VAL=[(i,j) for i,j in risk.JOBS if risk.PLAN['items'][i]['split']=='val']
assert len(VAL)==len(VALID['files'])==100
with (ALLOC/(sa.NAME+'_match.csv')).open() as f:
    REF={(int(r['i']),int(r['seed']),int(r['index'])):r for r in csv.DictReader(f) if r['target']=='O'}
assert len(REF)==800


class Downstream:
    """Transpose of uncompressed upstream routing, evaluated per scenario."""
    def __init__(self,H,Q,edges,valid,free):
        self.H=H
        self.free=free[:,None].expand_as(H)
        n=H.size(-1)
        u,v=(idx[:,None].expand_as(Q) for idx in edges.unbind(1))
        self.u,self.v=torch.where(Q>0,u,v),torch.where(Q>0,v,u)
        dh=H.gather(2,self.u)-H.gather(2,self.v)
        live=valid[:,None] & (Q!=0) & (dh>0)
        flow=Q.abs().masked_fill(~live,0.)
        total=torch.zeros_like(H).scatter_add(2,self.v,flow)
        self.empty=(total==0)&self.free
        self.w=flow/total.masked_fill(total==0,1.).gather(2,self.v)
        self.w*=self.free.gather(2,self.v)
        self.drop=dh.masked_fill(~live,0.)
        self.order=H.argsort(dim=2,descending=True)
        self.rank=self.order.argsort(dim=2)
        pair=self.rank.gather(2,self.v)*n+self.rank.gather(2,self.u)
        self.tri=H.new_zeros((*H.shape[:2],n*n)).scatter_add_(2,pair,-self.w).unflatten(-1,(n,n))
        self.multi=(torch.zeros_like(H).scatter_add_(2,self.v,(self.w>0).double())>1)

    def transport(self,delta):
        L=torch.zeros_like(self.H).scatter_add(2,self.v,self.w*delta)
        rhs=L.gather(2,self.order).unsqueeze(-1)
        ordered=torch.linalg.solve_triangular(self.tri,rhs,upper=False,unitriangular=True).squeeze(-1)
        return L,ordered.gather(2,self.rank)

    def forecast(self, x, y, chart):
        ratio=y.masked_fill(~chart.edge_mask,1.)/x.masked_fill(~chart.edge_mask,1.)
        delta=self.drop*torch.expm1((-HW_KAPPA/chart.exponent)*ratio.log())[:,None]
        L,C=self.transport(delta)
        assert C.isfinite().all() and not C[~self.free].any()
        return L,C,delta

    def dual_test(self,sol,top,delta,C):
        demand=torch.sin(self.H).masked_fill(~self.free,0.)
        flow=sol['Q']
        U=route(demand,flow,self.H,top.edge_index,top.edge_mask,top.free,downstream=False)
        diff=((C*demand).sum(2)-(U*delta).sum(2)).abs()
        assert diff.max()<1e-9
        rev=Downstream(self.H,-flow,top.edge_index.flip(1),top.edge_mask,top.free)
        torch.testing.assert_close(rev.transport(delta)[1],C,atol=1e-11,rtol=0)
        return float(diff.max())


def tree_gate():
    # Split, merge, a second fixed boundary with incoming flow, a zero-flow edge, padding.
    H=torch.tensor([[[100.,80.,75.,60.,50.,30.,0.]]],dtype=torch.double)
    Q=H.new_tensor([[[2.,1.,2.,1.,1.,2.,0.,0.]]])
    ends=torch.tensor([[[0,0,1,2,3,4,2,0],[1,2,3,3,4,5,1,0]]])
    free=torch.tensor([[False,True,True,True,False,True,False]])
    valid=torch.tensor([[True]*7+[False]])
    flow=Downstream(H,Q,ends,valid,free)
    L,C=flow.transport(Q.new_tensor([[[1,3,2,6,50,2,100,100]]]))
    torch.testing.assert_close(C,H.new_tensor([[[0,1,3,5,0,2,0]]]))
    assert not flow.transport(torch.zeros_like(Q))[1].any()
    # Exact two-path witness of theory section 8.1, with draws at the leaves.
    H=H.new_tensor([[[23,13,13,3,3]]]).repeat(2,1,1)
    tree=Downstream(H,H.new_ones(2,1,4),torch.tensor([[[0,0,1,2],[1,2,3,4]]]).expand(2,2,4),
                    valid[:,:4].repeat(2,1),free[:,[0,1,2,3,5]].repeat(2,1))
    b=HW_KAPPA/1.5
    eps=1-(10/12.5)**(1/b)
    delta=10*((1+eps*H.new_tensor([[[-1,1,-1,1]],[[-1,1,1,-1]]]))**(-b)-1)
    L,C=tree.transport(delta)
    low=(H-C).amin((1,2))
    torch.testing.assert_close(low,low.new_tensor([-2.,23-12.5-10*(1+eps)**(-b)]))
    assert ((H-L).amin((1,2))>0).all()
    return low.tolist()


def dag(sol,st):
    return Downstream(sol['H'],sol['Q'],st.top.edge_index,st.top.edge_mask,st.top.free)


def score(st,sol,amount,users):
    projected=st.g.effective_h_min()-(sol['H']-amount).amin(1)
    return projected.masked_fill(~users,-torch.inf)


def diagnose(st,x,y,old,after,flow,L,C):
    # Outcomes are available only during the wide T1 evaluation, never used by forecast.
    users=st.top.free
    before=st.g.effective_h_min()-old['H'].amin(1)
    safe=users&(before<=TOL)
    eligible=safe.any(1)
    actual=score(st,after,0.,safe)
    r=_compute_resistance_coeff(st.co.to_native(y),st.g.lengths,st.g.roughness,st.top.edge_mask)
    def fixed(q):
        return _headloss_and_deriv_q(q,r,st.top.edge_mask)[0]
    res=(fixed(after['Q'])-fixed(old['Q']))*old['Q'].sign()
    Z=flow.transport(res)[1]
    err=(old['H']-after['H']-C-Z).abs().masked_fill(~flow.free,0.)
    valid=~flow.empty.any((1,2))
    if valid.any():
        assert err[valid].max()<1e-6,err[valid].amax()
    p=torch.where(eligible,actual.argmax(1),users.long().argmax(1))
    j=torch.arange(len(y))
    t=after['H'][j,:,p].argmin(1)
    out=dict(actual=actual.amax(1).masked_fill(~eligible,0.),safe_count=safe.sum(1),at=p,
             missing=flow.empty.sum((1,2)),err=err.amax((1,2)),
             fixed=C[j,t,p],last=L[j,t,p],redistribution=Z[j,t,p],
             drop=(old['H']-after['H'])[j,t,p],prior=old['H'][j,t,p]-st.g.effective_h_min()[j,p])
    for name,value in [('L',L),('C',C)]:
        q=score(st,old,value,safe)
        hit=q>TOL
        out[name]=q.amax(1).masked_fill(~eligible,0.)
        out[name+'_p']=q.argmax(1)
        out[name+'_same']=(hit&(actual>TOL)).any(1)
        out[name+'_top']=actual[j,q.argmax(1)]>TOL
        out[name+'_at']=q[j,p].masked_fill(~eligible,0.)
    return out


def old_risk(job,verify):
    i,j=job
    path=RISK/'features'/f'{i}_{j}.npz'
    assert digest(path)==VALID['files'][path.name]
    g,x0,keys=risk.load_batch(i,j)
    st=State(g)
    rows=[]
    dual=0.
    with np.load(path) as f:
        assert list(f['keys'])==[z[0] for z in keys]
        X,margin,past,labels=(f[k] for k in ('X','m','past','depth'))
    for s in (0,1):
        m=model('shared',s)
        actor=m.bind_graph(g,st.top)
        x,h=x0,None
        for t in range(15):
            obs,sol=st.observe(x)
            events=[]
            m.sink=events.append
            try:
                action,h1=actor(obs,st.top,h,st.co,x,x0)
            finally:
                m.sink=None
            proposal=a.propose(x,events[0]['base'],st.co)
            with track_gga_calls() as extra:
                flow=dag(sol,st)
                L,C,delta=flow.forecast(x,proposal,st.co)
                pred={name:score(st,sol,v,st.top.free).amax(1) for name,v in [('C',C),('L',L)]}
                pred.update(missing=flow.empty.sum((1,2)),multi=flow.multi.sum((1,2)))
                if verify:
                    dual=max(dual,flow.dual_test(sol,st.top,delta,C))
                z,minimum,norm=risk.observe_features(st,obs,x,proposal,h)
            assert not extra.total_calls
            assert np.array_equal(z.numpy(),X[s,:,t]),(job,t,'archived inputs')
            assert np.array_equal(minimum.numpy(),margin[s,:,t])
            assert np.array_equal(norm.numpy(),past[s,:,t])
            d=torch.from_numpy(labels[s,:,t])
            for k,(key,level) in enumerate(keys):
                rows.append(dict(key=key,level=level,seed=s,step=t+1,m=float(minimum[k]),
                                 d=float(d[k]),**sa.item(pred,k)))
            use=(minimum>0)&(d<=TOL)
            x=torch.where(use[:,None],proposal,a.propose(x,action,st.co))
            h=h1
    return rows,dual


def first_designs(st, ar, cases, s, x, raw):
    torch.testing.assert_close(ar[s]['S_raw'],raw,rtol=0,atol=1e-10)
    assert torch.equal(x,ar[s]['x'])
    base=a.propose(x,raw,st.co)
    ref=a.propose(x,ar[s]['O_raw'],st.co)
    scale=x.new_tensor([r['info']['scaleS'] for r in cases])
    y=a.propose(x,raw*scale[:,None],st.co)
    out=dict(N=base,T=y)
    for k,sign in [('P',1),('R',-1)]:
        own=(sign*(y-x)).relu()
        goal=(sign*(ref-x)).relu()
        assert (own.sum(1)-goal.sum(1)).abs().max()<1e-11
        goal*=own.sum(1,keepdim=True)/goal.sum(1,keepdim=True)
        same=(goal-own).abs().sum(1)<1e-11
        aligned=torch.where(same[:,None],y,x+sign*goal)
        out[k]=sa.redirect(x,y,aligned,sign)[0]
    assert max((a.tv(x,out[k])-a.tv(x,ref)).abs().max() for k in 'TPR')<1e-8
    return out


def carry(i,verify):
    case=ALLOC/f'block{i}.json'
    block=e.read(case)
    assert digest(case)==FROZEN['hashes'][case.name] and digest(case.with_suffix('.pt'))==block['edges']
    ar=torch.load(case.with_suffix('.pt'),weights_only=True)
    hist=Path(f'scores/full{i}.json')
    assert digest(hist)==OLD['files'][hist.name]
    refs=e.read(hist)['rows']
    old,g,x0,x,_=c.inputs(i)['wide']
    st=State(g)
    rows=[]
    dual=0.
    for s in (0,1):
        cases=[r for r in block['rows'] if r['seed']==s]
        orig=[r for r in refs if r['task']=='wide' and r['seed']==s]
        m=model('shared',s)
        h=a.prefix(m,old,x0,x,st.co,st.top)
        actor=m.bind_graph(g,st.top)
        obs,sol=st.observe(x)
        raw,h1=actor(obs,st.top,h,st.co,x,x)
        assert (h1[:,0,-1]==1).all()
        init=sa.head(st,sol)
        safe=(init>=-TOL)&st.top.free
        designs=first_designs(st,ar,cases,s,x,raw)
        forecasts={}
        with track_gga_calls() as extra:
            flow=dag(sol,st)
            for k,y in designs.items():
                L,C,delta=flow.forecast(x,y,st.co)
                if verify:
                    dual=max(dual,flow.dual_test(sol,st.top,delta,C))
                forecasts[k]=(L,C)
        assert not extra.total_calls
        for k,y in designs.items():
            z,h=y,h1.clone()
            path,new,power,moves=[],[],[],[a.tv(x,y)]
            for t in range(1,16):
                if t==15:
                    state=st.solve(z)
                else:
                    obs,state=st.observe(z)
                gap=(-sa.head(st,state)).relu()
                path.append(gap.amax(1))
                new.append(gap.masked_fill(~safe,0.).amax(1))
                power.append(state['mean_diss_kw'])
                if t==1:
                    targets=diagnose(st,x,y,sol,state,flow,*forecasts[k])
                    torch.testing.assert_close(targets['actual'].relu(),new[0],atol=1.e-9,rtol=0)
                if t<15:
                    act,h=actor(obs,st.top,h,st.co,z,y)
                    update=a.propose(z,act,st.co)
                    moves.append(a.tv(z,update))
                    z=update
            vals={label:torch.stack(v,1) for label,v in [('gap',path),('new',new),('kw',power),('tv',moves)]}
            for j,v in enumerate(cases):
                ref=REF[i,s,j]
                assert v['key']==ref['key']==orig[j]['key']
                data=sa.item(vals,j)
                flags=[p<=TOL for p in data['gap']]
                if k=='N':
                    record=orig[j]['out']['shared']
                    assert max(abs(w-q) for w,q in zip(record['path'],data['gap'],strict=True))<1e-7
                    assert max(abs(w/q-1) for w,q in zip(record['power'],data['kw'],strict=True))<1e-8
                    assert record['clean']==(flags[-1] and max(data['new'])<=TOL)
                    assert record['first']==flags[0] and record['ok']==flags[-1]
                else:
                    tag={'P':'in','R':'out','T':'base'}[k]
                    assert abs(data['gap'][0]-float(ref[tag+'_gap']))<1e-8
                    assert abs(data['new'][0]-float(ref[tag+'_fresh']))<1e-8
                    assert flags[0]==(ref[tag+'_ok']=='True')
                info=sa.item(targets,j)
                if not info['safe_count']:
                    info={k:v if k in ('safe_count','missing','err') else None for k,v in info.items()}
                rows.append(dict(key=v['key'],seed=s,i=i,index=j,head=v['head'],size=v['size'],
                                 panel=v['tag'],arm=k,net=float(a.tv(x,z)[j]),dag=info,**data))
    return rows,dual


@torch.no_grad()
def run(job,verify=False):
    kind,idx=job
    root=ROOT/kind
    filename=str(idx) if kind=='wide' else f'{idx[0]}_{idx[1]}'
    path=root/(filename+'.json')
    if not verify and path.exists():
        assert e.read(path)['stamp']==STAMP
        return
    tic=time.monotonic()
    with track_gga_calls() as calls:
        if kind=='wide':
            rows,dual=carry(idx,verify)
            # c.inputs reconstructs the archived task thresholds with two solves.
            assert len(rows)==64 and calls.nominal_calls==2+2*(6+4*15)
        else:
            rows,dual=old_risk(idx,verify)
            assert len(rows)==720 and calls.nominal_calls==calls.other_calls==30
    assert not calls.n1_calls
    record=dict(stamp=STAMP,rows=rows,dual=dual,calls=calls.to_dict(),seconds=time.monotonic()-tic)
    if not verify:
        write_result(path,record)
    print(kind,filename,len(rows),round(record['seconds'],2),dual,flush=True)
    return dict(kind=kind,name=filename,n=len(rows),dual=dual,calls=calls.to_dict())


if __name__=='__main__':
    setup()
    mode=sys.argv[1]
    if mode=='gate':
        tree=tree_gate()
        checks=[run(job,True) for job in [('wide',0),('wide',86),('risk',VAL[0]),('risk',VAL[-1])]]
        write_result(ROOT/'gate.json',dict(tree=tree,stamp=STAMP,checks=checks))
        print('VERIFIED',tree,digest(ROOT/'gate.json'))
    elif mode=='run':
        assert e.read(ROOT/'gate.json')['stamp']==STAMP
        for name in ('wide','risk'):
            (ROOT/name).mkdir(exist_ok=True)
        jobs=[('wide',j) for j in sa.JOBS]+[('risk',j) for j in VAL]
        with get_context('fork').Pool(16) as pool:
            pool.map(run,jobs,chunksize=1)
        print('COMPLETED',len(jobs),flush=True)
    else:
        raise ValueError(mode)
