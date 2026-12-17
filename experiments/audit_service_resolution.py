"""Frozen S on hydraulically equivalent serial subdivisions. Run via service_gates_lab.sh."""
from collections import Counter
from dataclasses import replace, dataclass
from multiprocessing import get_context
from pathlib import Path
import sys
import time

import torch
from torch.nn import functional as F
from evaluate_service_gates import a,c,e,model,State,setup,digest,write_result,track_gga_calls
from src.genfp_global_service import service_features
from src.genfp_service_paths import signals
from src.physical_observables import PreparedTopology, observe, PERTURB_DIM
from src.hanoi_hydraulics import HW_KAPPA

ROOT=Path(__file__).resolve().parent
NAME='GENFP_SERVICE_RESOLUTION_2026-12-13'
OLD=Path('GENFP_RETAIN_AUTHORITY_2026-12-13.json')
assert digest(OLD)=='515db6392c2c7665fde08882af3c5a906a1ce06f067d3779899ec1e4471600da'
INDEX=e.read(OLD)
assert INDEX['lock']==digest(Path('locked.json'))
PANEL=e.read(Path('holdout/seal.json'))
STAMP=dict(code=digest(Path(__file__)),shared=INDEX['lock'],plan=digest(ROOT/(NAME+'.md')),
           panel=digest(Path('holdout/seal.json')))
TOL=e.TOL


def split_graph(g,k):
    """Keep original node indices, append internal nodes grouped by parent edge."""
    b,_,m=g.edge_index.shape
    n=g.num_nodes
    assert g.elevations is None and g.d_ref is None
    a0,b0=g.edge_index.unbind(1)
    mid=n+torch.arange(m*(k-1)).reshape(1,m,k-1).expand(b,-1,-1)
    chain=torch.cat((a0[...,None],mid,b0[...,None]),2)
    edges=torch.stack((chain[:,:,:-1],chain[:,:,1:]),1).flatten(2)
    def expand(val):
        return val.repeat_interleave(k,dim=-1)
    def extra(val):
        return F.pad(val,(0,m*(k-1)))
    mask=expand(g.edge_mask)
    node=torch.cat((g.node_mask,g.edge_mask.repeat_interleave(k-1,1)),1)
    fixed=extra(g.effective_res_mask())
    h=g.effective_h_min()
    low=h.masked_fill(~(g.node_mask&~g.effective_res_mask()),torch.inf).amin(1)
    threshold=torch.cat((h,low[:,None].expand(-1,m*(k-1))),1)
    coords=None
    if g.coords is not None:
        row=torch.arange(b)[:,None]
        u,v=g.coords[row,a0],g.coords[row,b0]
        r=torch.arange(1,k,dtype=u.dtype)/k
        points=u[:,:,None,:]+(v-u)[:,:,None,:]*r[None,None,:,None]
        coords=torch.cat((g.coords,points.flatten(1,2)),1)
    return replace(g,edge_index=edges.masked_fill(~mask[:,None],0),
        lengths=expand(g.lengths)/k,roughness=expand(g.roughness),
        demands=extra(g.demands),node_mask=node,edge_mask=mask,
        non_bridge_mask=expand(g.non_bridge_mask),coords=coords,res_mask=fixed,
        res_heads_node=extra(g.effective_res_heads()),h_min_node=threshold)


def lift(x,k):
    return x.repeat_interleave(k,1)/k


def aggregate(x,k):
    return x.unflatten(1,(-1,k)).sum(2)


@dataclass(frozen=True)
class DecisionTopology(PreparedTopology):
    served: torch.Tensor

    @property
    def free(self):
        return self.served


class Site(State):
    def __init__(self,g,original=None):
        super().__init__(g)
        self.n=g.num_nodes if original is None else original
        self.virtual=self.top.node_mask & (torch.arange(g.num_nodes)>=self.n)[None]
        self.users=self.top.free & ~self.virtual
        self.decision=DecisionTopology(**vars(self.top),served=self.users)
        assert self.users.any(1).all() and not (self.virtual&self.top.fixed).any()
        assert not g.demands.masked_select(self.virtual[:,None]).any()

    def observations(self,x,full=False):
        if full:
            raw,sol=self.observe(x)
        else:
            saved=[]
            raw=observe(x,self.co,self.g,self.top,perturb=False,encoding='bounded',
                        pressure='zero',keep_hydraulic_pair=True,hydraulic_sink=saved.append)
            raw=replace(raw,edge=F.pad(raw.edge,(0,PERTURB_DIM)))
            sol,=saved
        if self.n<self.g.num_nodes:
            H,Q,m=raw.service_state
            node=raw.node.clone()
            node[:,:,0:2].masked_fill_(self.virtual[...,None],0.)
            # No local pressure target or source. Keep zero-demand and graph features.
            raw=replace(raw,node=node,service_margin=raw.service_margin.masked_fill(self.virtual,0.),
                        service_state=(H,Q,m.masked_fill(self.virtual[:,None],1.)))
        return raw,sol

    def room(self,sol):
        return (sol['H'].amin(1)-self.g.effective_h_min()).masked_fill(~self.users,torch.inf)

    def summary(self,obs):
        return service_features(obs.service_margin,self.users)

    def step(self,m,bound,obs,x,h):
        # The graph summary sees only original users. Paths pass through all hydraulic junctions.
        hook=None
        if self.n<self.g.num_nodes:
            hook=m.paths.register_forward_pre_hook(lambda module,args:(args[0],self.top))
        logs=[]
        m.sink=logs.append
        try:
            act,h1=bound(obs,self.decision,h,self.co,x,x)
        finally:
            m.sink=None
            if hook is not None:
                hook.remove()
        return act,h1,logs[0]


def prefix(m,old,x0,x,n):
    if old is None:
        return None
    site=Site(old,n)
    actor=m.bind_graph(old,site.top)
    h=None
    for j in range(5):
        z=x0+(x-x0)*(j/5.)
        obs,_=site.observations(z)
        _,h,_=site.step(m,actor,obs,z,h)
    return h


def rollout(m,batch,k=1,mode='base',ref=None,verify=False,keep=False):
    old,g,x0,x,_=batch
    n=g.num_nodes
    if k>1:
        g=split_graph(g,k)
        if old is not None:
            old=replace(g,h_min_node=F.pad(old.effective_h_min(),(0,g.num_nodes-n),
                                value=30.))
            # The original loose graph has no node-specific service thresholds.
            assert (old.effective_h_min()[:,:n]==30.).all()
        x0,x=lift(x0,k),lift(x,k)
    st=Site(g,n)
    actor=m.bind_graph(g,st.top)
    h=prefix(m,old,x0,x,n)
    init=x
    levels=[]
    powers=[]
    arrivals=[]
    moves=[]
    gate=[]
    capture=dict(points=[x],logits=[],sols={},st=st)
    extra={}
    for t in range(16):
        if t<15:
            obs,sol=st.observations(x)
        else:
            sol=st.solve(x)
        if keep and t in (0,1,15):
            capture['sols'][t]=sol
        room=st.room(sol)
        levels.append(room.amin(1))
        powers.append(sol['mean_diss_kw'])
        if t==0:
            safe=(room>=-TOL)&st.users
        arrivals.append((room<-TOL).logical_and(safe).any(1))
        if t==15:
            break
        raw,h1,log=st.step(m,actor,obs,x,h)
        if verify and t==0:
            complete,_=st.observations(x,True)
            other,v,_=st.step(m,actor,complete,x,h)
            torch.testing.assert_close(raw,other,rtol=0,atol=1e-11)
            torch.testing.assert_close(h1,v,rtol=0,atol=1e-11)
        if keep:
            capture['logits'].append(raw)
        if t==0:
            if keep:
                capture.update(h0=h,obs=obs)
            extra['initial_gate']=log['gate']
            if ref is not None and mode=='tied':
                same=None if ref['h0'] is None else ref['h0'].repeat_interleave(k,1)
                u=st.step(m,actor,obs,x,same)[0]
                node=obs.node.clone()
                node[:,:n,2]=ref['obs'].node[:,:,2]
                q=st.step(m,actor,replace(obs,node=node),x,same)[0]
                for tag,z in [('own',raw),('same_h',u),('same_demand',q)]:
                    avg=aggregate(z,k)/k
                    jump=a.propose(ref['points'][0],avg,ref['st'].co)
                    extra[tag]=a.tv(jump,ref['points'][1])
                extra['segment_score_range']=(raw.unflatten(1,(-1,k)).amax(2)-
                    raw.unflatten(1,(-1,k)).amin(2)).amax(1)
        if mode=='tied':
            raw=(aggregate(raw,k)/k).repeat_interleave(k,1)
        y=a.propose(x,raw,st.co)
        st.co.require_feasible(y)
        gate.append(log['gate'])
        moves.append(a.tv(x,y))
        x,h=y,h1
        if keep:
            capture['points'].append(x)
        if ref is not None and t==0:
            extra['first_delta']=a.tv(aggregate(x,k),ref['points'][1])
    if ref is not None:
        collapsed=aggregate(x,k)
        extra['drift']=a.tv(collapsed,ref['points'][-1])
        coarse=ref['st']
        if mode=='free':
            flat=coarse.solve(collapsed)
            extra['flat_power']=flat['mean_diss_kw']
            extra['flat_room']=coarse.room(flat).amin(1)
            d=st.co.to_native(x).masked_fill(~st.top.edge_mask,1.)
            dp=coarse.co.to_native(collapsed).masked_fill(~coarse.top.edge_mask,1.)
            ratio=(aggregate(d**(-HW_KAPPA),k)/k)*dp**HW_KAPPA
            assert ratio.min()>=1-1e-8
            extra['resistance_max']=ratio.amax(1)
            extra['resistance_mean']=(ratio*collapsed).sum(1)
        else:
            assert (x-lift(collapsed,k)).abs().max()<1e-10
    extra.update(room=torch.stack(levels,1),power=torch.stack(powers,1),
                 new=torch.stack(arrivals,1),gate=torch.stack(gate,1),moves=torch.stack(moves,1),
                 net=a.tv(x,init))
    return [{key:val[j].tolist() for key,val in extra.items()} for j in range(len(x))],capture


def fidelity(ref,k):
    st0=ref['st']
    g=split_graph(st0.g,k)
    st=Site(g,st0.g.num_nodes)
    x=lift(ref['points'][0],k)
    assert torch.equal(st.users[:,:st.n],st0.users)
    checks=Counter()
    for t in range(16):
        ideal=lift(ref['points'][t],k)
        checks['share']=max(checks['share'],float((ideal-x).abs().max()))
        if t in (0,1,15):
            if t==0:
                obs,sol=st.observations(x)
                checks['summary']=float((st.summary(obs)-st0.summary(ref['obs'])).abs().max())
                _,u=signals(ref['obs'].service_state,st0.top,'both')
                source,v=signals(obs.service_state,st.top,'both')
                assert not source[st.virtual].any()
                checks['paths']=float((v-u.repeat_interleave(k,1)).abs().max())
            else:
                sol=st.solve(x)
            orig=ref['sols'][t]
            checks['head']=max(checks['head'],float((sol['H'][:,:,:st.n]-orig['H']).abs().max()))
            checks['flow']=max(checks['flow'],float((sol['Q']-orig['Q'].repeat_interleave(k,2)).abs().max()))
            checks['power']=max(checks['power'],float((sol['mean_diss_kw']/orig['mean_diss_kw']-1).abs().max()))
        if t<15:
            x=a.propose(x,ref['logits'][t].repeat_interleave(k,1),st.co)
    assert checks['share']<1e-10 and checks['head']<1e-5,checks
    assert checks['flow']<1e-7 and checks['power']<1e-7,checks
    assert checks['summary']<1e-6 and checks['paths']<1e-6,checks
    return checks


def run_item(i,trial=False):
    path=ROOT/'resolution'/f'{i}.json'
    if path.exists() and not trial:
        assert e.read(path)['stamp']==STAMP
        return
    start=time.monotonic()
    src=Path(f'scores/full{i}.json')
    assert digest(src)==INDEX['files'][src.name]
    rows=e.read(src)['rows']
    cases=c.inputs(i)
    out=[]
    checks=Counter()
    with track_gga_calls() as calls,torch.no_grad():
        for task,batch in cases.items():
            if task=='loose':
                continue
            for s in (0,1):
                m=model('shared',s)
                prev=[v for v in rows if v['task']==task and v['seed']==s]
                native,ref=rollout(m,batch,verify=trial,keep=True)
                tests={'base':native}
                for r,v in zip(native,prev,strict=True):
                    z=v['out']['shared']
                    gap=[max(0.,-w) for w in r['room'][1:]]
                    assert max(abs(g-h) for g,h in zip(gap,z['path'][-15:],strict=True))<1e-7
                    assert abs(r['power'][-1]/z['diss']-1.)<1e-8
                    assert (gap[-1]<=TOL)==z['ok']
                for k in (2,4):
                    checks |= fidelity(ref,k)
                    for label in ('tied','free'):
                        tests[label+str(k)]=rollout(m,batch,k,label,ref,trial)[0]
                for j,rec in enumerate(prev):
                    assert rec['index']==j
                    out.append(dict(task=task,key=rec['key'],index=j,seed=s,i=i,head=rec['head'],size=rec['size'],
                                n=int(batch[1].node_mask[j].sum()),pipes=int(batch[1].edge_mask[j].sum()),
                                arms={k:v[j] for k,v in tests.items()}))
    record=dict(stamp=STAMP,checks=checks,rows=out,calls=calls.to_dict(),seconds=time.monotonic()-start)
    if not trial:
        write_result(path,record)
    print('checked' if trial else 'done',i,len(out),dict(checks),round(record['seconds'],2),flush=True)
    return dict(i=i,checks=checks,n=len(out))


if __name__=='__main__':
    setup()
    mode=sys.argv[1]
    if mode=='gate':
        checks=[run_item(i,True) for i in (80,88,99)]
        write_result(ROOT/'resolution_gate.json',dict(stamp=STAMP,checks=checks))
        print('GATE',digest(ROOT/'resolution_gate.json'))
    elif mode=='run':
        assert e.read(ROOT/'resolution_gate.json')['stamp']==STAMP
        folder=ROOT/'resolution'
        folder.mkdir(exist_ok=True)
        with get_context('fork').Pool(12) as pool:
            pool.map(run_item,range(80,100),chunksize=1)
        files={p.name:digest(p) for p in sorted(folder.glob('*.json'))}
        assert len(files)==20
        write_result(ROOT/'resolution_done.json',dict(stamp=STAMP,files=files))
        print('RESOLUTION',digest(ROOT/'resolution_done.json'))
    else:
        raise ValueError(mode)
