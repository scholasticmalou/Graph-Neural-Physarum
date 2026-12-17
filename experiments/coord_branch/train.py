"""Matched frozen-step training with true nonlinear power and user margins."""
from dataclasses import replace
from pathlib import Path
import math
import sys
from time import perf_counter
import torch

from frozen import (ROOT,CACHE,TASKS,SEAL,SEC,a,e,params,trial,setup,digest,bank,track_gga_calls,
                    write_result,solve_hazen_williams)
from prepare import FEAT,flatten,identity,nnbranch as net
from src.genfp_service_paths import route

ARMS = ('point','coord')
TOL = 1.e-4


def stamp():
    assert e.read(ROOT/'features.json')['stamp']==identity()
    return {p.name:digest(p) for p in (Path(__file__),ROOT/'features.json',ROOT/'frozen.json',
                                       ROOT/'genfp_coord_branch.py')}


def model(mode,seed,device='cpu'):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(6700+seed)
        return net.FunctionalBranch(mode).double().to(device)


def valid(co,features,w):
    co.require_feasible(w,atol=1.e-9)
    y,z,x = (features[k] for k in ('y','z','x'))
    torch.testing.assert_close((y-w).relu(),(y-z).relu(),rtol=0,atol=1.e-10)
    torch.testing.assert_close((w-y).relu().sum(1),(z-y).relu().sum(1),rtol=0,atol=1.e-10)
    v = (w.masked_fill(~co.edge_mask,1.)/x.masked_fill(~co.edge_mask,1.)).log()
    center = (v.amax(1,keepdim=True)+v.amin(1,keepdim=True))*.5
    assert (v-center).abs().max()<=3.+1.e-7
    torch.testing.assert_close(a.propose(x,(v-center).clamp(-3.,3.),co),w,atol=1.e-9,rtol=0.)


def objective(g,co,x,ref):
    sol = solve_hazen_williams(co.to_native(x),g)
    room = sol['H'].amin(1)-g.effective_h_min()
    users = g.node_mask&~g.effective_res_mask()
    deficit = (-room-TOL).relu().masked_fill(~users,0.)
    service = (deficit/.25).log1p().sum(1)
    cost = ((sol['mean_diss_kw']/ref).log()-1.e-10).relu()
    return service,cost


def gate(device):
    setup()
    a.enable_strict_determinism(31)
    ids = torch.arange(3)
    g = bank()[1,'wide'][1].slice(ids.repeat_interleave(15)).to(device)
    co,top = a.ADAPTER.coordinates(g),a.prepare_topology(g)
    q = flatten(torch.load(CACHE/'0_1_wide.pt',weights_only=True),ids)
    q = {k:v.to(device) for k,v in q.items()}
    pack = net.frozen_features(g,top,co,q,store_routes=True)
    assert (pack['gate']>0).any()
    for j,direction in enumerate((False,True)):
        reference = route(pack['stim'],q['flow'],q['pressure'],top.edge_index,top.edge_mask,
                          top.free,downstream=direction)
        restored = (pack['stim'][...,None]*pack['routes'][:,j]).sum(2)
        torch.testing.assert_close(restored,reference,rtol=1.e-10,atol=1.e-10)
    perm = torch.arange(q['flow'].size(-1)-1,-1,-1,device=device)
    other = replace(top,edge_index=top.edge_index.flip(1)[:,:,perm],edge_mask=top.edge_mask[:,perm])
    for j in range(2):
        rr = net.unit_routes(other,-q['flow'][:,:,perm],q['pressure'],bool(j))
        torch.testing.assert_close(rr,pack['routes'][:,j,:,:,perm],atol=1.e-10,rtol=1.e-10)
    empty = net.unit_routes(top,torch.zeros_like(q['flow']),q['pressure'],False)
    assert not empty.any()
    zero = net.frozen_features(g,top,co,{**q,'z':q['y']})
    silent = net.frozen_features(g,top,co,{**q,'margin':torch.ones_like(q['margin']),
                                'dp':torch.zeros_like(q['dp'])})
    assert not silent['gate'].any() and not zero['gate'].any()
    # Finite difference away from clipping ties and an unallocated coordinate at the identity.
    x = torch.tensor([[.4,.3,.25,-.5]],device=device,dtype=torch.double,requires_grad=True)
    lo,hi = torch.zeros_like(x),torch.ones_like(x)
    def fun(z):
        return net._Simplex.apply(z,lo,hi).square().sum()
    v = torch.tensor([[.2,.1,-.7,.5]],device=device,dtype=x.dtype)
    ad = (torch.autograd.grad(fun(x),x)[0]*v).sum()
    fd = (fun(x+1.e-6*v)-fun(x-1.e-6*v))*5.e5
    torch.testing.assert_close(ad,fd,atol=1.e-8,rtol=1.e-8)
    w0 = x.new_tensor([[.7,.3,0.,0.]],requires_grad=True)
    grad = torch.autograd.grad(net._Simplex.apply(w0,lo,hi)[0,2],w0)[0]
    assert grad[0,2]>.5
    seeds = [params(model('point',s)) for s in (0,1)]
    notes = {}
    for arm in ARMS:
        m = model(arm,0,device)
        assert params(m)==seeds[0] and params(model(arm,1,device))==seeds[1]
        assert torch.equal(q['z'],m(pack))
        with torch.no_grad():
            m.score[-1].weight.fill_(.04)
        assert torch.equal(q['y'],m(zero)) and torch.equal(q['z'],m(silent))
        w = m(pack)
        valid(co,pack,w.detach())
        assert (w-q['z']).abs().max()>1.e-10
        with track_gga_calls() as count:
            terms = objective(g,co,w,q['ref_kw'])
            sum(t.mean() for t in terms).backward()
        assert count.total_calls==1 and not count.n1_calls
        norms = [float(v.grad.norm()) for v in m.parameters()]
        assert all(math.isfinite(v) for v in norms) and min(norms)>0
        before = params(m)
        torch.nn.utils.clip_grad_norm_(m.parameters(),a.GRAD_CLIP,error_if_nonfinite=True)
        torch.optim.AdamW(m.parameters(),lr=.0025,weight_decay=a.WEIGHT_DECAY).step()
        assert params(m)!=before
        p2 = {**pack,'features':pack['features'][:,perm],'point':pack['point'][:,:,perm],
              'mix':pack['mix'][:,:,perm][:,:,:,perm]}
        torch.testing.assert_close(m.preference(p2),m.preference(pack)[:,perm],rtol=1.e-9,atol=1.e-9)
        notes[arm]=dict(params=sum(v.numel() for v in m.parameters()),norms=norms)
    assert notes['point']['params']==notes['coord']['params']
    data = dict(stamp=stamp(),seeds=seeds,notes=notes,vjp=float(ad),fd=float(fd.detach()))
    write_result(ROOT/f'gate_{device}.json',data)
    print('GATED',device,data['notes'])


def verified():
    cpu,cuda = [e.read(ROOT/f'gate_{d}.json') for d in ('cpu','cuda')]
    assert cpu['stamp']==cuda['stamp']==stamp()
    assert cpu['seeds']==cuda['seeds']
    return cpu


def train(arm,s):
    setup()
    meta = verified()
    a.enable_strict_determinism(3+100*s)
    out = ROOT/f'{arm}{s}'
    out.mkdir(exist_ok=True)
    stamp0 = meta['stamp']
    joint = e.read(ROOT/'features.json')
    cache = {}
    graphs = bank()
    for h in (0,1):
        for task in TASKS:
            f = FEAT/f'{s}_{h}_{task}.pt'
            assert digest(f)==joint['files'][f.name]['sha']
            data = torch.load(f,weights_only=True)
            if task in ('loose','nominal'):
                assert not data['gate'].any()
            else:
                cache[h,task] = data
    m = model(arm,s)
    init = params(m)
    assert init==meta['seeds'][s]
    opt = torch.optim.AdamW(m.parameters(),lr=.0025,weight_decay=a.WEIGHT_DECAY)
    plan = trial.plan(s)
    assert len(plan)==192
    history = []
    resume = out/'progress.pt'
    if resume.exists():
        obj = torch.load(resume,weights_only=True)
        assert obj['stamp']==stamp0 and obj['init']==init
        history = obj['history']
        m.load_state_dict(obj['state'])
        opt.load_state_dict(obj['opt'])
    for i in range(len(history),len(plan)):
        t0 = perf_counter()
        task,ids,nom,h = plan[i]
        pack = flatten(cache[h,task],ids)
        active = pack['gate'][:,0]>0
        assert active.any()
        g = graphs[h,task][1].slice(ids.repeat_interleave(15)[active])
        co = a.ADAPTER.coordinates(g)
        use = {k:v[active] for k,v in pack.items()}
        for group in opt.param_groups:
            group['lr'] = .00025+.001125*(1+math.cos(math.pi*i/(len(plan)-1)))
        opt.zero_grad(set_to_none=True)
        w = m(use)
        if i==0:
            assert torch.equal(w,use['z'])
        valid(co,use,w.detach())
        with track_gga_calls() as ledger:
            service,power = objective(g,co,w,use['ref_kw'])
            # Uniform frozen-step exposure. Silent samples have constant loss and zero gradient.
            loss = (service+power).sum()/len(active)
            loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(m.parameters(),a.GRAD_CLIP,error_if_nonfinite=True)
        opt.step()
        history.append(dict(i=i,task=task,head=h,ids=ids.tolist(),nom=nom.tolist(),
                     lr=opt.param_groups[0]['lr'],n=int(active.sum()),loss=float(loss.detach()),
                     deficit=float(service.detach().sum()),power=float(power.detach().sum()),
                     grad=float(gn),calls=ledger.to_dict(),seconds=perf_counter()-t0))
        if (i+1)%16==0:
            torch.save(dict(stamp=stamp0,init=init,history=history,state=m.state_dict(),opt=opt.state_dict()),
                       out/'temp.pt')
            (out/'temp.pt').replace(resume)
            write_result(out/'history.json',history)
            print(arm,s,(i+1)//16,sum(r['loss'] for r in history[-16:]),sum(r['seconds'] for r in history),flush=True)
    assert stamp0==stamp() and params(m)!=init
    torch.save(m.state_dict(),out/'e12.pt')
    write_result(out/'done.json',dict(initial=init,state=params(m),file=digest(out/'e12.pt'),
                 history=digest(out/'history.json'),stamp=stamp0))
    print('FINISHED',arm,s)


def lock():
    meta = verified()
    result = {}
    for s in (0,1):
        for mode in ARMS:
            key = mode+str(s)
            folder = ROOT/key
            obj = e.read(folder/'done.json')
            assert meta['stamp']==obj['stamp'] and meta['seeds'][s]==obj['initial']
            assert obj['history']==digest(folder/'history.json') and obj['file']==digest(folder/'e12.pt')
            log = e.read(folder/'history.json')
            assert len(log)==192 and sum(r['grad']>0 for r in log)>0
            original = e.read(SEC/f'sec{s}'/'history.json')
            for row,ref in zip(log,original,strict=True):
                assert all(row[k]==ref[k] for k in ('task','ids','nom','head'))
            if mode=='point':
                matched = log
            else:
                for v,w in zip(matched,log,strict=True):
                    assert all(v[k]==w[k] for k in ('ids','nom','task','head','lr','n'))
                assert log[0]['loss']==matched[0]['loss']
            result[key]=obj
    write_result(ROOT/'locked.json',dict(gates=meta,trials=result))
    print('LOCKED',digest(ROOT/'locked.json'))


if __name__=='__main__':
    if sys.argv[1]=='gate':
        gate(sys.argv[2])
    elif sys.argv[1]=='train':
        train(sys.argv[2],int(sys.argv[3]))
    elif sys.argv[1]=='lock':
        lock()
