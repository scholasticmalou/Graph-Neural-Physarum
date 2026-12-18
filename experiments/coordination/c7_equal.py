"""C7: restrict only the residual to changes at equal pre-limit B mass."""
from pathlib import Path
import json
import time
import sys

import numpy as np
import torch
import c6_attention as c

ROOT=Path(__file__).resolve().parent
ARMS=('sets_free','both_free','sets_equal','both_equal')


def mass(logits,x,m,f,cap):
    a=logits.sigmoid()
    n=m.size(1)
    room=(m+c.mv(f,a*cap)).relu().minimum(x[:,:n])
    return (a[:,:n]*room).sum(1,True)+(a[:,n:]*x[:,n:]).sum(1,True)


def equalize(base,delta,x,m,f,cap):
    target=mass(base,x,m,f,cap)
    with torch.no_grad():
        lo,hi=delta.amin(1,True),delta.amax(1,True)
        for _ in range(40):
            middle=.5*(lo+hi)
            under=mass(base+(delta-middle),x,m,f,cap)<target
            hi,lo=torch.where(under,middle,hi),torch.where(under,lo,middle)
        offset=(lo+hi)*.5
        a=(base+(delta-offset)).sigmoid()
        slope=a*(1-a)
        n=m.size(1)
        room=m+c.mv(f,a*cap)
        dr=c.mv(f,slope*cap)*((room>0)&(room<x[:,:n]))
        den=(slope[:,:n]*room.relu().minimum(x[:,:n])+a[:,:n]*dr).sum(1,True)
        den=den+(slope[:,n:]*x[:,n:]).sum(1,True)
    # The zero-valued difference has the IFT derivative, including state and target.
    residual=mass(base+(delta-offset),x,m,f,cap)-target
    adjust=offset+(residual-residual.detach())/den.clamp_min(1e-14)
    return base+torch.where(den>1e-14,delta-adjust,0.)


def policy(seed,arm,device,lock):
    net=c.build(seed,arm.split('_')[0],device,lock)
    net.read.requires_grad_(False)
    return net


def forward(net,h,x,eq,mode='normal',trace=False):
    s=c.Refresh(h)
    cross=s.u[...,None]*s.cross[:,:50]
    hidden,last,prior=None,x.new_zeros(len(x),50),None
    obs=s.observe(x)
    rates,positions,logs=[obs[1]],[x],[]
    for _ in range(15):
        cap,plan,z=c.factors(s,x,obs)
        m=obs[2]
        required=s.u*obs[0][:,:50]
        price=(-(m+z)/.01).softmax(1)+c.credit(m,z,required)+c.relay(m,z,required,last)
        b=c.mv(s.k.transpose(1,2),price)
        base,hidden=net(s.inputs(x,obs,plan,b),hidden)
        trend=0*m if prior is None else m-prior
        need=c.sat(price)
        obj=torch.stack((c.sat(m*10),c.sat(trend*10),c.sat((m+z)*10),c.sat(z*10),need),2)
        room=torch.cat(((m+c.mv(cross,cap)).relu(),x[:,50:]),1)
        cost=s.direct/(obs[0]+s.direct*x)
        res=torch.stack((x,cap,room,c.sat(cost*room),c.sat(-b),base.sigmoid()),2)
        edges=torch.stack((c.sat(-s.k),c.sat(s.k*plan[0][:,None,:]*10)),3)
        if mode=='shift':
            obj,need=obj.roll(1,1),need.roll(1,1)
        delta=net.message(obj,res,edges,need)
        if mode=='mute':
            delta=delta*0
        logits=equalize(base,delta,x,m,cross,cap) if eq else base+delta
        use=logits.sigmoid()
        y,g=c.settle(x,m,cross,use,'B')
        if trace:
            ref,_=c.settle(x,m,cross,base.sigmoid(),'B')
            gap=(ref-y).sum(1).abs()
            redistributed=((ref-y).abs().sum(1)-gap).clamp_min(0.)*.5
            logs.append(torch.stack((gap,redistributed,(x-y).sum(1),
                        (base.argmax(1)!=logits.argmax(1)).double(),
                        (mass(base,x,m,cross,cap)-mass(logits,x,m,cross,cap)).abs()[:,0]),1))
            positions.append(y)
        x,prior=y,m
        last=(g*use*(-b).relu())[:,:50]
        obs=s.observe(x)
        rates.append(obs[1])
    if trace:
        return torch.stack(positions,1),torch.stack(logs,1)
    return torch.stack(rates,1)


def gate(device,lock):
    torch.manual_seed(705)
    def rand(*size):
        return torch.rand(*size,device=device,dtype=torch.double)
    base,delta=rand(3,6),rand(3,6)
    x,m,f=1+rand(3,6),.2+rand(3,3)*.1,rand(3,3,6)*.04
    def fn(l,d,x,m,f):
        return equalize(l,d,x,m,f,torch.cat((m.relu(),x[:,3:]),1))
    args=tuple(v.requires_grad_() for v in (base,delta,x,m,f))
    assert torch.autograd.gradcheck(fn,args,fast_mode=True,eps=1.e-5,atol=1.e-6,rtol=1.e-4)
    torch.testing.assert_close(fn(*args),fn(base,delta+3,x,m,f))
    torch.testing.assert_close(fn(base,0*delta+2,x,m,f),base)
    assert torch.equal(fn(base,delta,x*0,m*0,f),base)
    h,ids,p=c.dataset('train',device)
    h,x=h[ids[:16]],p[:16]
    tests={}
    for arm in ARMS:
        net=policy(0,arm,device,lock)
        eq=arm.endswith('equal')
        with torch.no_grad():
            path,_=forward(net,h,x,eq,trace=True)
            assert torch.equal(path,c.roll(h,x,net,'B',1,'net'))
        opt=torch.optim.Adam(net.message.parameters(),lr=.003)
        norms=[]
        for j in range(2):
            opt.zero_grad(set_to_none=True)
            c.loss_parts(forward(net,h,x,eq)).sum().backward()
            norm=torch.nn.utils.clip_grad_norm_(net.message.parameters(),1.,error_if_nonfinite=True)
            assert norm>0 and all(v.grad is None for v in net.read.parameters())
            norms.append(float(norm))
            opt.step()
        with torch.no_grad():
            _,audit=forward(net,h,x,eq,trace=True)
            assert audit[:,:,1].max()>0 and audit[:,:,2].max()>9.9999
            if eq:
                assert audit[:,:,[0,4]].max()<1.e-9
            tests[arm]=[norms,float(audit[:,:,0].max())]
    return tests

def fit(lock,seed,arm,data,signature):
    bank,ids,p=data
    net=policy(seed,arm,'cuda',lock)
    opt=torch.optim.Adam(net.message.parameters(),lr=.003)
    rng=np.random.default_rng(1731100+seed)
    order=np.stack([rng.permutation(len(ids)) for _ in range(6)])
    cfg=dict(seed=seed,arm=arm,order=c.digest(order.tobytes()),init=c.initial_hash(net),code=signature)
    prev=json.loads((c.ROOT/f'both_{seed}.json').read_text())['config']
    assert all(cfg[k]==prev[k] for k in ('order','init'))
    dst=ROOT/f'{arm}_{seed}.pt'
    rows=[]
    if dst.exists():
        ck=torch.load(dst,map_location='cuda',weights_only=True)
        assert ck['cfg']==cfg
        net.load_state_dict(ck['net'])
        opt.load_state_dict(ck['opt'])
        rows=ck['rows']
    for epoch in range(len(rows),6):
        opt.param_groups[0]['lr']=float(.003*(.1+.9*(1+np.cos(np.pi*epoch/5))/2))
        start=time.perf_counter()
        losses=[]
        for idx in torch.as_tensor(order[epoch],device='cuda').split(96):
            opt.zero_grad(set_to_none=True)
            loss=c.loss_parts(forward(net,bank[ids[idx]],p[idx],arm.endswith('equal')))
            loss.sum().backward()
            torch.nn.utils.clip_grad_norm_(net.message.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
        vals=torch.stack(losses).mean(0).tolist()
        assert np.isfinite(vals).all() and len(losses)==21
        rows.append(dict(epoch=epoch+1,loss=vals,seconds=time.perf_counter()-start))
        tmp=dst.with_suffix('.tmp')
        torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),rows=rows,cfg=cfg),tmp)
        tmp.replace(dst)
        print(arm,seed,rows[-1],flush=True)
    dst.with_suffix('.json').write_text(json.dumps(dict(cfg=cfg,rows=rows,sha=c.digest(dst))))


if __name__=='__main__':
    torch.set_num_threads(1)
    lock=c.inputs()
    sig=[c.digest(Path(p)) for p in (__file__,c.__file__,sys.modules['c5_sync'].__file__)]
    if sys.argv[1]=='gate':
        result={dev:gate(dev,lock) for dev in ('cpu','cuda')}
        print(result)
        (ROOT/'gate.json').write_text(json.dumps(dict(sig=sig,result=result)))
    elif sys.argv[1]=='train':
        assert json.loads((ROOT/'gate.json').read_text())['sig']==sig
        data=c.dataset('train','cuda')
        for arm in ARMS:
            fit(lock,int(sys.argv[2]),arm,data,sig)
