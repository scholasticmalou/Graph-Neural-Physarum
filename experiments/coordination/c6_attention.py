"""C6 single-backbone comparison; run with the signed C3 directory as cwd."""
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch import nn
from experiments.coordination.audit_marginal import inputs,model
from experiments.coordination.policy_c3 import mv,loss_parts
from experiments.coordination.refresh_policy import Refresh
from experiments.coordination.response_price import credit
from experiments.coordination.delayed import relay
from experiments.coordination.c3_opportunity import factors
from experiments.coordination.train_c3 import dataset,initial_hash
from experiments.coordination.prepare_c3 import digest
from c5_sync import settle,roll

ROOT=Path(__file__).resolve().parent
MODES=('base','scalar','sets','ask','listen','both')
EPOCHS=6


class Message(nn.Module):
    """One pair of low-rank scores; switch only normalization and pooling."""
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.obj=nn.Linear(5,12)
        self.res=nn.Linear(6,12)
        self.edge=nn.Linear(2,3,bias=False)
        self.out=nn.Sequential(nn.Linear(10,16),nn.SiLU(),nn.Linear(16,1,bias=False))
        nn.init.zeros_(self.out[-1].weight)

    @staticmethod
    def choose(t,valid,axis):
        # One zero-logit null option, including rows with no admissible links.
        q=t.masked_fill(~valid,-torch.inf)
        null=torch.zeros_like(q.narrow(axis,0,1))
        return torch.cat((q,null),axis).softmax(axis).narrow(axis,0,q.size(axis))

    def forward(self,obj,res,edges,need):
        valid=edges[...,0]!=0
        if self.mode=='scalar':
            w=need[:,:,None]*valid
            mass=w.sum(1)
            mean=torch.bmm(w.transpose(1,2),obj)/(1+mass[...,None])
            edge=(w[...,None]*edges).sum(1)/(1+mass[...,None])
            agg=(self.obj(mean)*self.res(res)).view(*res.shape[:2],3,4).sum(-1)/2+self.edge(edge)
            summary=torch.cat((mass.log1p().unsqueeze(-1),agg*mass[...,None]/(1+mass[...,None])),-1)
        else:
            q=self.obj(obj).chunk(3,2)
            k=self.res(res).chunk(3,2)
            e=self.edge(edges).unbind(-1)
            t,v,b=[torch.bmm(u,z.transpose(1,2))/2+p for u,z,p in zip(q,k,e)]
            first=self.mode in ('ask','both')
            second=self.mode in ('listen','both')
            count=valid.sum(2,True).to(obj)
            # Comparable uniform weights at zero scores. No learned threshold.
            sender=self.choose(t,valid,2) if first else 2*t.sigmoid()*valid/(1+count)
            req=need[:,:,None]*sender
            mass=req.sum(1)
            logit=b+torch.log1p(req)
            live=valid & (need[:,:,None]>0)
            receive=self.choose(logit,live,1)*(1+live.sum(1,True)) if second else 2*logit.sigmoid()
            paid=req*receive
            summary=torch.stack((mass.log1p(),(req*v.tanh()).sum(1),
                                 paid.sum(1),(paid*v.tanh()).sum(1)),2)
        return self.out(torch.cat((res,summary),2)).squeeze(2)-self.out(
            torch.cat((res,torch.zeros_like(summary)),2)).squeeze(2)


def build(seed,mode,device,lock):
    torch.manual_seed(731+seed)
    net=model(seed,device,lock)
    net.requires_grad_(False)
    net.read.requires_grad_(True)
    if mode!='base':
        net.message=Message(mode).double().to(device)
    return net


def sat(t):
    return t/(1+t.abs())


def forward(net,h,x,steps=15,trace=False,shift=False):
    s=Refresh(h)
    cross=s.u[...,None]*s.cross[:,:50]
    hidden,last,prior=None,x.new_zeros(len(x),50),None
    obs=s.observe(x)
    rates,positions=[obs[1]],[x]
    for _ in range(steps):
        cap,plan,z=factors(s,x,obs)
        m=obs[2]
        required=s.u*obs[0][:,:50]
        price=(-(m+z)/.01).softmax(1)+credit(m,z,required)+relay(m,z,required,last)
        b=mv(s.k.transpose(1,2),price)
        score,hidden=net(s.inputs(x,obs,plan,b),hidden)
        if hasattr(net,'message'):
            trend=0*m if prior is None else m-prior
            need=sat(price)
            obj=torch.stack((sat(m*10),sat(trend*10),sat((m+z)*10),sat(z*10),need),2)
            room=torch.cat(((m+mv(cross,cap)).relu(),x[:,50:]),1)
            cost=s.direct/(obs[0]+s.direct*x)
            res=torch.stack((x,cap,room,sat(cost*room),sat(-b),score.sigmoid()),2)
            edges=torch.stack((sat(-s.k),sat(s.k*plan[0][:,None,:]*10)),3)
            if shift:
                obj,need=obj.roll(1,1),need.roll(1,1)
            score=score+net.message(obj,res,edges,need)
        prior=m
        use=score.sigmoid()
        x,g=settle(x,m,cross,use,'B')
        last=(g*use*(-b).relu())[:,:50]
        obs=s.observe(x)
        rates.append(obs[1])
        if trace:
            positions.append(x)
    if trace:
        return torch.stack(positions,1)
    return torch.stack(rates,1)


def optimizer(net):
    groups=[dict(params=net.read.parameters(),lr=.0003)]
    if hasattr(net,'message'):
        groups.append(dict(params=net.message.parameters(),lr=.003))
    return torch.optim.Adam(groups)


def gate(device,lock):
    h,ids,x=dataset('train',device)
    h,x=h[ids[:8]],x[:8]
    original=roll(h,x,model(0,device,lock),'B',1,'net')
    log={}
    for mode in MODES:
        net=build(0,mode,device,lock)
        opt=optimizer(net)
        with torch.no_grad():
            assert torch.equal(forward(net,h,x,trace=True),original)
        grad=[]
        for j in range(2):
            opt.zero_grad(set_to_none=True)
            loss_parts(forward(net,h,x)).sum().backward()
            assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters() if p.requires_grad)
            if mode!='base':
                g=net.message.out[-1].weight if j==0 else net.message.obj.weight
                grad.append(g.grad.norm().item())
                assert grad[-1]>0
                if j:
                    assert net.message.res.weight.grad.norm()>0 and net.message.edge.weight.grad.norm()>0
            opt.step()
        if mode!='base':
            with torch.no_grad():
                t=lambda *shape:torch.randn(*shape,dtype=torch.double,device=device)
                o,r,e=t(3,7,5),t(3,12,6),t(3,7,12,2)
                w=t(3,7).sigmoid()
                perm=torch.randperm(7,device=device)
                ind=torch.randperm(12,device=device)
                f=net.message
                torch.testing.assert_close(f(o,r,e,w)[:,ind],f(o[:,perm],r[:,ind],e[:,perm][:,:,ind],w[:,perm]))
                assert f(o,r,e,w*0).abs().max()==0
                assert f(o,r,e*0,w).abs().max()==0
        log[mode]=grad
    return log

def fit(seed,mode,train,lock):
    gate_info=json.loads((ROOT/'gate.json').read_text())
    assert gate_info['code']==digest(Path(__file__))
    h,ids,p=train
    net=build(seed,mode,'cuda',lock)
    opt=optimizer(net)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS-1)
    rng=np.random.default_rng(1731100+seed)
    order=np.stack([rng.permutation(len(ids)) for _ in range(EPOCHS)])
    config=dict(seed=seed,mode=mode,order=digest(order.tobytes()),init=initial_hash(net),
                params=sum(q.numel() for q in net.parameters() if q.requires_grad),
                code=gate_info['code'],gpu=os.environ['CUDA_VISIBLE_DEVICES'])
    dst=ROOT/f'{mode}_{seed}.pt'
    rows=[]
    if dst.exists():
        prev=torch.load(dst,map_location='cuda',weights_only=True)
        assert prev['config']==config
        net.load_state_dict(prev['net'])
        opt.load_state_dict(prev['opt'])
        rows=prev['rows']
    for epoch in range(len(rows),EPOCHS):
        factor=.1+.9*(1+np.cos(np.pi*epoch/(EPOCHS-1)))/2
        for group,rate in zip(opt.param_groups,(.0003,.003)):
            group['lr']=float(rate*factor)
        start=time.perf_counter()
        losses=[]
        for idx in torch.as_tensor(order[epoch],device='cuda').split(96):
            opt.zero_grad(set_to_none=True)
            loss=loss_parts(forward(net,h[ids[idx]],p[idx]))
            loss.sum().backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
        means=torch.stack(losses).mean(0).tolist()
        row=dict(epoch=epoch+1,n=len(losses),loss=means,seconds=time.perf_counter()-start,
                 peak=torch.cuda.max_memory_allocated())
        rows.append(row)
        tmp=dst.with_suffix('.tmp')
        torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),config=config,rows=rows),tmp)
        tmp.replace(dst)
        print(mode,seed,row,flush=True)
    dst.with_suffix('.json').write_text(json.dumps(dict(config=config,rows=rows,sha=digest(dst))))


@torch.no_grad()
def evaluate(lock):
    batch=np.load("held/draws.npz")
    bank=torch.from_numpy(batch["h"]).cuda()
    ids=torch.from_numpy(batch["ids"]).cuda()
    p=torch.from_numpy(batch["p"]).cuda()
    jobs={}
    for seed in range(2):
        for mode in MODES:
            path=ROOT/f'{mode}_{seed}.pt'
            record=json.loads(path.with_suffix('.json').read_text())
            assert len(record["rows"])==EPOCHS and digest(path)==record["sha"]
            jobs[mode,seed]=path
    for (mode,seed),path in jobs.items():
        net=build(seed,mode,'cuda',lock)
        net.load_state_dict(torch.load(path,map_location='cuda',weights_only=True)['net'])
        for shift in ([False,True] if mode not in ('base','scalar') else [False]):
            start=time.perf_counter()
            power=torch.cat([forward(net,bank[ids[j]],p[j],trace=True,shift=shift)
                             for j in torch.arange(len(ids),device='cuda').split(128)]).cpu().numpy()
            print(mode,seed,shift,time.perf_counter()-start,flush=True)
            np.savez_compressed(ROOT/(path.stem+('_shift' if shift else '')+'.npz'),p=power)


if __name__=='__main__':
    torch.set_num_threads(1)
    lock=inputs()
    task=sys.argv[1]
    if task=='gate':
        report={device:gate(device,lock) for device in ('cpu','cuda')}
        report.update(code=digest(Path(__file__)),source=digest(Path('held/lock.json')))
        print(report)
        (ROOT/'gate.json').write_text(json.dumps(report,indent=2))
    elif task=='train':
        train=dataset('train','cuda')
        for mode in MODES:
            fit(int(sys.argv[2]),mode,train,lock)
    elif task=='eval':
        evaluate(lock)
    else:
        raise ValueError(task)
