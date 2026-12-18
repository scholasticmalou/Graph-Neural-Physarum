"""C8: compress the new branch to one shared function token; keep C7 intact."""
import json
from pathlib import Path
import sys
from unittest.mock import patch
import torch
import numpy as np
import c7_equal as prev
from c7_equal import c,forward
from c8_mask import ROOT

ARMS=('global_equal','constant_equal')
original_policy=prev.policy


def token(obj,edges,need):
    total=need.sum(1,True)
    center=(obj*need[...,None]).sum(1)/total.clamp_min(1.e-16)
    return torch.cat((center,edges.mean((1,2)),need.mean(1,True)),1)


class Shared(c.Message):
    def forward(self,obj,res,edges,need):
        n=obj.shape[1]
        if self.mode=='constant':
            s=self.fixed.expand(len(obj),-1)
        else:
            s=token(obj,edges,need)
        o,e,w=s[:,:5],s[:,5:7],s[:,7:]
        q=self.obj(o)[:,None]*self.res(res)
        t,v,b=(q.reshape(len(o),-1,3,4).sum(3)/2+self.edge(e)[:,None]).unbind(-1)
        # Analytic reduction of n identical rows, retaining both null alternatives.
        share=torch.cat((t,t.new_zeros(len(t),1)),1).softmax(1)[:,:-1]
        req=w*share
        mass=n*req
        logit=b+torch.log1p(req)
        receive=(1+n)/n*torch.sigmoid(logit+float(np.log(n)))
        paid=mass*receive
        summary=torch.stack((mass.log1p(),mass*v.tanh(),paid,paid*v.tanh()),2)
        def read(z):
            return self.out(torch.cat((res,z),2)).squeeze(-1)
        return read(summary)-read(torch.zeros_like(summary))


def make(seed,arm,device,lock):
    net=original_policy(seed,'both_equal',device,lock)
    msg=Shared(arm.split('_')[0]).double().to(device)
    msg.load_state_dict(net.message.state_dict())
    msg.register_buffer('fixed',torch.tensor(json.loads((ROOT/f'fixed{seed}.json').read_text())['token'],
                                               device=device,dtype=torch.double),persistent=False)
    net.message=msg
    assert sum(v.numel() for v in net.parameters() if v.requires_grad)==354
    return net


@torch.no_grad()
def calibrate(seed,lock):
    bank,ids,p=c.dataset('train','cuda')
    net=original_policy(seed,'both_equal','cuda',lock)
    stats=[]
    def collect(mod,args):
        obj,_,e,w=args
        stats.append(token(obj,e,w))
    handle=net.message.register_forward_pre_hook(collect)
    for i,x in zip(ids.split(96),p.split(96)):
        forward(net,bank[i],x,False,trace=True)
    handle.remove()
    all_tokens=torch.cat(stats)
    assert len(all_tokens)==len(p)*15
    (ROOT/f'fixed{seed}.json').write_text(json.dumps(dict(n=len(all_tokens),token=all_tokens.mean(0).tolist())))


def tests(lock,device):
    h,ids,x=c.dataset('train',device)
    h,x=h[ids[:12]],x[:12]
    log={}
    for arm in ARMS:
        net=make(0,arm,device,lock)
        with torch.no_grad():
            y,_=forward(net,h,x,True,trace=True)
            assert torch.equal(y,c.roll(h,x,net,'B',1,'net'))
        opt=torch.optim.Adam(net.message.parameters(),lr=.003)
        norms=[]
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            c.loss_parts(forward(net,h,x,True)).sum().backward()
            norm=torch.nn.utils.clip_grad_norm_(net.message.parameters(),1.,error_if_nonfinite=True)
            assert norm>0
            norms.append(float(norm))
            opt.step()
        # Check against an explicit dense repeated-object forward and VJP.
        dense=c.Message('both').double().to(device)
        dense.load_state_dict(net.message.state_dict())
        def rand(*shape):
            return torch.rand(shape,device=device,dtype=torch.double)
        obj,res,e,w=rand(7,50,5),rand(7,100,6),rand(7,50,100,2),rand(7,50)
        s=token(obj,e,w) if arm==ARMS[0] else net.message.fixed.expand(7,-1)
        a=net.message(obj,res,e,w)
        b=dense(s[:,None,:5].expand_as(obj),res,s[:,None,None,5:7].expand_as(e),s[:,7:].expand_as(w))
        torch.testing.assert_close(a,b,atol=1e-12,rtol=1e-10)
        mult=rand(7,100)
        da=torch.autograd.grad((a*mult).sum(),tuple(net.message.parameters()))
        db=torch.autograd.grad((b*mult).sum(),tuple(dense.parameters()))
        torch.testing.assert_close(da,db,atol=1e-10,rtol=1e-9)
        with torch.no_grad():
            _,audit=forward(net,h,x,True,trace=True)
            assert audit[:,:,[0,4]].max()<1e-9
        log[arm]=dict(norms=norms,err=float((a-b).detach().abs().max()))
    return log


def signature(seed):
    return [c.digest(Path(p)) for p in (__file__,prev.__file__,c.__file__,
            sys.modules["c5_sync"].__file__,ROOT/f"fixed{seed}.json")]


if __name__=='__main__':
    torch.set_num_threads(1)
    lock=c.inputs()
    if sys.argv[1]=='gate':
        for seed in range(2):
            assert (ROOT/f'mask{seed}.npz').exists()
            calibrate(seed,lock)
        report={device:tests(lock,device) for device in ('cpu','cuda')}
        report['signatures']=[signature(j) for j in range(2)]
        print(report)
        (ROOT/'gate.json').write_text(json.dumps(report))
    if sys.argv[1]=='train':
        seed=int(sys.argv[2])
        sig=signature(seed)
        assert sig==json.loads((ROOT/'gate.json').read_text())['signatures'][seed]
        data=c.dataset('train','cuda')
        with patch.object(prev,'ROOT',ROOT),patch.object(prev,'policy',make):
            for arm in ARMS:
                prev.fit(lock,seed,arm,data,sig)
