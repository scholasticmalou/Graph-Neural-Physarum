"""P0-B. Same parameter tensors and loops; change only readout scope."""
from pathlib import Path
from unittest.mock import patch
import sys
import torch
import u3_run as run
import src.genfp.aligned as policy


class Scoped(policy.AlignedPolicy):
    mode=None

    def forward(self,f,state=None,*,ablation='full'):
        def aggregate(module,inputs,raw):
            a=raw.reshape(*f.stock.shape,3)
            mask=f.valid.unsqueeze(2)
            mean=(a*mask).sum(1,True)/mask.sum(1,True).clamp_min(1)
            full=mean.expand_as(a)
            out=full if self.mode=='global' else torch.cat((a[:,:,:1],full[:,:,1:]),2)
            return out.reshape_as(raw)
        hook=self.read.register_forward_hook(aggregate)
        try:
            return super().forward(f,state,ablation=ablation)
        finally:
            hook.remove()


def check(device):
    torch.manual_seed(71)
    ref=policy.AlignedPolicy().double().to(device)
    torch.manual_seed(71)
    net=Scoped().double().to(device)
    for k,x in ref.state_dict().items():
        assert torch.equal(net.state_dict()[k],x)
    a=torch.rand(6,9,7,dtype=torch.double,device=device)
    c=torch.ones_like(a[:,0],dtype=torch.bool)
    c[0,-2:]=False
    a=a*c[:,None]
    r=torch.ones_like(a[:,:,0],dtype=torch.bool)
    x=c.double()/c.sum(1,True)
    f,_=run.ray(a,r,c,x,1)
    assert torch.equal(net(f)[0],ref(f)[0])
    with torch.no_grad():
        net.read[-1].weight.normal_(0,.15)
    y,state,d=net(f)
    for name in ('v','w'):
        assert torch.equal(d[name],d[name][:,:1].expand_as(d[name]))
    z,_=run.ray(a[:1,:,:5],r[:1],c[:1,:5],x[:1,:5],1)
    torch.testing.assert_close(net(z)[0],y[:1,:5])
    y.square().sum().backward()
    n=torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
    assert n>0
    print(device,net.mode,float(n))


if __name__=='__main__':
    Scoped.mode=Path(sys.argv[1]).name
    assert Scoped.mode in ('coef','global')
    pin=run.signature()
    pin['scope']=Scoped.mode
    pin['p0_scope']=run.lp.sha(__file__)
    if sys.argv[3]=='gate' and sys.argv[2]=='lp':
        for dev in ('cpu','cuda'):
            check(dev)
    with patch.object(run,'signature',lambda:pin):
        if sys.argv[2]=='lp':
            run.main(sys.argv,Scoped)
        else:
            import u5_qualified as credit
            features=policy.features
            pin['u5']=run.lp.sha(credit.__file__)
            with patch.object(policy,'features',lambda f,b:features(f,b).detach()), \
                 patch.object(credit.tr,'rollout',credit.qualified):
                run.main(sys.argv,Scoped)
