"""One history, two pathways. Position correction inside the original exchange envelope."""
import torch
from torch import nn
from p2_x12_data import ROOT, X9, OUT, ops, old, new_state, state, read, save, sha, Path
import p2_coordination as parent
from p2_trace_blocks import guard
from p2_passive import passive_mask, certified_path_inputs
from src.genfp_service_paths import route


def sat(x,scale=.02):
    return x/torch.hypot(x,x.new_tensor(scale))


def stimuli(items,error,cap):
    current,trend,s,f=items[...,:4].unbind(-1)
    rho=.5*(1-sat(torch.minimum(current,torch.minimum(s,f))-.02))
    value=torch.stack((rho,rho*sat(trend),rho*sat(error),rho*sat(f-s)),-1)
    return value.masked_fill(~cap[...,None],0.)


def messages(value,q,pressure,top,long):
    # Same endpoint deposits for both controls. Only continuation beyond one hop differs.
    u,v=top.edge_index.unbind(1)
    a,b=[idx[:,None].expand(-1,value.size(-1),-1) for idx in (u,v)]
    pos=(1+q.sign()[:,None])*.5
    def send(port,downstream):
        z=value.transpose(1,2)
        src=z.new_zeros((*z.shape[:2],pressure.size(1)))
        src=src.scatter_add(2,a,z*port).scatter_add(2,b,z*(1-port))
        p=pressure[:,None].expand_as(src)
        f=q[:,None].expand_as(z)
        if long:
            result=route(src,f,p,top.edge_index,top.edge_mask,top.free,downstream=downstream)
        else:
            up,down=torch.where(f>0,a,b),torch.where(f>0,b,a)
            active=top.edge_mask[:,None]&(f!=0)&(p.gather(2,up)>p.gather(2,down))
            start=up if downstream else down
            flow=f.abs().masked_fill(~active,0.)
            mass=torch.zeros_like(src).scatter_add(2,start,flow)
            frac=flow/mass.masked_fill(mass==0,1.).gather(2,start)
            result=frac*(src*top.free[:,None]).gather(2,start)
        return (result/(1+result[:,:1])).transpose(1,2)
    return torch.cat((send(pos,False),send(1-pos,True)),-1)


def standardize(b,score):
    # Explicit X9 per-side centering, including its original variance floor.
    total=b.sum(1,keepdim=True)
    norm=torch.where(total>0,total,1.)
    centered=(score-(b*score).sum(1,keepdim=True)/norm).masked_fill(b<=0,0.)
    tau=.1*((centered.square()*b).sum(1,keepdim=True)/norm+1.e-16).sqrt()
    return centered/tau


def logits(s,f,credit):
    d=f-s
    score=credit/torch.where(d!=0,d.abs(),1.)
    return standardize(d.relu(),score)+standardize((-d).relu(),score)


def settle(s,f,u,theta):
    d=f-s
    def side(cap):
        return ops.EntropicSide.apply(cap,u.masked_fill(cap<=0,0.),theta)
    y=s+side(d.relu())-side((-d).relu())
    y=torch.where(theta[:,None]==0,s,torch.where(theta[:,None]==1,f,y))
    return torch.where(ops.tv(s,f)[:,None]==0,s,y)


class Dual(nn.Module):
    def __init__(self,arm,seed):
        super().__init__()
        self.arm=arm
        self.live=arm in ("live","l_near","l_path")
        self.path=arm in ("f_path","l_path")
        self.base,self.dose=new_state(f"sq{seed}")
        rec=read(OUT/"sealed.json")["experiments"][f"err_sq{seed}"]
        w=OUT/f"err_sq{seed}/e24.pt"
        assert sha(w)==rec["model"] and state(self.base.state_dict())==rec["backbone"]
        self.dose.load_state_dict(torch.load(w,map_location="cpu",weights_only=True))
        assert state(self.dose.state_dict())==rec["weight"]
        self.dose.requires_grad_(False)
        self.base.requires_grad_(self.live)
        self.coord=None
        if arm not in ("base","live"):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(1215200+seed)
                self.coord=nn.Sequential(nn.Linear(50,16),nn.SiLU(),nn.Linear(16,1,bias=False)).double()
            nn.init.zeros_(self.coord[-1].weight)
            assert sum(p.numel() for p in self.coord.parameters())==832
        self.eval()

    def adjustment(self,top,flow,sol,x,a,passive,long=None):
        u=logits(a["source"],a["full"],a["credit"])
        q=sol["Q"].masked_fill(passive,0.)
        stim=stimuli(a["features"],a["error"],flow.cap)
        msg=messages(stim,q,sol["P"],top,self.path if long is None else long)
        s,f=a["source"],a["full"]
        ref=x.clamp_min(1.e-14)
        qabs=q.abs()
        dp=sol["dP"].abs()
        def rel(v):
            return v/v.amax(1,keepdim=True).clamp_min(1.e-14)
        aux=torch.stack((sat((f-s)/ref),sat((s-x)/ref),sat((f-x)/ref),
                         rel(qabs),rel(dp),sat(u,10.)),-1)
        design=torch.cat((a["hidden"],stim,msg,aux),dim=-1)
        change=10*self.coord(design).squeeze(-1).tanh().masked_fill(~flow.edge,0.)
        return u,change,msg

    def forward(self,g,occ,record=False):
        co,flow,top=g.coordinates(),ops.Flow(g),ops.topology(g)
        x=old.start(g)
        h=prior=previous=None
        passive=passive_mask(g)
        frames,actions,ps,ms=[],[],[],[]
        with certified_path_inputs(self.base,passive),guard() as fixes,ops.count() as counts:
            for t in range(16):
                sol=ops.solved(g,co,occ,x)
                p=sol["dissipation"]*ops.POWER
                ps.append(p)
                slack=(sol["Q"].abs()-flow.min+1.e-6)/flow.scale
                ms.append(slack.masked_fill(~flow.cap,torch.inf).amin(1))
                if record:
                    frames.append(dict(x=x,power=p,**{k:sol[k] for k in ("P","Q","G","cap_deficit")}))
                if t==15:
                    break
                s,f,h=ops.propose(self.base,g,top,co,x,sol,h)
                original,previous,a=parent.decide(self.dose,"err","sq",g,flow,co,x,h,sol,s,f,previous,prior,True)
                theta=a["theta"]
                if self.coord is None:
                    y=original
                    change=torch.zeros_like(s)
                else:
                    u,change,message=self.adjustment(top,flow,sol,x,a,passive)
                    y=settle(s,f,u+change,theta)
                    if record:
                        a.update(message=message)
                bill=ops.check_mass(y,s,f,theta)
                values=dict(theta=theta,change=change,dist=ops.tv(y,original),mass=bill["err"])
                if record:
                    values.update(a,original=original)
                actions.append(values)
                if t<14:
                    prior=parent.realized_preview(flow,g,co,x,y,sol)
                x=y
        ops.check_ledger(counts,g.batch_size)
        power=torch.stack(ps)
        margin=torch.stack(ms)
        ell=(power[1:]/power[:1]).log()
        obj=parent.shaped(margin[1:],ell)
        assert torch.isfinite(obj).all()
        return dict(loss=obj,margin=margin,ell=ell,actions=actions,frames=frames,
                    ledger=dict(counts),fixes=fixes)
