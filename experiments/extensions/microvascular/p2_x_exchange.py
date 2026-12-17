"""Finite transfer probes on already feasible proposals. No trainable parameters."""
import torch


def tv(x,y):
    return .5*(y-x).abs().sum(-1)


def equal_move(x,a,b):
    ma,mb=tv(x,a),tv(x,b)
    m=torch.minimum(ma,mb)
    larger=ma>mb
    z=torch.where(larger[:,None],a,b)
    r=torch.maximum(ma,mb)
    z=x+(z-x)*(m/torch.where(r>0,r,1.))[:,None]
    torch.testing.assert_close(tv(z,x),m,atol=1.e-12,rtol=1.e-10)
    return z,larger


def sign_secant(a,b):
    # Absolute flow, including reversals. At a=b=0 either orientation has zero slope here.
    scale=a.abs()+b.abs()
    return (a+b)/torch.where(scale>0,scale,1.)


def half_side(capacity,score):
    """Upper half of a weighted ordering. Split the cutoff tie by capacity."""
    assert capacity.ndim==2 and capacity.shape==score.shape and (capacity>=0).all()
    ordered,idx=score.sort(-1,descending=True)
    amount=capacity.sum(-1,keepdim=True)*.5
    cum=capacity.gather(1,idx).cumsum(1)
    cut=ordered.gather(1,(cum<amount).sum(1,keepdim=True).clamp_max(score.size(1)-1))
    tol=1.e-12*(1.+cut.abs())
    strict=capacity*(score>cut+tol)
    tied=capacity*((score-cut).abs()<=tol)
    total=tied.sum(1,keepdim=True)
    fraction=(amount-strict.sum(1,keepdim=True))/torch.where(total>0,total,1.)
    take=strict+tied*fraction.clamp(0.,1.)
    torch.testing.assert_close(take.sum(1,keepdim=True),amount,atol=1.e-12,rtol=1.e-10)
    return take


def choose(s,f,c):
    assert s.shape==f.shape==c.shape and s.ndim==2
    assert torch.isfinite(c).all() and torch.isfinite(s).all() and torch.isfinite(f).all()
    assert s.min()>=0 and f.min()>=0
    for u in (s,f):
        assert (u.sum(1)-1.).abs().max()<1.e-12
    d=f-s
    mass=d.abs()
    value=c/torch.where(mass>0,mass,1.)
    pos=half_side(d.relu(),value)
    neg=half_side((-d).relu(),value)
    y=s+pos-neg
    y=torch.minimum(torch.maximum(y,torch.minimum(s,f)),torch.maximum(s,f))
    retained=(value*(pos+neg)).sum(1)
    gain=retained-.5*c.sum(1)
    assert gain.min()>=-1.e-10
    assert (y.sum(1)-1.).abs().max()<2.e-12
    for v in (s,f):
        torch.testing.assert_close(tv(y,v),.5*tv(s,f),rtol=1.e-10,atol=1.e-12)
    return y,gain


class Flow:
    """Sparse free-node incidence, with explicit padding and pressure terminals."""
    def __init__(self,g):
        self.edge=g.edge_mask
        self.cap=g.capillary_mask&self.edge
        self.free=g.node_mask&~g.fixed_mask
        self.min=g.q_min_capillary
        self.scale=self.min.clamp_min(.1)
        self.u,self.v=g.edge_index.masked_fill(~self.edge[:,None],0).unbind(1)
        assert self.cap.any(1).all() and torch.isfinite(self.min).all()
        assert g.fixed_mask.any(1).all() and (self.u[self.edge]!=self.v[self.edge]).all()
        assert (g.node_mask.gather(1,self.u)&g.node_mask.gather(1,self.v))[self.edge].all()
        # No free connected component may be left unanchored.
        rooted=g.fixed_mask&g.node_mask
        for _ in range(g.node_mask.shape[1]):
            reach=(rooted.gather(1,self.u)|rooted.gather(1,self.v))&self.edge
            updated=rooted.to(torch.int64)
            for end in (self.u,self.v):
                updated.scatter_add_(1,end,reach.long())
            rooted=updated>0
            if (rooted|~g.node_mask).all():
                break
        assert (rooted|~g.node_mask).all()

    def net(self,f,degree=False):
        f=f.masked_fill(~self.edge,0.)
        b=f.new_zeros(self.free.shape)
        b.scatter_add_(1,self.u,f)
        b.scatter_add_(1,self.v,f if degree else -f)
        return b.masked_fill(~self.free,0.)

    def drop(self,p):
        return (p.gather(1,self.u)-p.gather(1,self.v)).masked_fill(~self.edge,0.)

    def worst(self,q):
        m=((q.abs()-self.min)/self.scale).masked_fill(~self.cap,torch.inf)
        low=m.amin(1,keepdim=True)
        return self.cap&(m<=low+1.e-12)

    def weights(self,qf,qs):
        selected=self.worst(qf)
        weights=selected.to(qf.dtype)/selected.sum(1,keepdim=True)
        return selected,weights*sign_secant(qf,qs)/self.scale

    def approx(self,conduct,b):
        diag=self.net(conduct,degree=True).masked_fill(~self.free,1.)
        assert diag.min()>0
        a=b/diag
        return a-.25*self.net(conduct*self.drop(a))/diag

    def response(self,conduct,pulse):
        return pulse-conduct*self.drop(self.approx(conduct,self.net(pulse)))

    def transpose(self,conduct,l,exact):
        rhs=self.net(conduct*l)
        if exact:
            # This is the charged adjoint right-hand side of X, never used by R.
            b,n=rhs.shape
            indices=torch.arange(b,device=rhs.device)[:,None]
            K=conduct.new_zeros((b,n,n))
            K.index_put_((indices,self.u,self.v),-conduct,accumulate=True)
            K.index_put_((indices,self.v,self.u),-conduct,accumulate=True)
            K=K.masked_fill(~(self.free[:,:,None]&self.free[:,None,:]),0.)
            K.diagonal(dim1=1,dim2=2).copy_(self.net(conduct,degree=True).masked_fill(~self.free,1.))
            p=torch.linalg.solve(K,rhs[...,None]).squeeze(-1)
            assert torch.isfinite(p).all() and (self.net(conduct*self.drop(p))-rhs).abs().max()<1.e-8
        else:
            p=self.approx(conduct,rhs)
        return l-self.drop(p)

    def bill(self,s,f,qf,qs,pulse,conduct,exact):
        chosen,l=self.weights(qf,qs)
        c=pulse*self.transpose(conduct,l,exact)
        predicted=(l*(qf-qs)).sum(1)
        err=(predicted-c.sum(1)).abs()
        torch.testing.assert_close(c.sum(1),predicted,rtol=1.e-8,atol=1.e-8)
        y,gain=choose(s,f,c)
        return y,dict(target=chosen,credit=c,gain=gain,residual=err,delta=predicted)

    def full(self,s,f,ss,sf):
        pulse=(sf["G"]-ss["G"])*ss["dP"]
        y,ledger=self.bill(s,f,sf["Q"],ss["Q"],pulse,sf["G"],True)
        actual=sf["Q"]-ss["Q"]
        network=sf["G"]*(sf["dP"]-ss["dP"])
        torch.testing.assert_close(pulse+network,actual,rtol=1.e-9,atol=1.e-9)
        assert self.net(actual).abs().max()<1.e-7
        ledger.update(direct=pulse,network=network)
        return y,ledger

    def sparse(self,s,f,current,nominal_x,nominal_s,nominal_f):
        # Only past/current fields and nominal constitutive evaluations enter this branch.
        q,G,drop=[current[k] for k in ("Q","G","dP")]
        assert nominal_x[self.edge].min()>0
        factor=G*drop/nominal_x.masked_fill(~self.edge,1.)
        us,uf=((v-nominal_x)*factor for v in (nominal_s,nominal_f))
        qs=q+self.response(G,us)
        qf=q+self.response(G,uf)
        y,ledger=self.bill(s,f,qf,qs,uf-us,G,False)
        ledger.update(qf=qf,qs=qs,local_f=q+uf,local_s=q+us)
        return y,ledger
