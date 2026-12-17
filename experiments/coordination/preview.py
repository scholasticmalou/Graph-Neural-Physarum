"""Forward-only finite-response audit. B = A_F^T, positive flow leaves the first endpoint."""
from time import perf_counter
import torch
from torch.nn import functional as F

from src.genfp_single_preview import local_water_change
from src.hanoi_hydraulics import (_compute_resistance_coeff, _headloss_and_deriv_q,
                                   HW_ALPHA, HW_KAPPA)


def incidence(edges, valid, free, dtype):
    u,v = edges.masked_fill(~valid[:,None],0).unbind(1)
    return ((F.one_hot(u,free.size(1))-F.one_hot(v,free.size(1)))*free[:,None]).to(dtype)


def rebalance(B, free, g, source):
    # Scale the whole equation before adding identity rows for fixed and padded nodes.
    scale = g.amax(-1,keepdim=True).clamp_min(1e-30)
    adj = B.transpose(-2,-1)
    K = adj@((g/scale).unsqueeze(-1)*B) + torch.diag_embed((~free).to(g))
    rhs = -(adj@(source/scale).unsqueeze(-1))
    dp = torch.linalg.solve(K,rhs)
    dh = (B@dp).squeeze(-1)
    return dp.squeeze(-1),dh,source+g*dh


def water_sources(g,c,x,q,y):
    em = g.edge_mask
    R = _compute_resistance_coeff(c.to_native(x),g.lengths,g.roughness,em)
    h,_,G = _headloss_and_deriv_q(q,R,em)
    move = (y.masked_fill(~em,1.)/x.masked_fill(~em,1.)).log()
    log_r = -HW_KAPPA*move/c.exponent
    delta = h*log_r[:,None].expm1()
    u = local_water_change(q,move,c.exponent)
    new_tangent = G*(-log_r[:,None]).exp()
    separate = (delta!=0) & (log_r[:,None].abs()>1.e-10)
    sec = torch.where(separate,-u/delta.masked_fill(~separate,1.),new_tangent)
    assert (sec.masked_select(em[:,None])>0).all() and torch.isfinite(sec).all()
    return u,delta,G,sec


def micro_sources(g,c,occ,old_g,h,y):
    from microvascular_physics import conductance_nl_min_mmhg
    d = c.to_native(y)
    if occ is not None:
        d = torch.where(occ & g.edge_mask, (.05*d).clamp_min(1.5), d)
    gn = conductance_nl_min_mmhg(d,g.lengths,g.hematocrit,g.edge_mask,in_vivo=g.in_vivo)[0][:,None]
    u = (gn-old_g)*h
    return u,-u/gn.masked_fill(~g.edge_mask[:,None],1.),old_g,gn


def preview(B,free,anchors):
    u,delta,G,sec = anchors
    yield 'local',torch.zeros_like(free,dtype=u.dtype),torch.zeros_like(u),u,0.
    for arm,slope,source in [('mix',G,u),('drop',G,-G*delta),('sec',sec,u)]:
        t0 = perf_counter()
        dp,dh,dq = rebalance(B,free,slope,source)
        elapsed = perf_counter()-t0
        assert torch.isfinite(dp).all() and torch.isfinite(dq).all()
        yield arm,dp,dh,dq,elapsed


def gates():
    dt = torch.float64
    # One fixed pressure with unit withdrawal, two fixed pressures, and a loop with flow reversal.
    n = HW_ALPHA
    for ratio in (10.,.1,1.):
        u = torch.tensor([[[ratio**(-1/n)-1]]],dtype=dt)
        dh = torch.full_like(u,ratio-1)
        G = torch.full_like(u,1/n)
        s = -u/dh if ratio != 1. else G
        for anchored in [True,False]:
            free = torch.tensor([[[False,not anchored]]])
            B = torch.tensor([[[[0.,0. if anchored else -1.]]]],dtype=dt)
            out = {a:(dp,dq) for a,dp,_,dq,_ in preview(B,free,(u,dh,G,s))}
            for a in ['sec','mix' if anchored else 'drop']:
                dp,dq = out[a]
                assert abs(float(dp[0,0,1])-(0 if anchored else 1-ratio))<1e-12
                assert abs(float(dq)-(float(u) if anchored else 0))<1e-12
            print('single',ratio,anchored,{k:[float(v[0][0,0,1]),float(v[1])] for k,v in out.items()})
    edges = torch.tensor([[[0,1,0,2,1],[1,3,2,3,2]]])
    free = torch.tensor([[False,True,True,False]])
    B = incidence(edges,torch.ones(1,5,dtype=torch.bool),free,dt)
    g0 = torch.tensor([[3.,1.,1.,3.,1.]],dtype=dt)
    g1 = torch.tensor([[1.,3.,3.,1.,1.]],dtype=dt)
    def equilibrium(g):
        loss = torch.tensor([[1.,0.,1.,0.,0.]],dtype=dt)
        dp,dh,q = rebalance(B,free,g,g*loss)
        return dp,dh+loss,q
    p,h,q = equilibrium(g0)
    py,hy,qy = equilibrium(g1)
    dp,dh,dq = rebalance(B,free,g1,(g1-g0)*h)
    assert (q[:,-1]*qy[:,-1]<0).all()
    for actual,ref in [(p+dp,py),(h+dh,hy),(q+dq,qy)]:
        torch.testing.assert_close(actual,ref,atol=1.e-12,rtol=0)
    # Edge orientation, zero flow, unchanged material and coalescent anchors.
    dp2,dh2,dq2 = rebalance(-B,free,g1,-(g1-g0)*h)
    for a,b in [(dp2,dp),(-dh2,dh),(-dq2,dq)]:
        torch.testing.assert_close(a,b)
    from types import SimpleNamespace
    g = SimpleNamespace(lengths=g0,roughness=g0*100,edge_mask=g0>0)
    c = SimpleNamespace(exponent=1.5,to_native=lambda x:x.pow(1/1.5))
    for y in (g0,g1):
        anchors = water_sources(g,c,g0,torch.zeros_like(q[:,None]),y)
        assert (anchors[-1]>0).all() and not anchors[0].any()
    print('GATES PASS')


if __name__=='__main__':
    gates()
