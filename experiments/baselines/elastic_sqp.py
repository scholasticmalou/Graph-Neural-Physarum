"""U16-B. Local elastic QP on released physical adapters, independent of learning policies."""
from time import perf_counter

import numpy as np
from scipy import sparse as sp
import torch

from src.genfp import Goal


def evaluate(ds,task,x,origin=None):
    ds.chart.require_feasible(x)
    obs = ds.observe(x,reference=False)
    eq = obs.equilibrium
    obj = eq.service
    if len(x)!=1 or not obj.mask.any():
        raise ValueError("One service-constrained graph required")
    cost,margin,success = task.score(obs,origin or obs)
    gaps = obj.margin(eq.state,True)[obj.mask]
    value = torch.log(cost) if task.goal==Goal.POWER else cost/10. if task.goal==Goal.TEMPERATURE else cost
    raw = (-obj.margin(eq.state)*obj.scale).clamp_min(0.)
    return obs,dict(cost=float(cost),ok=bool(margin>=0),win=bool(success),gap=float(raw.max()),
                    count=int((raw>obj.tolerance).sum()),debt=float((-gaps).relu().sum())),value[0],gaps


def linearize(ds,task,obs):
    """Adjoint by object, sharing the equilibrated matrix and material pulse."""
    eq = obs.equilibrium
    top,r,obj = eq.top,eq.response,eq.service
    q,p = eq.state.q,eq.state.p
    step = r.pulse(torch.ones_like(q))
    w = 1. if task.goal==Goal.POWER else 0. if task.goal==Goal.TEMPERATURE else float(task.power_weight[0])
    dp = r.drop(p)
    scale = w/(q*dp).sum(1,True).clamp_min(1.e-20)
    node = r.net(scale*q)
    if eq.cost_weights is not None:
        node = node+(1.-w)*eq.cost_weights
    grad = r.transpose(scale*dp,node)*step
    # Each column solves for one service functional. Fixed-node potentials do not vary.
    B = top.full_incidence(q.dtype)[0]*top.free[0]
    mask = obj.mask[0]
    if obj.edge:
        rhs = B[mask]*r.k[0,mask,None]
        direct = torch.eye(len(B),dtype=q.dtype)[mask]
        slope = q[0,mask].sign()
    else:
        rhs = torch.eye(B.size(1),dtype=q.dtype)[mask]*top.free[0]
        direct,slope = 0.,1.
    adj = torch.cholesky_solve(rhs.T,r.L[0])
    jac = (direct-adj.T@B.T)*step[0]
    jac *= (slope*obj.direction/obj.scale[0,mask])[:,None]
    assert torch.isfinite(jac).all() and torch.isfinite(grad).all()
    return grad[top.edge_mask],jac[:,top.edge_mask[0]]


def project_roundoff(x,lo,hi,candidate,radius):
    y = candidate.clip(lo,hi)
    remaining = 1.-y.sum()
    room = hi-y if remaining>0 else y-lo
    if room.sum()>0:
        y = y+remaining*room/room.sum()
    tv = .5*abs(y-x).sum()
    y = x+(y-x)*min(1.,radius/max(tv,1.e-30))
    return y,float(abs(y-candidate).max())


def solve_step(x,lo,hi,grad,m,jac,radius):
    import clarabel as cl
    assert cl.__version__=="0.10.0"
    n,k = len(x),len(m)
    # Columns: relative change, elastic violation, absolute change.
    D,I = sp.diags(x),sp.eye(n)
    A = sp.bmat([
        [sp.csc_matrix(x[None]),None,None],
        [D,None,None],[-D,None,None],
        [sp.csc_matrix(-jac*x),-sp.eye(k),None],
        [None,-sp.eye(k),None],
        [D,None,-I],[-D,None,-I],
        [None,None,sp.csc_matrix(np.ones((1,n)))]],format="csc")
    b = np.r_[0.,hi-x,x-lo,m,np.zeros(k+2*n),2*radius]
    H = sp.diags(np.r_[x/.25,np.zeros(k+n)],format="csc")
    q = np.r_[grad*x,np.full(k,10.),np.zeros(n)]
    cfg = cl.DefaultSettings()
    cfg.verbose = False
    cfg.max_iter = 100
    cfg.tol_gap_abs = cfg.tol_gap_rel = cfg.tol_feas = 1.e-8
    if hasattr(cfg,"max_threads"):
        cfg.max_threads = 1
    result = cl.DefaultSolver(H,q,A,b,[cl.ZeroConeT(1),cl.NonnegativeConeT(len(b)-1)],cfg).solve()
    z = np.array(result.x)
    error = A@z-b
    residual = float(max(abs(error[0]),error[1:].max()))
    proposal,cleanup = project_roundoff(x,lo,hi,x+x*z[:n],radius)
    good = bool(str(result.status) in ("Solved","AlmostSolved") and
                residual<=1.e-6 and cleanup<=1.e-6 and np.isfinite(z).all())
    return (proposal if good else x.copy()),dict(solved=good,qp=str(result.status),
           iterations=result.iterations,residual=residual,cleanup=cleanup,radius=radius,
           slack=float(z[n:n+k].clip(min=0.).sum()),columns=k,objective_gradient=1)


def derivative_check(ds,task):
    x = ds.initial
    mask = ds.top.edge_mask
    obs,_,_,m = evaluate(ds,task,x)
    grad,jac = linearize(ds,task,obs)
    free = mask & (x>ds.chart.lower+1.e-9) & (x<ds.chart.upper-1.e-9)
    out = []
    for phase in (0.,1.):
        h = x*free*(torch.arange(x.size(-1),dtype=x.dtype)+phase).cos()
        h = h-h.sum()*x*free/(x*free).sum()
        assert h.abs().sum()>1.e-8
        eps = 1.e-5
        _,_,jp,mp = evaluate(ds,task,x+eps*h,obs)
        _,_,jm,mm = evaluate(ds,task,x-eps*h,obs)
        exact = torch.cat([(grad@h[mask]).view(1),jac@h[mask]])
        fd = torch.cat([(jp-jm).view(1),mp-mm])/(2*eps)
        err = ((exact-fd).abs()/(1+fd.abs())).max().item()
        assert err<1.e-4, (err,exact[:4],fd[:4])
        out.append(err)
    return max(out)


@torch.no_grad()
def rollout(ds,task,steps):
    tick = perf_counter()
    mask = ds.top.edge_mask
    x = ds.initial
    lo,hi = ds.chart.lower[mask].numpy(),ds.chart.upper[mask].numpy()
    origin,current,_,margin = evaluate(ds,task,x)
    state = origin
    frames = [dict(**current,take=True)]
    history = [x.numpy().copy()]
    radius = .1
    for _ in range(steps):
        start = perf_counter()
        grad,jac = linearize(ds,task,state)
        mid = perf_counter()
        z,qp = solve_step(x[mask].numpy(),lo,hi,grad.numpy(),margin.numpy(),jac.numpy(),radius)
        qp.update(jac_s=mid-start,qp_s=perf_counter()-mid)
        y = torch.zeros_like(x)
        y[mask] = torch.from_numpy(z)
        obs,trial,_,m = evaluate(ds,task,y,origin)
        take = qp["solved"] and (trial["debt"],trial["cost"])<(current["debt"],current["cost"])
        if take:
            current,state,x,margin = trial,obs,y,m
        radius = max(1.e-7,min(.1,radius*(2 if take else .5)))
        frames.append(dict(**trial,**qp,take=take))
        history.append(y.numpy().copy())
    return frames, np.stack(history)[:,0], perf_counter()-tick
