"""Offline differential oracle for a single finite service repair. Never used for inference."""
import warnings

import numpy as np
import torch
from scipy.optimize import linprog, OptimizeWarning

from src.hanoi_hydraulics import (HW_KAPPA, WATER_GAMMA_KW, _compute_resistance_coeff,
                                   _headloss_and_deriv_q)


def response(g, chart, top, y, sol):
    q, h = sol['Q'],sol['dH']
    R = _compute_resistance_coeff(chart.to_native(y),g.lengths,g.roughness,g.edge_mask)
    h0,_,G = _headloss_and_deriv_q(q,R,g.edge_mask)
    assert (h0-h).abs().max()<1.e-7
    D = -(HW_KAPPA/chart.exponent)*h0/y.masked_fill(~g.edge_mask,1.)[:,None]
    B = top.incidence(q.dtype)[:,None]
    T = B.transpose(-1,-2)
    scale = G.amax(-1,keepdim=True)
    Z = T*(G/scale).unsqueeze(-2)
    L = Z@B+torch.diag_embed((~top.free).to(y))[:,None]
    dp = torch.linalg.solve(L,Z*D.unsqueeze(-2))
    dh = B@dp
    dq = G[...,None]*(dh-torch.diag_embed(D))
    dpower = WATER_GAMMA_KW*(h[...,None]*dq+q[...,None]*dh).sum(2).mean(1)
    assert all(torch.isfinite(v).all() for v in (dp,dq,dpower))
    return dp,dpower


def span(y,x):
    return np.ptp(np.log(y/x),axis=-1)


def ray_limit(x,y,z,lo,hi):
    d = z-y
    inc,dec = d>0,d<0
    bound = min(np.min((hi[inc]-y[inc])/d[inc]),np.min((lo[dec]-y[dec])/d[dec]))
    assert bound>=1.-1.e-6,bound
    bound = max(1.,float(bound))
    if np.min(y+bound*d)>0 and span(y+bound*d,x)<=6.:
        return bound
    low = 1.
    for _ in range(52):
        mid = .5*(low+bound)
        if (y+mid*d>0).all() and span(y+mid*d,x)<=6.:
            low = mid
        else:
            bound = mid
    return low


def solve_direction(x,y,z,lo,hi,margins,J,dpower,r,mode='both'):
    """Maximin linear response. Units: actual head (m), material scaled by correction TV."""
    n = len(x)
    orig = z-y
    full = mode in ('limited','power')
    # Unknowns: nonnegative receivers and donors, worst margin, smallest w/x, |w-x|/r.
    dim = 2*n+2+int(full)*n
    T = np.zeros((n,dim))
    T[:,:n] = np.eye(n)
    T[:,n:2*n] = -np.eye(n)
    goal,ratio = 2*n,2*n+1
    mat = -r*(J@T)
    mat[:,goal] = 1.
    A,b = [mat],[margins]
    # Clamped exponential actions are representable iff all ratios fit a common factor e^6.
    a = T.copy()
    a[:,ratio] = -np.exp(6.)*x/r
    A.append(a)
    b.append(-y/r)
    a = -T
    a[:,ratio] = x/r
    A.append(a)
    b.append(y/r)
    if full:
        for sign in (-1.,1.):
            a = sign*T
            a[:,-n:] = -np.eye(n)
            A.append(a)
            b.append(sign*(x-y)/r)
        a = np.zeros((1,dim))
        a[0,-n:] = 1.
        A.append(a)
        b.append([np.abs(z-x).sum()/r])
    if mode=='power':
        A.append((dpower@T)[None])
        b.append([dpower@orig/r])
    eq = np.zeros((2,dim))
    eq[0,:n],eq[1,n:2*n] = 1.,1.
    obj = np.zeros(dim)
    obj[goal] = -1.
    ub = np.r_[np.maximum(hi-y,0)/r,np.maximum(y-lo,0)/r].clip(0,1)
    lb = np.zeros_like(ub)
    if mode=='receive':
        fixed = np.maximum(-orig,0)/r
        ub[n:] = lb[n:] = fixed
        ub[:n][fixed>0] = 0.
    elif mode=='release':
        fixed = np.maximum(orig,0)/r
        ub[:n] = lb[:n] = fixed
        ub[n:][fixed>0] = 0.
    bounds = list(zip(lb,ub))+[(None,None),(0.,1.)]+[(0.,None)]*(dim-2*n-2)
    A,b = np.vstack(A),np.concatenate(b)

    def lp(limits):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',OptimizeWarning)
            return linprog(obj,A,b,eq,[1.,1.],bounds=limits,method='highs',
                           options=dict(threads=1,primal_feasibility_tolerance=1.e-9,
                                        dual_feasibility_tolerance=1.e-9))

    trial = lp(bounds)
    if not trial.success:
        return None,trial.status,None
    delta = T@trial.x
    retry = 0
    if np.abs(delta).sum()<2.-1.e-7:
        # Never count cancellation as matched movement. Lock disjoint support and retry.
        retry = 1
        for sign in (np.where(np.abs(delta)>1e-9,delta,orig),orig):
            limits = list(bounds)
            for j,value in enumerate(sign):
                limits[j+n if value>=0. else j] = (0.,0.)
            trial = lp(limits)
            if trial.success:
                delta = T@trial.x
                break
        else:
            return None,5,None
    w = np.clip(y+r*delta,lo,hi)
    assert abs(np.abs(w-y).sum()*.5-r)<2e-10
    assert abs(w.sum()-1.)<1.e-10
    assert span(w,x)<6.+1e-7
    if mode=='receive':
        assert np.max(abs(np.minimum(w-y,0.)-np.minimum(orig,0.)))<2.e-10
    if mode=='release':
        assert np.max(abs(np.maximum(w-y,0.)-np.maximum(orig,0.)))<2.e-10
    if full:
        assert np.abs(w-x).sum()<=np.abs(orig+y-x).sum()+2.e-10
    return w,0 if not retry else -1,float(trial.x[goal])
