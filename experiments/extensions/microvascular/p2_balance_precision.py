"""Additional same-equation refinement for an exhausted X22 FP64 guard. Never a new proposal."""
from contextlib import contextmanager
from unittest.mock import patch
import mpmath as mp

from p2_adapt import HOME, torch, read, save, sha, require
from p2_feedback_transfer import ops, factor
import p2_trace_blocks as trace

TOL = trace.BOUND
ORIGINAL = trace.refine


def independent(g, conduct, pressure, delta, flux, i):
    """Grounded free-node equations, assembled from the edge list with 60 decimal digits."""
    with mp.workdps(60), torch.no_grad():
        number = lambda a: mp.mpf(float(a.detach()))
        nodes = torch.where(g.node_mask[i])[0].tolist()
        known = {v:number(g.bc_pressure[i,v]) for v in nodes if g.fixed_mask[i,v]}
        row = {v:j for j,v in enumerate(v for v in nodes if v not in known)}
        mat = mp.matrix(len(row))
        rhs = mp.matrix([number(g.node_inflow[i,v]) for v in row])
        edges = [(k,*g.edge_index[i,:,k].tolist()) for k in torch.where(g.edge_mask[i])[0].tolist()]
        for k,u,v in edges:
            a = number(conduct[i,k])
            for j,h in ((u,v),(v,u)):
                if j in row:
                    mat[row[j],row[j]] += a
                    if h in row:
                        mat[row[j],row[h]] -= a
                    else:
                        rhs[row[j]] += a*known[h]
        sol = mp.lu_solve(mat,rhs)
        correct = {**known,**{j:sol[v] for j,v in row.items()}}
        err = max(abs(number(flux[i,k])-number(conduct[i,k])*(correct[u]-correct[v])) for k,u,v in edges)
        p_error = max(abs(number(pressure[i,k])+number(delta[i,k])-correct[k])/
                      (1+abs(correct[k])) for k in nodes)
        require(err<1e-8 and p_error<1e-9,"MP reference mismatch")
        return float(err),float(p_error)


def refine(y,g,d,mask,log):
    try:
        return ORIGINAL(y,g,d,mask)
    except AssertionError as exc:
        # Only an exhausted residual sweep is eligible, not a positivity/service failure.
        if not (len(exc.args)==1 and isinstance(exc.args[0],tuple) and
                len(exc.args[0])==2 and max(exc.args[0][1])>=TOL):
            raise
        after_sweeps = exc.args[0][1]
    flow = ops.Flow(g)
    G,q,p = y["G"],y["Q"],y["P"]
    rows = torch.where(y["mass_residual"]>=TOL)[0]
    assert len(rows) and y["mass_residual"].max()<100*TOL
    L = factor(ops.Flow(g.slice(rows)),G[rows])
    # Retain the small part of the potential increment when P + dp would round it off.
    low = torch.zeros_like(p)
    injection = g.node_inflow.masked_fill(~flow.free,0.)
    for k in range(1,5):
        rhs = (injection-flow.net(q))[rows]
        correction = torch.cholesky_solve(rhs[...,None],L).squeeze(2)
        low = low.index_add(0,rows,correction)
        dp = y["dP"] + flow.drop(low)
        q = G*dp
        residual = (flow.net(q)-injection).abs().amax(1)
        if (residual < TOL).all():
            break
    assert residual.max() < TOL
    pressure = p+low
    assert torch.equal(pressure[g.fixed_mask],p[g.fixed_mask])
    assert (q-y["Q"]).abs().max()<1e-6
    if mask is not None:
        d = torch.where(mask & g.edge_mask, (.05*d).clamp_min(1.5), d)
    short = (g.q_min_capillary-q.abs()).relu().masked_fill(~flow.cap,0.)
    maxi = short.amax(1)
    shear = ops.physics.SHEAR_UNIT_FACTOR*d*dp/g.lengths.double().clamp_min(1.e-9)
    new = dict(y,P=pressure,Q=q,dP=dp,dissipation=(q*dp).sum(1),mass_residual=residual,
               shear_dyn_cm2=shear.abs().masked_fill(~flow.edge,0.),cap_deficit=short,
               max_cap_deficit=maxi,cap_feasible=maxi<=1e-6)
    assert torch.equal(new["cap_feasible"],y["cap_feasible"])
    assert (new["dissipation"]/y["dissipation"]-1).abs().max()<1e-7
    assert new["Q"].requires_grad==y["Q"].requires_grad
    for i in rows.tolist():
        err,ep = independent(g,G,p,low,q,i)
        log.append(dict(i=i,initial=float(y["mass_residual"][i].detach()),legacy=after_sweeps[i],
                        corrected=float(residual[i].detach()),flow_vs_60digits=err,pressure_vs_60digits=ep,
                        delta=float((q-y["Q"])[i].detach().abs().max()),
                        peak_p=float(p[i].detach().abs().amax()),factors=1,rhs=k))
    return new,8+k


@contextmanager
def checked():
    log = []
    with patch.object(trace,"refine",lambda y,g,d,mask:refine(y,g,d,mask,log)):
        yield log
