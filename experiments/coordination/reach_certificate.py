"""Offline witness only: reachability of a monotone box trajectory with a step budget."""
from pathlib import Path
import json

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp, linprog
from scipy.sparse import lil_matrix

from .decision_audit import qos, TARGET
from .measured_stress import ROOT
from .prepare_c3 import digest
from .direction_gate import rates


def witness(start, required, coupling, steps, budget, delay=None):
    # Variables: all states, plus a switch for each limited resource and transition.
    n, c = len(start), len(required)
    assert (coupling>=0).all() and (required>0).all()
    nstate = n*(steps+1)
    total = nstate+c*steps
    a = lil_matrix((steps*(n+1+2*c)+c,total))
    upper = np.zeros(a.shape[0])
    big = required+coupling@start
    budgets = np.broadcast_to(budget, (steps,))
    row = 0
    for t in range(steps):
        cur, nxt = n*t, n*(t+1)
        for j in range(n):
            a[row,nxt+j],a[row,cur+j] = 1.,-1.
            row += 1
        a[row,cur:nxt],a[row,nxt:nxt+n] = 1.,-1.
        upper[row] = budgets[t]
        row += 1
        for j in range(c):
            z = nstate+t*c+j
            # Either hold this coordinate, or release no further than its current floor.
            a[row,cur+j],a[row,nxt+j],a[row,z] = 1.,-1.,-start[j]
            row += 1
            a[row,cur:nxt] = coupling[j]
            a[row,nxt+j],a[row,z] = -1.,big[j]
            upper[row] = big[j]-required[j]
            row += 1
    for j in range(c):
        a[row,nxt:nxt+n] = coupling[j]
        a[row,nxt+j] = -1.
        upper[row] = -required[j]
        row += 1
    low = np.zeros(total)
    low[:n] = start
    high = np.ones(total)
    high[:nstate] = np.tile(start,steps+1)
    binary = np.arange(total)>=nstate
    if delay is not None:
        # Fix a sufficient release schedule. Infeasibility here would prove
        # nothing about other schedules. Every returned trajectory is replayed.
        y = start.copy()
        for t in range(steps):
            floor = required+coupling@y
            z = slice(nstate+t*c,nstate+(t+1)*c)
            low[z] = high[z] = (floor<=start[:c])
            if t>=delay:
                y = np.r_[np.minimum(y[:c], floor),np.zeros(n-c)]
        # Keep solver tolerances away from tiny power floors. Eliminate the
        # fixed indicators before solving so there is no big-M cancellation.
        rows = a.tocsr()
        fixed = low[nstate:]
        rhs = upper - rows[:, nstate:] @ fixed
        for t in range(steps):
            base = t*(n+1+2*c)+n+2
            rhs[base:base+2*c:2] = np.where(fixed[t*c:(t+1)*c], -required-1.e-7, coupling@start)
        rhs[-c:] -= 1.e-7
        result = linprog(np.zeros(nstate),A_ub=rows[:,:nstate],b_ub=rhs,
                         bounds=np.c_[low[:nstate],high[:nstate]],method="highs-ds",
                         options={"primal_feasibility_tolerance":1.e-10})
        if not result.success:
            raise RuntimeError(result.message)
        return result.x.reshape(steps+1,n)
    result = milp(np.zeros(total),integrality=binary,bounds=Bounds(low,high),
                  constraints=LinearConstraint(a.tocsr(),-np.inf,upper),
                  options={"time_limit":50.})
    if result.x is None:
        raise RuntimeError(result.message)
    return result.x[:nstate].reshape(steps+1,n)


def main(arm=None):
    panel = ROOT/"large/large_2.npz"
    with np.load(panel) as data:
        h = data["h"][69]
        assert data["possible"][69]
    n, c = len(h), len(h)//2
    u,f,g = qos(h,c)
    k = np.c_[f,g]
    budgets = np.full(15,10.)
    if arm:
        with np.load(panel) as data:
            budgets[:5] = abs(np.diff(data[arm][69,:6],axis=0)).sum(1)
    proposed = witness(np.ones(n),u,k,15,budgets,delay=4)
    power = [np.ones(n)]
    for bound,target in zip(budgets,proposed[1:]):
        x = power[-1]
        floor = np.r_[np.minimum(x[:c],u+k@x),np.zeros(n-c)]
        reduction = x-np.clip(target, floor, x)
        power.append(x-reduction*(bound/max(bound,reduction.sum())))
    power = np.stack(power)
    record = dict(panel=digest(panel), draw=69, delay=4, script=digest(Path(__file__)),
                  overshoot=float(np.diff(power,axis=0).max()),
                  minimum=power.min(),maximum=power.max(),
                  volume=abs(np.diff(power,axis=0)).sum(1).tolist(),
                  floor_error=float((np.minimum(power[:-1,:c],u+power[:-1]@k.T)-power[1:,:c]).max()),
                  worst_rate=rates(h,power)[:,:c].min(1).tolist())
    print(record,flush=True)
    assert record["worst_rate"][-1]>=TARGET-1e-8 and max(record["volume"])<=10+1e-8
    assert max(record["overshoot"],record["floor_error"],-power.min(),power.max()-1)<1e-12
    if arm:
        np.testing.assert_allclose(record["volume"][:5],budgets[:5],rtol=0.,atol=1e-8)
    name = "witness69_"+(arm or "full")
    np.save(ROOT/(name+".npy"),power)
    (ROOT/(name+".json")).write_text(json.dumps(record,indent=2))


if __name__=="__main__":
    main()
    for arm in ("on_0","on_1"):
        main(arm)
