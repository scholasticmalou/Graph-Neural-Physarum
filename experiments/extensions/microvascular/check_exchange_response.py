"""Independent algebra checks only. Tiny passive circuits, no trained policy or panel."""
import json
from pathlib import Path

import numpy as np


def experiment():
    rng = np.random.default_rng(231216)
    errors = {}
    def check(term, a, b, tol=1e-10):
        err = np.max(np.abs(a-b)/(1+np.abs(b)))
        assert err <= tol, (term, err)
        errors[term] = max(errors.get(term,0), float(err))
    signs = {}
    for case in ("D","N","M"):
        signs[case] = [0,0,0]
        for _ in range(24):
            u,v = np.triu_indices(6,1)
            A = (np.eye(6)[u]-np.eye(6)[v]).T
            r = 1 if case=="N" else 2
            B = A[r:]
            c = A[:r].T @ np.arange(r, dtype=float)
            j = np.zeros(6-r) if case=="D" else rng.normal(size=6-r)
            x = rng.uniform(.4,1.6,size=len(u))
            y = rng.permutation(x)
            direction = y-x
            def field(w):
                G = w*w
                L = (B*G) @ B.T
                p = np.linalg.solve(L,j-B@(G*c))
                d = B.T@p+c
                return G,L,d,G*d,float((G*d)@d)
            g,L,d,q,P = field(x)
            a,L1,d1,q1,P1 = field(y)
            def response(b):
                dp = -np.linalg.solve(L,B@b)
                return b+g*(B.T@dp), float(b@d+2*j@dp)
            tq,tw = response(2*x*direction*d)
            hq,hw = response((a-g)*d)
            check("H_power_cross",hw,2*d@hq-d@((a-g)*d))
            f0 = np.linalg.solve(L,j)
            f1 = np.linalg.solve(L1,j)
            h0 = np.linalg.solve(L,-B@(g*c))
            h1 = np.linalg.solve(L1,-B@(a*c))
            check("frozen_vs_split",hw,((d-2*B.T@f0)*d)@(a-g))
            nf = (f1-f0)@L1@(f1-f0)
            nh = (h1-h0)@L1@(h1-h0)
            check("finite_remainder",P1-P,hw+nf-nh)
            check("finite_cross",P1-P,((d-2*B.T@f0)*d1)@(a-g))
            signs[case][int(nf-nh>1e-10)-int(nf-nh < -1e-10)+1] += 1
            eps = 1e-5
            plus,minus = field(x+eps*direction),field(x-eps*direction)
            check("flow_fd",tq,(plus[3]-minus[3])/(2*eps),1e-7)
            check("power_fd",tw,(plus[4]-minus[4])/(2*eps),1e-7)
            # Positive, initially feasible thresholds. Check the connected segment before any reversal.
            m = .8*np.abs(q)
            slope = np.sign(q)*tq
            mask = (slope<0)&(m>0)
            bound = min(1., float(np.min((np.abs(q[mask])-m[mask])/-slope[mask],initial=1.)))
            assert np.min(abs(q+bound*tq)-m)>-1e-10
            for rate in (.0625,.125,.25,.375,.5,.625,.75,.875,1.):
                t,w = response(2*x*(rate*direction)*d)
                check("one_rhs_flow",rate*tq,t)
                check("one_rhs_power",rate*tw,w)
                if rate<=bound:
                    assert np.min(abs(q+t)-m)>-1e-10
    assert signs["D"]==[24,0,0] and signs["N"]==[0,0,24]
    assert signs["M"][0] and signs["M"][2]
    return dict(fixture="6-node complete, G=x^2, FP64", per_case=24, seed=231216,
                finite_minus_frozen_negative_zero_positive=signs, max_errors=errors)


if __name__=="__main__":
    result = experiment()
    print(json.dumps(result,indent=2))
    with Path(__file__).with_suffix(".json").open("x",encoding="utf8") as fp:
        json.dump(result,fp,indent=2,allow_nan=False)
