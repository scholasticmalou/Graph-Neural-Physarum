"""Finite D/N exchange identity on an algebraic loop fixture; no dataset or model."""
import numpy as np


def solve(A, conductance, fixed, pressure, injected):
    L = (A*conductance) @ A.T
    free = np.setdiff1d(np.arange(len(L)), fixed)
    p = np.zeros(len(L))
    p[fixed] = pressure[fixed]
    p[free] = np.linalg.solve(L[np.ix_(free,free)], (injected-L@p)[free])
    drop = A.T@p
    q = conductance*drop
    np.testing.assert_allclose((A@q)[free], injected[free], atol=1e-11)
    return p, drop, A@q, drop@q


def check():
    u,v = np.array([(0,3),(1,3),(1,4),(2,4),(3,4),(0,5),(4,5),(5,2)]).T
    incidence = (np.eye(6)[u]-np.eye(6)[v]).T
    R = np.arange(3)
    pressure = np.array([4.,3.,1.,0.,0.,0.])
    rng = np.random.default_rng(1214)
    errors = []
    cheaper = [0,0]
    for i in range(128):
        A = incidence*rng.choice([-1.,1.],len(u))
        x,y = rng.dirichlet(np.full(len(u),2.),2)
        G0,G = .1+x**2*40, .1+y**2*40
        p0,d0,b0,P0 = solve(A,G0,R,pressure,np.zeros(6))
        assert P0>0 and abs(b0.sum())<1e-11 and np.max(abs(b0[3:]))<1e-11
        _,D,_,PD = solve(A,G,R,pressure,np.zeros(6))
        for anchor in R:
            init = solve(A,G0,[anchor],pressure,b0)
            np.testing.assert_allclose(init[0],p0,atol=1e-11)
            np.testing.assert_allclose(init[1],d0,atol=1e-11)
            _,N,_,PN = solve(A,G,[anchor],pressure,b0)
            cross = D@(G*N)
            assert PD*PN >= P0**2*(1-1e-10)
            errors.append(max(abs(cross-P0),abs(PD+PN-2*P0-(D-N)@(G*(D-N))))/P0)
            wrong = solve(A,G,[anchor],pressure,1.1*b0)[1]
            assert not np.isclose(D@(G*wrong),P0)
        cheaper[0] += int(PD<P0)
        cheaper[1] += int(PN<P0)
        assert not (PD<P0 and PN<P0)
    assert min(cheaper)>0 and max(errors)<1e-10
    print("PASS: 128 exchanges, 3 anchors, 384 mismatched controls;",
          "cheaper D/N:",cheaper,"max normalized error:",max(errors))


if __name__=="__main__":
    check()
