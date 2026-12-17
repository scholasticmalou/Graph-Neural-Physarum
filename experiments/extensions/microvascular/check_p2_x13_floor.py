"""Independent LP checks of the sharp TV minima, including degenerate proposals."""
import numpy as np
from scipy.optimize import linprog


def solve(x,s,f,q):
    n=len(s)
    # Variables are final shares y and epigraph |y-x|, not the return capacities.
    c=np.r_[np.zeros(n),np.full(n,.5)]
    I=np.eye(n)
    lhs=np.block([[I,-I],[-I,-I]])
    A=[np.r_[np.ones(n),np.zeros(n)]]
    rhs=[s.sum()]
    if q is not None:
        P=(f>s).astype(float)
        A.append(np.r_[P,np.zeros(n)])
        rhs.append(P@s+q)
    bounds=list(zip(np.minimum(s,f),np.maximum(s,f)))+[(0,None)]*n
    result=linprog(c,lhs,np.r_[x,-x],A,rhs,bounds,method="highs")
    assert result.success
    return result.fun


def check():
    rng=np.random.default_rng(1214)
    errors=[]
    for i in range(100):
        n=2+i%11
        x,s,f=rng.dirichlet(np.ones(n),3)
        if i%10==0:
            f=s.copy()
        elif i%10==1:
            x=s.copy()
        elif i%10==2:
            x=(s+f)/2
        elif i%10==3:
            f=np.roll(s,1)
        A=np.abs(x-s).sum()/2
        B=np.abs(s-f).sum()/2
        h=np.minimum(np.abs(f-s),np.maximum((x-s)*np.sign(f-s),0))
        p,m=h[f>s].sum(),h[f<s].sum()
        errors.append(abs(solve(x,s,f,None)-(A-min(p,m))))
        for q in (0,B,B*rng.uniform(),min(p,m),max(p,m)):
            errors.append(abs(solve(x,s,f,q)-(A+q-min(p,q)-min(m,q))))
    assert max(errors)<1.e-9
    print("LP:",len(errors),"max error:",max(errors))


if __name__=="__main__":
    check()
