"""Distinguish reduction-order noise from differences in the paired input."""
from goal_core import *

torch.set_num_threads(1)
for det in (False,True):
    torch.use_deterministic_algorithms(det)
    ds=make([graph(i,24) for i in range(816000,816004)],[False,True]*2,device="cuda")
    for t in range(3):
        eq,p,u=ds.solve(ds.x)
        gap=lambda a:float((a[:4]-a[4:]).abs().max())
        print(det,t,dict(x=gap(ds.x),j=gap(ds.j),base=gap(ds.base),L=gap(eq.response.L),
                         q=gap(eq.state.q),p=gap(eq.state.p),cost=gap(p)),flush=True)
