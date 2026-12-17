"""Score the exact same one-sided frontier probes with the two training penalties."""
from pathlib import Path
import json
import math
import sys

import torch

from audit_pressure_alignment import PRIOR,charges,restore,a,e


@torch.no_grad()
def replay(k):
    torch.set_num_threads(1)
    a.enable_strict_determinism(0)
    records=e.read(PRIOR/f"ordered/{k}.json")
    old,g,x0,x,_=e.inputs(*e.JOBS[k],True)["wide"]
    top=a.prepare_topology(g)
    c=a.ADAPTER.coordinates(g)
    start=e.JOBS[k][-1]
    out=[]
    for s in (0,1):
        model=restore("path",s)
        policy=model.bind_graph(g,top)
        h=a.prefix(model,old,x0,x,c,top)
        state=x
        for j in range(1,16):
            action,h=policy(a.fields(g,c,top,state),top,h,c,state,x)
            y=a.propose(state,action,c)
            for r in records:
                if not r["relost"] or r["seed"]!=s or r["crossing"]!=j:
                    continue
                sl=slice(r["i"]-start,r["i"]-start+1)
                live=g.slice(sl)
                chart=a.ADAPTER.coordinates(live)
                topo=a.prepare_topology(live)
                z=state[sl]+r["fraction"]*(y[sl]-state[sl])
                logits,_=model.bind_graph(live,topo)(a.fields(live,chart,topo,z),topo,h[sl],chart,z,x[sl])
                central=charges(live,chart,z)
                assert abs(float(central[0,0])-e.TOL)<2e-6
                derivatives=[]
                for dt in (1e-5,1e-4):
                    q=a.propose(z,logits*dt,chart)
                    delta=((charges(live,chart,q)-central)/dt)[0]
                    derivatives.append(delta.tolist())
                witness=r["witness"]["tangent"]
                assert math.isclose(derivatives[0][0],-witness["finite"],abs_tol=1e-6,rel_tol=1e-4)
                assert math.isclose(derivatives[0][1],witness["energy_slope"],abs_tol=.01,rel_tol=.001)
                out.append(dict(seed=s,shard=k,i=r["i"],derivatives=derivatives))
            state=y
    assert len(out)==sum(r["relost"] for r in records)
    Path(f"front/{k}.json").write_text(json.dumps(out,allow_nan=False))
    print("verified",k,len(out))


if __name__=="__main__":
    replay(int(sys.argv[1]))
