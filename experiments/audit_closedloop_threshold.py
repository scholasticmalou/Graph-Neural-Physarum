"""Validation-only counterfactual: identical prefix and material, no threshold shock."""
import json
import math
from pathlib import Path
import sys
from statistics import fmean
import torch
import train_closedloop as c

e = c.e


@torch.no_grad()
def matched(s,h):
    data = {}
    blind = {}
    for arm, teacher in c.STARTS.items():
        m = c.base(teacher,s)
        blind[arm] = {"tight": [], "wide": []}
        rows = {"loose":[], "tight":[], "wide":[]}
        original = e.read(Path(f"out/{arm}{s}/val0.json"))["rows"]
        for j in (0,8):
            b = e.inputs("val",h,j,False)
            old,_,x0,x,_ = b["tight"]
            b["loose"] = old,old,x0,x,None
            # Freeze the reported requirement only. Hydraulic flows and heads still evolve.
            path = c.t.steps(m, "path", old, old, x0, x)[0]
            for task,batch in b.items():
                assert torch.equal(batch[2],x0) and torch.equal(batch[3],x)
                if task == "loose":
                    z = e.evaluate(m,"path",batch,None)
                    torch.testing.assert_close(path[-1], torch.tensor([r["final"] for r in z],dtype=x.dtype))
                else:
                    i = h*16+j
                    z = original[task][i:i+8]
                    g = batch[1]
                    co = c.a.ADAPTER.coordinates(g)
                    d = torch.stack([e.score(g,co,y)[0] for y in path])
                    depth = d.amax(-1)
                    new = ((d[1:]>e.TOL) & (d[0]<=e.TOL)).any(-1).any(0)
                    for u,r in enumerate(z):
                        assert abs(float(depth[0,u])-r["start"]) < 1e-8
                        ok = bool(depth[-1,u]<=e.TOL)
                        blind[arm][task].append(dict(ok=ok,clean=ok and not bool(new[u]),
                            area=float(depth[1:,u].sum()),path=depth[:,u].tolist()))
                rows[task].extend(z)
        data[arm] = rows
    out = {}
    for task in ("loose","tight","wide"):
        a,b = (data[k][task] for k in c.STARTS)
        out[task] = dict(start_ok=sum(r["start"]<=e.TOL for r in a),
            ok=[sum(r["ok"] for r in z) for z in (a,b)],
            first_tv=[fmean(r["first_tv"] for r in z) for z in (a,b)],
            total_tv=[fmean(r["total_tv"] for r in z) for z in (a,b)],
            area=[fmean(r["area"] for r in z) for z in (a,b)],
            diss_pct=100*math.expm1(fmean(math.log(y["diss"]/x["diss"]) for x,y in zip(a,b,strict=True))))
    Path(f"blocks/matched{s}{h}.json").write_text(json.dumps(dict(stats=out,rows=data,blind=blind),allow_nan=False))
    print(s,h,out)


if __name__ == "__main__":
    torch.set_num_threads(1)
    c.a.enable_strict_determinism(0)
    matched(int(sys.argv[1]),int(sys.argv[2]))
