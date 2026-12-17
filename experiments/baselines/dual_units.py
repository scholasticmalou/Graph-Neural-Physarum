"""U17 zero-update check: units and relative weight are different interventions."""
import json
from pathlib import Path
import sys
import torch

from experiments.baselines.two_domain_data import batches
from experiments.baselines.external_graph import DesignGraph
from src.determinism import sha256_file as sha


def check(ds,task):
    g = DesignGraph(ds,task)
    z = torch.zeros_like(g.threshold,requires_grad=True)
    y = g.measure(z)
    lam = g.random_multiplier()
    n = g.constraint.sum(1,True)
    assert (n>0).all()
    service = lam*y.violation
    term = service.sum(1)
    same = ((lam*n)*(y.violation/n)).sum(1)
    torch.testing.assert_close(same,term)
    cost, = torch.autograd.grad(y.cost.sum(),z,retain_graph=True)
    part, = torch.autograd.grad(term.sum(),z,retain_graph=True)
    test, = torch.autograd.grad(same.sum(),z)
    torch.testing.assert_close(part,test)
    rows = []
    for i in range(len(z)):
        a,b = cost[i],part[i]
        row = dict(count=int(n[i]),boundary="D" if ds.top.fixed[i].sum()>1 else "N",
                   damaged=bool(ds.occlusion[i].any()),error=float(abs(b-test[i]).max()))
        for name,s in (("original",b),("mean",b/n[i])):
            row[name] = dict(ratio=float(s.norm()/a.norm().clamp_min(1.e-12)),
                             conflict=bool((s+a)@a<0.))
        rows.append(row)
    return rows


if __name__=="__main__":
    torch.set_num_threads(1)
    path = Path(sys.argv[1])
    lock = json.loads((path/"manifest.json").read_bytes())
    assert sha(path/"manifest.json")=="1a5535fd10571b835162c15de8b9373fddf6b49d4c19ba4eec88e04a4604f0e4"
    assert sha(path/"micro_train.pt")==lock["groups"]["micro_train"]["hash"]
    data = torch.load(path/"micro_train.pt",weights_only=True,map_location="cpu")
    torch.manual_seed(0)
    samples = []
    for epoch in range(2):
        for ds,task in batches(data,"micro",epoch,0):
            samples.extend(check(ds,task))
    assert len(samples)==256
    out = dict(input=sha(path/"micro_train.pt"),code=sha(Path(__file__)),rows=samples)
    Path("dual_units.json").write_text(json.dumps(out,allow_nan=False))
    print(len(samples),max(r["error"] for r in samples))
