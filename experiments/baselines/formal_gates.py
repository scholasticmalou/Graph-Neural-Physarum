"""Regression gates for the original adapters and the full material-interval heads."""
from pathlib import Path
import torch
from experiments.baselines.verify_top2_gates import run_gates, _permute_linear_batch
from formal_linear import model_for, predict, _chart, _score
from src.neural_physarum_v2 import uniform_native_shares
from src.datasets import generate_delaunay_dataset


def check(device):
    run_gates(device,Path("fsnet_author/utils/lbfgs.py"))
    g=generate_delaunay_dataset(4,18,23,seed=960038,regime="multicommodity_fullcover",
                                 num_scenarios=16,dtype=torch.float64).to(device)
    n=torch.randperm(g.node_mask.size(1), device=device)
    e=torch.randperm(g.edge_mask.size(1), device=device)
    other=_permute_linear_batch(g,n,e)
    c=_chart(g)
    for method in ("pi","fsbox"):
        m=model_for(method).to(device)
        m.uncapped=True
        y,extra,stats=predict(method,m,g,c,True)
        c.require_feasible(y.detach(),atol=1e-8)
        objective=_score(y,g,c)[0].log().mean()+extra
        objective.backward()
        assert all(q.grad is not None and torch.isfinite(q.grad).all() for q in m.parameters())
        assert float(m.output.weight.grad.norm())>0
        m.eval()
        z,_,_=predict(method,m,other,_chart(other),False)
        torch.testing.assert_close(z,y[:,e],atol=1e-8,rtol=1e-8)
        if method=="fsbox":
            with torch.no_grad():
                m.output.weight.zero_()
                m.output.bias.zero_()
                torch.testing.assert_close(m(g,c),uniform_native_shares(c),atol=1e-12,rtol=1e-12)
                for sign in (-1,1):
                    m.output.bias.fill_(sign*100.)
                    raw=m(g,c)
                    assert not raw[~g.edge_mask].any()
                    bound=c.lower if sign<0 else c.upper
                    torch.testing.assert_close(raw[g.edge_mask],bound[g.edge_mask],rtol=1.e-12,atol=1.e-12)
        print("verified",method,device,stats)


if __name__=="__main__":
    torch.set_num_threads(1)
    check("cpu")
    assert torch.cuda.is_available()
    check("cuda")
