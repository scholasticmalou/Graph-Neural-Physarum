"""Compare a graph adapter's masked projection and VJP with PINET f258b3d."""
import json
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import torch
from pinet import BoxConstraint, BoxConstraintSpecification, EqualityConstraint, Project, ProjectionInstance
from experiments.baselines.pinet_projection import pinet_project

jax.config.update("jax_enable_x64", True)


def check():
    torch.set_num_threads(1)
    rng = np.random.default_rng(20261214)
    n = 19
    lo, hi = 0.006, 0.135
    shape = (1, n, 1)
    eq = EqualityConstraint(a_mat=jnp.ones((1, 1, n)), b=jnp.ones((1, 1, 1)), var_b=False, method="pinv")
    box = BoxConstraint(box_spec=BoxConstraintSpecification(
        mask=jnp.ones(n, dtype=bool), lb=jnp.full(shape, lo), ub=jnp.full(shape, hi)))
    project = Project(eq_constraint=eq, box_constraint=box)

    def project_author(z, fpi=True):
        return project.call(y_raw=ProjectionInstance(x=z[:, :, None]), n_iter=400,
                            n_iter_bwd=400 if fpi else 60, sigma=1., omega=1.7, fpi=fpi)[0].x[:, :, 0]

    report = []
    for mode, std in [('interior', .004), ('active', .09)]:
        z = rng.normal(1/n, std, (8, n))
        w = rng.normal(size=z.shape)
        x, vjp = jax.vjp(project_author, jnp.asarray(z))
        g, = vjp(jnp.asarray(w))
        _, bicg = jax.vjp(lambda a: project_author(a, False), jnp.asarray(z))
        gb, = bicg(jnp.asarray(w))
        y = torch.tensor(np.pad(z, ((0,0), (0,3)), constant_values=10), requires_grad=True)
        chart = SimpleNamespace(lower=torch.full_like(y, lo), upper=torch.full_like(y, hi),
                                edge_mask=torch.arange(n+3).expand(len(z), -1) < n)
        counts = []
        orig = pinet_project(y.detach(), chart)
        b = pinet_project(y, chart, stats_box=counts, require_fixed_point=True)
        (b[:, :n]*torch.tensor(w)).sum().backward()
        v = b.detach().numpy()[:, :n]
        e = y.grad.numpy()[:, :n]
        # Exact Euclidean simplex-with-bounds projection and free-set derivative.
        l, h = np.full((len(z),1),-2.), np.full((len(z),1),2.)
        for _ in range(75):
            mid = (l+h)/2
            big = np.clip(z-mid, lo, hi).sum(axis=1, keepdims=True)>1.
            l, h = np.where(big,mid,l), np.where(big,h,mid)
        truth = np.clip(z-(l+h)/2,lo,hi)
        free = (truth>lo)&(truth<hi)
        grad = free * (w - (w*free).sum(1, keepdims=True)/free.sum(1, keepdims=True))
        err = lambda a,b: float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
        report.append(dict(case=mode, iterations=counts[0], rows=len(z), n=n, fwd=err(v,x),
             vjp=err(e,g), jax_primal=err(x,truth), jax_grad=err(g,grad),
             legacy_primal=err(orig.numpy()[:,:n],truth), jax_bicg_grad=err(gb,grad),
             torch_primal=err(v,truth), torch_grad=err(e,grad),
             pad=err(b.detach().numpy()[:,n:],0.)+err(y.grad.numpy()[:,n:],0.)))
    print(json.dumps(report,indent=2))
    assert all(max(r['fwd'],r['torch_primal'],r['pad'])<1e-9 and
               r['vjp']<1e-6 and r['torch_grad']<1e-8 for r in report)
    Path("parity.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    check()
