"""T0 independent equilibrium, sensitivity, service, and twin controls."""
import hashlib
import json
import platform
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import minimize, root
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.material_update import material_mirror_step
from experiments.extensions.thermal.thermal_physics import ThermalNetwork, ThermalSystem

SPEC = "GENFP_THERMAL_T0_2026-12-16"
PAIR = ThermalNetwork(((0, 2), (1, 2)), (1., 1.), (10., 10., 0.), (0., 0., 300.),
                      (0., .06, 0.), 320., (323., 323., np.inf), minimum=.1, maximum=.9)
RING = ThermalNetwork(((0, 1), (1, 2), (2, 3), (3, 0), (1, 4), (2, 4)),
                      (1., .8, .9, 1.3, 1.1, 1.), (0., 3., 7., 0., 0.), (290., 0., 0., 310., 0.),
                      (0., .02, 0., 0., .05), 300., (np.inf, 330., 330., np.inf, 325.))


def independent(net, x, disabled=()):
    """No matrix builder, chart, Jacobian or starting temperature shared with the Torch solve."""
    t = np.array(net.fixed, dtype=np.float64)
    free = t == 0
    def residual(z):
        t[free] = z
        r = (t**4-net.ambient**4)*np.asarray(net.area)*5.670374419e-8 - net.heat
        for k, (i, j) in enumerate(net.edges):
            if k not in disabled:
                flow = net.budget*x[k]*(t[i] - t[j])/net.lengths[k]**2
                r[i] += flow
                r[j] -= flow
        return r[free]
    ans = root(residual, np.full(free.sum(), 297.), tol=1e-12)
    assert np.linalg.norm(residual(ans.x), np.inf) < 1e-9 and (t > 0).all()
    return t.copy()


def reference(net):
    def temperature(a):
        return independent(net, [a[0], 1-a[0]])
    def score(a):
        return temperature(a)[:2].mean()-net.ambient
    results = []
    for a in (.2, .5, .8):
        ans = minimize(score, [a], bounds=[(.1, .9)], method="SLSQP",
                       constraints={"type":"ineq", "fun":lambda x: 323.-temperature(x)[:2]},
                       options=dict(ftol=1e-11, maxiter=120))
        t = temperature(ans.x)
        assert ans.success and t.max() <= 323.000001 and ans.fun < 0
        results.append(dict(start=a, share=float(ans.x[0]), mean=float(ans.fun),
                            peak=float(t.max()), calls=int(ans.nfev)))
    assert np.ptp([r["mean"] for r in results]) < 1e-7
    return results


def evaluate(device):
    def vec(z):
        return torch.tensor(z, device=device, dtype=torch.float64)
    cases = []
    for name, net, off, design in [
        ("pair", PAIR, (), [.5,.5]), ("swapped", replace(PAIR, area=(.06,0.,0.)), (), [.5,.5]),
        ("inward", PAIR, (), [.4,.6]), ("edge", PAIR, (), [.1,.9]),
        ("failure", PAIR, (1,), [.5,.5]), ("ring", RING, (), [.2,.17,.15,.12,.21,.15]),
        ("ring_break", RING, (4,), [.2,.17,.15,.12,.21,.15]),
        ("cold_env", replace(PAIR, ambient=300.), (), [.5,.5]),
        ("no_load", replace(PAIR, heat=(0.,0.,0.)), (), [.5,.5]),
    ]:
        sysg = ThermalSystem(net, device, off)
        x = vec(design).requires_grad_()
        r = sysg.solve(x)
        ref = independent(net, np.asarray(design), off)
        gap = float(abs(r.temperature.detach().cpu().numpy()-ref).max())
        assert gap < 1e-7
        reverse = replace(net, edges=tuple((b,a) for a,b in net.edges))
        flipped = ThermalSystem(reverse, device, off).solve(x.detach())
        torch.testing.assert_close(flipped.conduction, -r.conduction, atol=1e-10, rtol=0)
        torch.testing.assert_close(flipped.temperature, r.temperature, atol=1e-10, rtol=0)
        # A separate adjoint assembled from free-node balance. Include every protected node.
        protected = np.flatnonzero(np.isfinite(net.limit))
        W = np.eye(len(net.heat))[protected]
        if sum(net.heat) > 0:
            W = np.vstack((W, np.asarray(net.heat)/sum(net.heat)))
        w = vec(W)
        g = x.detach()*net.budget/vec(net.lengths)**2
        jac = sysg.jacobian(r.temperature.detach(), g)
        adj = torch.linalg.solve(jac.T, w[:, sysg.free].T)
        grad = -(sysg.af @ adj).T * (sysg.A @ r.temperature.detach()) * net.budget / vec(net.lengths)**2
        auto = torch.autograd.grad(r.temperature, x, grad_outputs=w, is_grads_batched=True)[0]
        torch.testing.assert_close(grad, auto, atol=1e-10, rtol=1e-10)
        errors = []
        for k in range(len(design)-1):
            direction = np.eye(len(design))[k] - np.eye(len(design))[-1]
            eps = 1.e-6
            high = independent(net, np.asarray(design)+eps*direction, off)
            if name == "edge":
                high2 = independent(net, np.asarray(design)+2*eps*direction, off)
                finite = W @ (-3*ref + 4*high - high2)/(2*eps)
            else:
                low = independent(net, np.asarray(design)-eps*direction, off)
                finite = W @ (high-low)/(2*eps)
            true = grad.cpu().numpy() @ direction
            err = np.max(abs(finite-true)/np.maximum(1., abs(true)))
            assert err < 2e-5, (name, true, finite)
            errors.append(float(err))
        row = dict(case=name, temp=r.temperature.detach().tolist(), q=r.conduction.detach().tolist(),
                   rad=r.radiation.detach().tolist(), feasible=r.ok, gradient=grad.tolist(),
                   ref_error=gap, fd_error=max(errors), checks=len(errors)*len(W),
                   residual=float(r.residual.detach().abs().max()), newton=r.iterations, trials=r.trials)
        cases.append(row)
    assert cases[0]["temp"] == cases[1]["temp"] and cases[0]["rad"] == cases[1]["rad"]
    assert cases[0]["q"] == cases[1]["q"] and min(cases[2]["rad"]) < 0
    assert not cases[4]["feasible"] and cases[4]["q"][1] == 0
    twins = []
    for idx, net in enumerate((PAIR, replace(PAIR, area=(.06,0.,0.)))):
        graph = ThermalSystem(net, device)
        g = vec(cases[idx]["gradient"][-1])
        unit = material_mirror_step(graph.chart, vec([[.5, .5]]), -g[None], eta=.02).shares[0]
        assert (unit[idx] > .5) and graph.solve(unit).mean_rise < 0
        actions = []
        for a in (.5, .6 if idx == 0 else .4, .4 if idx == 0 else .6):
            r = graph.solve(vec([a, 1-a]))
            actions.append(dict(share=a, mean=float(r.mean_rise), ok=r.ok,
                                peak=float(r.temperature.max())))
        start, right, wrong = actions
        assert right["mean"] < start["mean"] < wrong["mean"]
        assert right["ok"] and not wrong["ok"]
        best = min((v for v in actions if v["ok"]), key=lambda d:d["mean"])
        assert best == right and actions[-1] == wrong
        twins.append(dict(trajectory=actions, best_service=best, last=actions[-1],
                          unit=unit.tolist(), directional=float(g[0]-g[1])))
    return dict(cases=cases, twins=twins)


if __name__ == "__main__":
    torch.set_num_threads(1)
    files = [Path(__file__), Path(__file__).with_name("thermal_physics.py"),
             ROOT/"src/material_coordinates.py", ROOT/"src/material_update.py",
             ROOT/"tests/test_thermal_t0.py", ROOT/f"experiments/protocols/{SPEC}.md"]
    doc = dict(python=platform.python_version(), torch=str(torch.__version__), scipy=scipy.__version__,
               hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    doc["reference"] = [reference(n) for n in (PAIR, replace(PAIR, area=(.06,0.,0.)))]
    doc["cpu"] = evaluate("cpu")
    doc["cuda"] = evaluate("cuda")
    for a,b in zip(doc["cpu"]["cases"],doc["cuda"]["cases"],strict=True):
        for k in ("temp","q","rad","gradient"):
            np.testing.assert_allclose(a[k], b[k], atol=1e-9, rtol=1e-10)
    doc["device"] = torch.cuda.get_device_name()
    path = ROOT / (SPEC+".json")
    with path.open("x",encoding="utf8") as out:
        json.dump(doc,out,indent=2,allow_nan=False)
    print(doc["cpu"]["twins"])
    print(doc["reference"])
    print("PASS", hashlib.sha256(path.read_bytes()).hexdigest())
