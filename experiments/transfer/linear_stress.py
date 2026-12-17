"""C1R. Run the pinned shared policy and U11 numerical controls on single operating points."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.baselines.linear_metrics import (WEIGHTS, power_lower_bound, prefix, replay, tv)
from experiments.baselines.score_linear import BUDGETS, paired_checks, write_csv
from experiments.transport_adapters import Linear
from experiments.unification.replay_release import load
from src.box_softmax import box_softmax
from src.determinism import sha256_file
from src.genfp import design, Goal, Task
from src.genfp_response import Objects
from src.material_coordinates import MaterialCoordinates
from src.physical_observables import PreparedTopology

INPUT_SHA = "889a122567a162bedcf81e0d35899278385a645cea66b2792d206ac59f62f76f"
DT = torch.float64


def setup(g, gamma, panel):
    n = len(g["nodes"])
    fun = panel == "function"
    b = 10 if fun else 1
    length = torch.tensor(g["lengths"], dtype=DT).repeat(b, 1)
    ij = torch.tensor(g["edges"]).T.repeat(b, 1, 1)
    nm = torch.ones(b, n, dtype=torch.bool)
    em = torch.ones_like(length, dtype=torch.bool)
    limits = (.2, 3.) if fun else (.25, 2.)
    chart = MaterialCoordinates(length, length.sum(1), em, gamma, *limits)
    x = chart.to_shares(torch.ones_like(length))

    def adapter(anchors, potentials, loads, **kwargs):
        mask = torch.zeros_like(nm)
        mask[:, anchors] = True
        top = PreparedTopology(ij, em, nm, mask, torch.zeros_like(em))
        base = torch.zeros_like(loads)
        base[:, anchors] = torch.tensor(potentials, dtype=DT)
        return Linear(chart, x, top, base, loads, **kwargs)

    info = {}
    guard = None
    if fun:
        loc = np.asarray(g["coords"])
        anchors = [int(loc[:, 0].argmin()), int(loc[:, 0].argmax())]
        assert anchors[0] != anchors[1]
        other = np.delete(np.arange(n), anchors)
        src = np.random.default_rng(16129000+n).permutation(other)[:3]
        allowed = np.setdiff1d(other, src)
        sensor = int(allowed[np.linalg.norm(loc[allowed]-loc[src[2]], axis=1).argmin()])
        loads = torch.zeros(b, n, dtype=DT)
        loads[:, src] = torch.tensor([9., 6., 3.], dtype=DT)
        ds = adapter(anchors, [0., 10.], loads, nodal=loads/loads.sum(1, True)/10)
        p0 = ds.observe(x, reference=False).equilibrium.state.p
        mask = torch.zeros_like(nm)
        mask[:, sensor] = True
        guard = Objects(False, mask, p0+.2, torch.full_like(p0, 10.), -1., 1.e-6)
        off = mask.clone()
        off[:5] = False
        ds.service = Objects(False, off, guard.limit, guard.scale, -1., 1.e-6)
        task = Task(Goal.MIXED, torch.tensor(WEIGHTS*2, dtype=DT))
        info.update(anchors=anchors, sources=src.tolist(), sensor=sensor,
                    limit=float(p0[0,sensor]+.2))
    else:
        task = Task()
        if panel == "mixed":
            init = adapter([0,1,2,3], [1.,1.,0.,0.], torch.zeros(1,n,dtype=DT))
            eq = init.observe(x, reference=False).equilibrium
            # Boundary reactions are masked by Response.net; retain them before releasing nodes.
            loads = (init.top.full_incidence(DT).mT @ eq.state.q[...,None]).squeeze(-1)
            loads[:,4:] = 0.
            ds = adapter([0,3], [1.,0.], loads)
            q = ds.observe(x, reference=False).equilibrium.state.q
            torch.testing.assert_close(q, eq.state.q, atol=1.e-9, rtol=1.e-9)
            info.update(flow_error=float((q-eq.state.q).abs().max()), terminal_loads=loads[0,:4].tolist())
        else:
            ds = adapter([g["sink"]], [0.], torch.tensor([g["loads"]], dtype=DT))
            if panel == "grid":
                field = ds.observe(x, reference=False).equilibrium.state
                info.update(flow_error=float(np.max(np.abs(field.q[0].numpy()-g["flows"]))),
                            angle_error=float(np.max(np.abs(field.p[0].numpy()*g["raw_scale"]-g["angles"]))))
                assert max(info.values()) < 1.e-8
    chart.require_feasible(x)
    return ds, task, guard, info


@torch.no_grad()
def mirror(ds, task, backtrack):
    """U11 probe/run_md, specialized to the released Linear interface."""
    y = ds.initial
    eta = y.new_full((len(y), 1), .25)
    trials, takes, costs = [], [], []
    columns = 0
    for t in range(16):
        ds.chart.require_feasible(y)
        obs = ds.observe(y, reference=False)
        if not t:
            start = obs
        cost, margin, _ = task.score(obs, start)
        eq = obs.equilibrium
        obj, field, r = eq.service, eq.state, eq.response
        gap = obj.margin(field, True).clamp_max(0.)
        debt = .5*gap.square().sum(1)
        take = torch.ones_like(cost, dtype=torch.bool)
        if t and backtrack:
            take = (debt < old_debt) | ((debt == old_debt) & (cost < old_cost))
        trials.append(y)
        takes.append(take)
        costs.append(cost)
        if t == 15:
            break
        w = torch.ones_like(cost) if task.power_weight is None else task.power_weight
        node = torch.zeros_like(field.p) if ds.nodal is None else ds.nodal*(1-w[:,None])
        drop = r.drop(field.p)
        scale = w[:,None]/(field.q*drop).sum(1,True).clamp_min(1.e-20)
        node = node+r.net(scale*field.q)
        edge = scale*drop
        if not obj.edge:
            bad = margin[:,None] < 0
            node = torch.where(bad, gap*obj.direction/obj.scale, node)
            edge = edge.masked_fill(bad, 0.)
        else:
            assert not obj.mask.any()
        grad = r.transpose(edge,node)*r.pulse(torch.ones_like(y))
        assert torch.isfinite(grad).all()
        columns += r.calls["transpose"]
        if t:
            eta = torch.where(take[:,None], 2*eta, eta/2).clamp_max(.25)
            x = torch.where(take[:,None], y, x)
            dx = torch.where(take[:,None], grad, dx)
            old_cost = torch.where(take,cost,old_cost)
            old_debt = torch.where(take,debt,old_debt)
        else:
            x, dx, old_cost, old_debt = y, grad, cost, debt
        logits = x.clamp_min(1.e-15).log()-eta*dx/dx.abs().amax(1,True).clamp_min(1.e-12)
        y = box_softmax(logits.masked_fill(~ds.chart.edge_mask,0.), ds.chart)
    assert columns == len(y)*15
    bill = dict(loaded=16*len(y), forward=0, transpose=columns, gradient=columns,
                reference_columns=0, reference_solves=0)
    return torch.stack(trials), torch.stack(takes), torch.stack(costs), bill


def cases(path):
    if sha256_file(path) != INPUT_SHA:
        raise ValueError("Input must match the signed C1R development-only export")
    records = json.loads(path.read_bytes())["records"]
    for graph, g in records.items():
        if "excluded" in g:
            continue
        primary = "grid" if "angles" in g else "peak"
        for panel in (primary, "mixed", "function"):
            if primary == "grid" and panel == "function":
                continue
            for gamma in ((1.,) if panel=="function" else (.5, 1.5)):
                label = graph.replace(":","_")+f"_{panel}_{gamma}"
                meta = dict(graph=graph, cluster=g["cluster"], family=graph.split(":")[0],
                            nodes=len(g["nodes"]), edges=len(g["edges"]), panel=panel, gamma=gamma)
                yield label, meta, setup(g,gamma,panel)


def rows_for(meta, method, data, lower):
    for budget, indices in prefix(data, BUDGETS):
        for i in range(len(indices["last"])):
            for selection in ("last", "best"):
                t = int(indices[selection][i])
                row = dict(**meta, method=method, budget=budget, selection=selection, paid_at=t+1,
                           p0=data["p"][0,i], travel=indices["travel"][i],
                           losses=indices["losses"][i], rejected=indices["rejected"][i])
                for k in ("p", "ok", "success", "cost", "net", "flow_tv", "share_eff"):
                    row[k] = data[k][t,i].item()
                if lower is not None:
                    row.update(lower=float(lower), task="power", weight=None)
                else:
                    row.update(u0=data["u"][0,i], u=data["u"][t,i], guard_ok=bool(data["guard_ok"][t,i]),
                               excess=data["excess"][t,i], weight=WEIGHTS[i%5], task="plain" if i<5 else "guard")
                yield row


def equal_moves(ds, first, meta):
    # Common mass after projection. These points are never returned to the optimizer.
    x = ds.initial
    mass = torch.stack([tv(x,y) for y in first.values()]).amin(0)
    for name, y in first.items():
        z = x+(y-x)*(mass/tv(x,y).clamp_min(1.e-30))[:,None]
        ds.chart.require_feasible(z)
        torch.testing.assert_close(tv(x,z), mass, atol=1.e-10, rtol=0.)
        yield dict(**meta, method=name, matched=float(mass[0]), proposed=float(tv(x,y)[0]),
                   power=float(ds.observe(z,reference=False).power[0]))


def block(label, meta, prepared, models, dest):
    ds, task, guard, _ = prepared
    lower = None if guard else power_lower_bound(ds)[0]
    first, values, rows, bills, directions = {}, {}, [], [], []
    for name, model in models.items():
        tick = perf_counter()
        if model is None:
            x, accepted, costs, calls = mirror(ds,task,name=="BT")
        else:
            out = design(model,ds,task)
            calls = dict(out.calls, gradient=0)
            x, accepted, costs = out.shares, torch.ones_like(out.success), out.cost
        elapsed = perf_counter()-tick
        assert calls["loaded"] == 16*len(ds.initial)
        data = replay(ds,task,x,accepted,guard)
        np.testing.assert_allclose(data["cost"],costs.numpy(),rtol=1.e-10,atol=1.e-11)
        if model is not None:
            np.testing.assert_array_equal(data["success"], out.success.numpy())
            assert torch.equal(out.best_at,torch.from_numpy(list(prefix(data,[16]))[0][1]["best"]))
        if lower is not None:
            assert 0 < lower <= data["p"].min()+1.e-9
        else:
            ids = [dict(graph=meta["graph"]+"/"+k, task=k, weight=w, nodes=meta["nodes"])
                   for k in ("plain","guard") for w in WEIGHTS]
            directions.extend(paired_checks(ids,x,data,ds,name))
        bills.append(dict(block=label, method=name, trajectories=len(ds.initial),
                          seconds=elapsed, **calls, scorer=16*len(ds.initial),
                          equal_first=4 if guard else 1))
        rows.extend(rows_for(meta,name,data,lower))
        first[name] = x[1]
        values[name+"/x"] = x.numpy()
        values.update({name+"/"+k:v for k,v in data.items()})
    np.savez_compressed(dest/(label+".npz"), **values)
    return rows, bills, directions if guard else list(equal_moves(ds,first,meta))


@torch.no_grad()
def run(path, directory, dest, gate):
    assert __debug__
    stamp = json.loads(gate.read_bytes())
    if not (stamp["passed"] and stamp["inputs"]==INPUT_SHA and
            stamp["script"]==sha256_file(Path(__file__)) and stamp["configs"]==768):
        raise ValueError("Regression gate does not match this evaluation")
    torch.set_num_threads(1)
    dest.mkdir(parents=True,exist_ok=False)
    prepared = list(cases(path))
    assert len(prepared)==151 and sum(len(p[0].initial) for _,_,p in prepared)==394
    (dest/"physics.json").write_text(json.dumps({k:p[3] for k,m,p in prepared},indent=2))
    for key, h in json.loads(path.read_bytes())["model_hashes"].items():
        if sha256_file(directory/key) != h:
            raise ValueError("Wrong checkpoint")
    models = {f"shared{s}":load(directory,s,"cpu") for s in (0,1)}
    models.update(MD=None,BT=None)
    rows, bills, diagnostic = [], [], []
    for i,(label, meta, sample) in enumerate(prepared):
        result = block(label,meta,sample,models,dest)
        for table, records in zip((rows,bills,diagnostic),result,strict=True):
            table.extend(records)
        if i%20==0:
            print(i+1,label,flush=True)
    from experiments.baselines.score_linear import comparisons
    pairs = comparisons(rows)
    for name, table in dict(delivery=rows,bills=bills,matched=diagnostic,preferences=pairs).items():
        write_csv(dest/(name+".csv"),table)
    files = {p.name:sha256_file(p) for p in sorted(dest.iterdir()) if p.is_file()}
    seal = dict(files=files, torch=torch.__version__, numpy=np.__version__, device="cpu", dtype="float64",
                inputs=INPUT_SHA, gate=sha256_file(gate), script=sha256_file(Path(__file__)), trajectories=len(rows)//12)
    (dest/"complete.json").write_text(json.dumps(seal,indent=2))
    print("complete",seal["trajectories"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs",type=Path)
    parser.add_argument("models",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("gate",type=Path)
    args = parser.parse_args()
    run(args.inputs, args.models, args.out, args.gate)
