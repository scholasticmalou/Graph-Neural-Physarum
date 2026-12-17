"""D2 synthetic persistent damage. Freeze the events before loading any policy."""

from dataclasses import replace
from pathlib import Path
import argparse
import json

import torch

from benchmark_np_water_anchors import water_score
from run_neural_physarum_v2 import _write_json
from src.box_softmax import box_softmax
from src.determinism import batch_fingerprint, enable_strict_determinism, sha256_file
from src.genfp_rollout import run_genfp
from src.hanoi_hydraulics import HW_KAPPA, WaterNetworkBatch, solve_hazen_williams
from src.neural_physarum_v2 import uniform_native_shares
from src.physical_observables import prepare_topology
from train_genfp_boundary_heads import load_panels
from water_boundary_head_pair import ADAPTER, paired_panel


SPECS = {22: (24, 18, 26, 191276), 42: (16, 38, 46, 201276)}
TOL, RATIO, CAP, CALLS, STEPS = 1e-6, .05, .25, 31, 15
ROOT = Path("d2")


def tv(x, y):
    return (y-x).abs().sum(-1) * .5


def cap(x, y, remaining):
    scale = (remaining / tv(x,y).clamp_min(1e-30)).clamp(0.,1.)
    return torch.where((scale == 1.)[:,None], y, x + scale[:,None]*(y-x))


def pack(s, i=0):
    return {k: float(s[k][i]) for k in ("nom_obj", "nom_diss_kw", "nom_max_deficit")}


def make_panel():
    from run_genfp_water_w1_independent import topology_keys
    disjoint = set()
    for prior in ("panels.pt", "fresh.pt"):
        for graph, _ in load_panels(Path(prior), "cpu")[0].values():
            disjoint.update(topology_keys(graph))
    panel = {}
    for n, spec in SPECS.items():
        eq, alt = paired_panel(spec)
        keys = list(topology_keys(eq))
        if len(set(keys)) != spec[0] or set(keys).intersection(disjoint):
            raise ValueError("Training or previous evaluation topology reused")
        disjoint.update(keys)
        for h, graph in enumerate((eq, alt)):
            assert torch.equal(prepare_topology(graph).admissible_closure, graph.non_bridge_mask)
            for i in range(spec[0]):
                panel[f"{n}_{h}_{i:02}"] = vars(graph.slice(slice(i,i+1)))
    torch.save(panel, ROOT/"graphs.pt")
    print("Frozen paired graph count", len(panel), sha256_file(ROOT/"graphs.pt"), flush=True)


def damaged(graph, x, faults):
    if not graph.non_bridge_mask[0, faults].all() or not graph.edge_mask[0, faults].all():
        raise ValueError("Invalid failure")
    g = graph.slice(torch.zeros_like(faults))
    locked = torch.zeros_like(g.edge_mask).scatter_(1, faults[:,None], True)
    chart = ADAPTER.coordinates(g)
    # This is a fresh event-local chart. Keep the original scale and material inventory.
    chart.lower[locked] = x[locked]
    chart.upper[locked] = x[locked]
    chart.require_feasible(x)
    elev = torch.zeros_like(g.node_mask, dtype=x.dtype) if g.elevations is None else g.elevations
    emergency = replace(g, h_min=(g.h_min-10.).clamp_min(0.),
                        h_min_node=torch.maximum(g.effective_h_min()-10., elev))
    # HW resistance scales as L/d^k. Only hydraulic lengths change, never the chart.
    live = replace(emergency, lengths=torch.where(locked, g.lengths * RATIO**(-HW_KAPPA), g.lengths))
    return chart, live, emergency, locked


@torch.no_grad()
def verify_damage(g, x, faults):
    chart, live, emergency, locked = damaged(g, x, faults)
    native = chart.to_native(x)
    physical = solve_hazen_williams(torch.where(locked, native*RATIO, native), emergency)
    effective = solve_hazen_williams(native, live)
    for k in ("H","Q","dH"):
        torch.testing.assert_close(physical[k], effective[k], atol=2e-7, rtol=1e-8)
    return chart,live,locked


def witness(g, x, fault):
    chart, live, _, locked = damaged(g,x,torch.tensor([fault]))
    y = x.clone()
    for _ in range(32):
        with torch.enable_grad():
            z = y.detach().requires_grad_(True)
            state = solve_hazen_williams(chart.to_native(z),live)
            users = live.node_mask & ~live.effective_res_mask()
            shortage = (live.effective_h_min()[:,None] - state["H"]).relu() * users[:,None]
            error = shortage.square().sum()
            grad, = torch.autograd.grad(error,z)
        drive = -grad.masked_fill(locked,0.)
        drive /= drive.abs().max().clamp_min(1e-30)
        for j in range(9):
            trial = box_softmax(torch.where(g.edge_mask,y,1.).log() + 1.5**(-j)*drive, chart)
            trial = cap(x,trial,CAP)
            score = water_score(trial,chart,live,ADAPTER)
            if float(score["nom_max_deficit"]) <= TOL:
                chart.require_feasible(trial)
                assert torch.equal(x[locked], trial[locked]) and float(tv(x,trial)) <= CAP+1e-12
                return {"shares":trial[0].tolist(), "tv":float(tv(x,trial)), **pack(score)}
            after = solve_hazen_williams(chart.to_native(trial),live)
            if float(((live.effective_h_min()[:,None]-after["H"]).relu()*users[:,None]).square().sum()) < float(error.detach()):
                y = trial
                break
        else:
            break
    return None


class Prefix:
    def __init__(self):
        self.coordinates = ADAPTER.coordinates
        self.candidates = {}
        self.trials = 0

    def proposal(self, *args, **kwargs):
        from src.material_update import material_mirror_step
        self.trials += 1
        return material_mirror_step(*args, **kwargs)

    def evaluate_for_update(self,x,graph,**kwargs):
        f = ADAPTER.evaluate_for_update(x,graph,**kwargs)
        self.candidates[self.trials] = x
        return f


@torch.no_grad()
def freeze_one(key,g):
    chart = ADAPTER.coordinates(g)
    prefix = Prefix()
    result = run_genfp(prefix,g,uniform_native_shares(chart),steps=STEPS,
                       service_tol_m=1e-4,candidate_solver=prefix.proposal)
    idx,history = 0,[prefix.candidates[0]]
    for step in result.trace:
        idx += step.trials
        if step.status == "accepted":
            history.append(prefix.candidates[idx])
    x = history[-1]
    assert torch.equal(x,result.last.shares)
    before = pack(result.last.feedback.scores)
    if before["nom_max_deficit"] > 1e-4:
        raise ValueError(f"Pre-event service failed: {key}")
    ids = (g.non_bridge_mask & g.edge_mask)[0].nonzero().flatten()
    states = x.expand(len(ids),-1)
    locked_chart,live,_ = verify_damage(g,states,ids)
    shock = water_score(states,locked_chart,live,ADAPTER)
    events = []
    for i,f in enumerate(ids.tolist()):
        deficit = float(shock["nom_max_deficit"][i])
        proof = witness(g,x,f) if deficit > TOL else None
        group = "maintain" if deficit <= TOL else ("recover" if proof else "unwitnessed")
        events.append({"pipe":f,"shock":pack(shock,i),"group":group,"witness":proof})
    record = {"key":key,"graph":batch_fingerprint(g),"before":before,
              "history":[s[0].tolist() for s in history],"events":events}
    _write_json(ROOT/"events"/f"{key}.json",record)
    print(key,len(events),sum(e["group"]=="recover" for e in events),flush=True)


def seal(graphs):
    from collections import Counter
    tally = Counter()
    hashes = {"graphs.pt":sha256_file(ROOT/"graphs.pt")}
    for key, g in graphs.items():
        path = ROOT/"events"/f"{key}.json"
        r = json.loads(path.read_text())
        assert r["key"]==key and batch_fingerprint(g)==r["graph"]
        assert [e["pipe"] for e in r["events"]] == g.non_bridge_mask[0].nonzero().flatten().tolist()
        for e in r["events"]:
            tally[key[:-3]+"_"+e["group"]] += 1
        hashes[str(path.relative_to(ROOT))] = sha256_file(path)
    _write_json(ROOT/"frozen.json",{"specs":SPECS,"counts":dict(tally),"hashes":hashes,
                                    "budget":[STEPS,CALLS,CAP],"tolerance":TOL})
    print(tally,sha256_file(ROOT/"frozen.json"))


def load_graphs():
    return {k:WaterNetworkBatch(**g) for k,g in torch.load(ROOT/"graphs.pt",weights_only=True).items()}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("generate","freeze","seal"))
    p.add_argument("--shard",type=int,default=0)
    p.add_argument("--shards",type=int,default=1)
    args=p.parse_args()
    torch.set_num_threads(1)
    enable_strict_determinism(12)
    if (ROOT/"frozen.json").exists():
        raise ValueError("Event table already sealed")
    if args.mode=="generate":
        make_panel()
    elif args.mode=="seal":
        seal(load_graphs())
    else:
        for k,g in list(load_graphs().items())[args.shard::args.shards]:
            if not (ROOT/"events"/f"{k}.json").exists():
                freeze_one(k,g)
