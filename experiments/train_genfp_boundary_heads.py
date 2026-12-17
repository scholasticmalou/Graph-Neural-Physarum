"""Paired nominal-only E/D/H training with a single boundary metadata treatment."""

import argparse
from dataclasses import fields, replace
from pathlib import Path
from statistics import fmean
import time

import numpy as np
import torch

from benchmark_np_water_anchors import ANCHORS, anchor_loss, water_score
from diagnose_np_water_equal_tv import align
from run_neural_physarum_v2 import BATCH_SIZE, GRAD_CLIP, LEARNING_RATE, WEIGHT_DECAY, _chunks, _write_json
from src.box_softmax import box_softmax
from src.determinism import batch_fingerprint, enable_strict_determinism, sha256_file, sha256_tensors
from src.genfp_boundary_head import BoundaryMean
from src.hanoi_hydraulics import WaterNetworkBatch, track_gga_calls
from src.neural_physarum_v2 import rollout, uniform_native_shares
from src.physical_observables import prepare_topology
from train_np_water_anchors import SERVICE_TOL_M
from water_boundary_head_pair import ADAPTER


ARMS = ("E", "D", "H")
SEEDS = (0, 1)
EPOCHS = 8
STEPS = 15
FIELDS = ("total", "nom_diss_kw", "nom_max_deficit")


def load_panels(path, device):
    data = torch.load(path, weights_only=True, map_location="cpu")
    groups = {}
    for k, v in data["splits"].items():
        eq, alt = (WaterNetworkBatch(**v[name]).to(device) for name in ("eq", "alt"))
        if [batch_fingerprint(eq), batch_fingerprint(alt)] != v["digests"]:
            raise ValueError("Head family fingerprint changed")
        for field in fields(eq):
            if field.name == "res_heads_node":
                continue
            a, b = (getattr(g, field.name) for g in (eq, alt))
            if not (a is None and b is None) and not torch.equal(a, b):
                raise ValueError(f"The physical pair changes another field: {field.name}")
        torch.testing.assert_close(eq.effective_res_heads().sum(-1), alt.effective_res_heads().sum(-1),
                                   rtol=1e-14, atol=1e-12)
        groups[k] = (eq, alt)
    return groups, data["witnesses"], data["candidate_counts"], data["toy"]


def train_batch(eq, alt, ids, epoch, arm):
    graph = eq.slice(ids)
    use_alt = (ids + epoch) % 2 == 0 if arm != "E" else torch.zeros_like(ids, dtype=torch.bool)
    return replace(graph, res_heads_node=torch.where(use_alt[:, None], alt.res_heads_node[ids], graph.res_heads_node)), use_alt


class WaterCase:
    def __init__(self, graph):
        self.graph = graph
        self.chart = ADAPTER.coordinates(graph)
        self.topology = prepare_topology(graph)

    def trace(self, model):
        return rollout(model.bind_graph(self.graph, self.topology), self.chart, self.graph, topology=self.topology,
                       steps=STEPS)

    def score(self, material):
        return water_score(material, self.chart, self.graph, ADAPTER)


def pack(result, index):
    return {name: result[name][index].item() for name in FIELDS}


def qualifies(row):
    return row["nom_max_deficit"] <= SERVICE_TOL_M


@torch.no_grad()
def initial_reference(graph):
    costs = []
    for g in _chunks(graph, BATCH_SIZE):
        case = WaterCase(g)
        s = case.score(uniform_native_shares(case.chart))["total"]
        if not (s.isfinite() & (s > 0)).all():
            raise FloatingPointError("Invalid nominal reference")
        costs.append(s)
    return torch.cat(costs)


@torch.no_grad()
def validation(model, data, refs):
    totals = []
    counts = []
    for head, packs in enumerate(data):
        results = [case.score(case.trace(model).shares[-1]) for case in packs]
        finals = torch.cat([r["total"] for r in results])
        deficit = torch.cat([r["nom_max_deficit"] for r in results])
        if not (finals.isfinite() & (finals > 0)).all():
            raise FloatingPointError("Invalid nominal validation terminal cost")
        totals.append((finals.log()-refs[head].log()).mean().item())
        counts.append((deficit <= SERVICE_TOL_M).sum().item())
    return counts, totals


@torch.no_grad()
def assess(model, eq, alt, witnesses):
    rows, had_adapt, logged = [], [], 0
    for a, b in zip(_chunks(eq, BATCH_SIZE), _chunks(alt, BATCH_SIZE), strict=True):
        cases = WaterCase(a), WaterCase(b)
        with track_gga_calls() as calls:
            traces = [case.trace(model) for case in cases]
        extra = getattr(model, "extra_observation_calls", lambda graph, steps: 0)
        expected_extra = sum(extra(case.graph, STEPS) for case in cases)
        if (calls.nominal_calls, calls.n1_calls, calls.other_calls) != (2*STEPS, 0, expected_extra):
            raise ValueError("Unexpected hydraulic call on nominal trajectories")
        had_adapt.append(calls.to_dict())
        x = traces[0].shares[0]
        torch.testing.assert_close(x, traces[1].shares[0], rtol=0., atol=0.)
        directions = [box_softmax(torch.where(cases[0].chart.edge_mask, x, 1.).log() + t.actions[0]/256., cases[0].chart)
                      for t in traces]
        matched, moves0, moves1, common = align(x, *directions)
        for case, candidate in zip(cases, matched, strict=True):
            case.chart.require_feasible(candidate, atol=1e-12)
            torch.testing.assert_close(.5*(candidate-x).abs().sum(-1, keepdim=True), common, rtol=0., atol=1e-12)
        outcomes = [[case.score(y) for y in matched] for case in cases]
        paths = [[case.score(y) for y in t.shares] for case, t in zip(cases, traces, strict=True)]
        for i in range(a.batch_size):
            row = witnesses[logged+i]
            if row["graph"] != batch_fingerprint(a.slice(slice(i,i+1))):
                raise ValueError("Incorrect directional witness assignment")
            if row["valid"]:
                for edge in (row["receiver"], row["donor"]):
                    if not cases[0].chart.lower[i,edge] < x[i,edge] < cases[0].chart.upper[i,edge]:
                        raise ValueError("Relative logit test must use two free edges")
            logits = [(t.actions[0][i, row["receiver"]] - t.actions[0][i, row["donor"]]).item() for t in traces]
            path = [[pack(v, i) for v in p] for p in paths]
            rows.append({"witness": row, "policy_relative_logits": logits,
                         "correct_sign": [l*g < -1e-10 for l,g in zip(logits, row["exact_relative_gain"], strict=True)],
                         "paths": path, "own_small": [pack(outcomes[h][h],i) for h in (0,1)],
                         "swapped_small": [pack(outcomes[h][1-h],i) for h in (0,1)],
                         "initial_movements": [moves0[i].item(), moves1[i].item()], "common_move": common[i].item()})
        logged += a.batch_size
    return {"rows": rows, "adapt_gga": had_adapt}


def train(args):
    started = time.perf_counter()
    torch.set_num_threads(1)
    enable_strict_determinism(3 + args.seed * 100)
    device = torch.device(args.device)
    data, witnesses, _, _ = load_panels(args.panels, device)
    model = BoundaryMean(metadata=args.arm == "H").to(device=device, dtype=torch.float64)
    initial = sha256_tensors(model.state_dict())
    references = {k: torch.stack([initial_reference(g) for g in data[k]]) for k in ("train", "validation")}
    selection = [[WaterCase(b) for b in _chunks(g, BATCH_SIZE)] for g in data["validation"]]
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    rng = np.random.default_rng(7121 + args.seed)
    best, best_epoch, history, order_log = None, None, [], []
    args.out.mkdir(parents=True, exist_ok=False)
    for epoch in range(EPOCHS + 1):
        start = time.perf_counter()
        losses, hetero = [], 0
        if epoch:
            model.train()
            order = rng.permutation(data["train"][0].batch_size)
            order_log.append(order.tolist())
            for block in range(0,len(order),BATCH_SIZE):
                ids = torch.tensor(order[block:block+BATCH_SIZE],device=device)
                graph, condition = train_batch(*data["train"], ids, epoch, args.arm)
                hetero += condition.sum().item()
                case = WaterCase(graph)
                optimizer.zero_grad(set_to_none=True)
                candidate = case.trace(model)
                values = torch.stack([case.score(candidate.shares[t])["total"] for t in ANCHORS])
                loss = anchor_loss(values / references["train"][condition.long(),ids])
                if not loss.isfinite():
                    raise FloatingPointError("Nonfinite paired-head training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP, error_if_nonfinite=True)
                optimizer.step()
                losses.append(loss.item())
        model.eval()
        service, costs = validation(model, selection, references["validation"])
        key = (-sum(service), fmean(costs))
        if best is None or key < best:
            best, best_epoch = key, epoch
            torch.save(model.state_dict(), args.out / "best.pt")
        stats = {"epoch": epoch, "service": service, "log_ratio": costs, "hetero": hetero,
                 "train_loss": fmean(losses) if losses else None, "seconds": time.perf_counter()-start}
        history.append(stats)
        _write_json(args.out / "history.json", history)
        print(f"{args.arm}{args.seed} epoch={epoch}/{EPOCHS} service={service} best={best_epoch} "
              f"seconds={stats['seconds']:.1f}", flush=True)
    ckpt = args.out / "best.pt"
    model.load_state_dict(torch.load(ckpt, weights_only=True, map_location=device), strict=True)
    results = {name: assess(model, *data[name], witnesses[name]) for name in ("id", "ood")}
    _write_json(args.out / "run.json", {"arm": args.arm, "seed": args.seed, "panel_sha256": sha256_file(args.panels),
                                     "impl_sha256": sha256_file(Path(__file__)), "order": order_log, "history": history,
                                     "initial_sha256": initial, "checkpoint_sha256": sha256_file(ckpt),
                                     "best_epoch": best_epoch, "projection_norm": model.head_projection.weight.norm().item(),
                                     "params": sum(p.numel() for p in model.parameters()), "seconds": time.perf_counter()-started,
                                     "device": str(device), "results": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panels", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    train(parser.parse_args())
