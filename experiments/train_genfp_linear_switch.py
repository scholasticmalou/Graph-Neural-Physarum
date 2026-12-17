"""Stage L-Train: paired static/switch continuation and frozen Stage L evaluation."""

import argparse
import hashlib
import json
from pathlib import Path
import time
from dataclasses import replace

import numpy as np
import torch

from diagnose_genfp_linear_switch import (PREFIX, SLOTS, SPECS, WEIGHTS, check_score, equal_move, fields,
                                          load_model, np_continue, propose, switch_demands)
from run_genfp_factorized import _load_suite_a_train_val
from run_neural_physarum_v2 import (BATCH_SIZE, GRAD_CLIP, TASK, WEIGHT_DECAY, _chart, _loss_for_states, _score,
                                    _write_json)
from run_np_linear_stability import sparsify
from src.datasets import generate_delaunay_dataset, recommended_fullcover_scenarios
from src.determinism import batch_fingerprint, enable_strict_determinism, sha256_file, sha256_tensors
from src.neural_physarum_v2 import rollout, uniform_native_shares
from src.physical_observables import prepare_topology


EPOCHS, LR = 12, .00025
ARMS = ("static", "switch")
ARCHIVE_HASH = "00fcffcd1ae900953988bbae1369650131a7e2e81cf8cf27f3358cd6c640c70e"


def switch_batch(batch):
    order = batch.coords[..., 0].masked_fill(~batch.node_mask, torch.inf).argsort(dim=-1, stable=True)
    n = batch.node_mask.sum(-1, keepdim=True)
    if (n < 4).any():
        raise ValueError("Demand switch requires four live nodes")
    left, right = order[:, :2], order.gather(1, n - n.new_tensor([[2, 1]]))
    p = torch.arange(order.shape[1], device=order.device).expand_as(order).clone()
    p.scatter_(1, left, right)
    p.scatter_(1, right, left)
    d = batch.demands.gather(1, p[..., None].expand_as(batch.demands))
    torch.testing.assert_close(d.sum(1), batch.demands.sum(1), atol=1e-12, rtol=0)
    torch.testing.assert_close(d.clamp_min(0).sum(1), batch.demands.clamp_min(0).sum(1), atol=1e-12, rtol=1e-12)
    if not ((d != batch.demands).flatten(1).any(1)).all():
        raise ValueError("A training shock did not change its graph demand")
    return replace(batch, demands=d)


def trajectory(model, chart, topo, graph, x0, x, h, steps):
    path, actions = [x], []
    for _ in range(steps):
        x, h, action = propose(model, chart, topo, x, x0, h, fields(model, chart, topo, graph, x))
        path.append(x)
        actions.append(action)
    return path, h, actions


def prefix(model, chart, topo, graph):
    x0 = uniform_native_shares(chart)
    path, h, acts = trajectory(model, chart, topo, graph, x0, x0, None, PREFIX)
    return x0, path, h, acts


def objective(model, old, subsequent):
    chart, topo = _chart(old), prepare_topology(old)
    with torch.no_grad():
        x0, path, h, _ = prefix(model, chart, topo, old)
        reference, _ = _score(path[-1], subsequent, chart)
    states, _, _ = trajectory(model, chart, topo, subsequent, x0, path[-1], h, SLOTS-1)
    chart.require_feasible(states[-1], atol=1e-12)
    return _loss_for_states(states, subsequent, reference, chart)


def validate(root, device):
    model = load_model(root, 0).to(device)
    batch = generate_delaunay_dataset(3, 18, 22, regime=TASK["regime"], num_scenarios=16,
                                      seed=61189, dtype=torch.float64).to(device)
    b = switch_batch(batch)
    torch.testing.assert_close(switch_batch(b).demands, batch.demands, atol=0, rtol=0)
    chart, topo = _chart(batch), prepare_topology(batch)
    with torch.no_grad():
        x0, ps, h, acts = prefix(model, chart, topo, batch)
        rd = rollout(model, chart, batch, steps=PREFIX+SLOTS-1, topology=topo)
        old, _, a = trajectory(model, chart, topo, batch, x0, ps[-1], h, SLOTS-1)
        new, _, na = trajectory(model, chart, topo, b, x0, ps[-1], h, SLOTS-1)
        torch.testing.assert_close(torch.stack(ps + old[1:]), torch.stack(rd.shares), atol=0, rtol=0)
        torch.testing.assert_close(torch.stack(acts + a), torch.stack(rd.actions), atol=0, rtol=0)
        torch.testing.assert_close(old[0], new[0], atol=0, rtol=0)
        sample = generate_delaunay_dataset(1, 20, 20, regime=TASK["regime"], num_scenarios=16,
                                           seed=61190, dtype=torch.float64).to(device)
        reference_demands = switch_demands(sample.to("cpu"))[0].demands.to(device)
        torch.testing.assert_close(switch_batch(sample).demands, reference_demands,
                                   atol=0, rtol=0)
        torch.testing.assert_close(b.demands.masked_fill(batch.node_mask[..., None], 0.),
                                   batch.demands.masked_fill(batch.node_mask[..., None], 0.), atol=0, rtol=0)
        if torch.equal(a[0], na[0]) or not torch.any(h != 0.) or h.requires_grad or ps[-1].requires_grad:
            raise ValueError("Demand did not reach the policy, or cut point changed the memory")
        if torch.equal(_score(ps[-1], b, chart)[0], _score(ps[-1], batch, chart)[0]):
            raise ValueError("Scoring ignored the new demand")
    lp = objective(model, batch, b)
    lp.backward()
    if not all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters()):
        raise ValueError("Nonfinite or disconnected parameter in switched rollout")
    print(f"Stage L-Train {device}: unchanged rollout, shock, memory, score and gradients passed", flush=True)


def fit(root, output, arm, seed, device):
    base = load_model(root, seed)
    protocol = json.loads((root / f"seed{seed}" / "protocol.json").read_text(encoding="utf-8"))
    model = base.to(device)
    g, _ = _load_suite_a_train_val(torch.device("cpu"))
    g, sparse = sparsify(g)
    fp = batch_fingerprint(g)
    if fp != protocol["training_sha256"] or sparse != protocol["sparse_indices"] or g.batch_size != 192:
        raise ValueError("Continuation training does not match original sparse exposure")
    ba = switch_batch(g)
    a, b = g.to(device), ba.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    rng = np.random.default_rng(64120+seed)
    digest = hashlib.sha256()
    init = sha256_tensors(model.state_dict())
    hist = []
    tic = time.perf_counter()
    output.mkdir(parents=True, exist_ok=False)
    for epoch in range(1, EPOCHS+1):
        prior, after = (a, b) if epoch % 2 else (b, a)
        if arm == "static":
            after = prior
        order = rng.permutation(g.batch_size)
        digest.update(order.astype("<i8").tobytes())
        values = []
        for offset in range(0, len(order), BATCH_SIZE):
            ids = torch.as_tensor(order[offset:offset+BATCH_SIZE], device=device)
            opt.zero_grad(set_to_none=True)
            loss = objective(model, prior.slice(ids), after.slice(ids))
            if not loss.isfinite():
                raise ValueError("Nonfinite continuation loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP, error_if_nonfinite=True)
            opt.step()
            values.append(float(loss.detach()))
        hist.append({"epoch": epoch, "train_loss": float(np.mean(values)), "updates": len(values),
                     "seconds": time.perf_counter()-tic})
        _write_json(output / "history.json", hist)
        print(f"{arm}/{seed} {epoch}/{EPOCHS} loss={np.mean(values):.6f}", flush=True)
    torch.save(model.cpu().state_dict(), output / "e12.pt")
    _write_json(output / "manifest.json", {"arm": arm, "seed": seed, "base_checkpoint": WEIGHTS[seed],
              "initial_sha256": init, "data_sha256": fp, "other_demand_sha256": batch_fingerprint(ba),
              "order_sha256": digest.hexdigest(), "updates": sum(x["updates"] for x in hist),
              "checkpoint_sha256": sha256_file(output / "e12.pt"), "history": hist})


def load_trained(root, arms, seed):
    loaded, manifests = {}, {}
    for a in ARMS:
        d = arms / f"{a}{seed}"
        mf = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        if (mf["seed"] != seed or mf["arm"] != a or mf["base_checkpoint"] != WEIGHTS[seed]
                or mf["checkpoint_sha256"] != sha256_file(d / "e12.pt")):
            raise ValueError("Missing or wrong training arm")
        m = load_model(root, seed)
        m.load_state_dict(torch.load(d / "e12.pt", weights_only=True), strict=True)
        loaded[a], manifests[a] = m, mf
    for k in ("initial_sha256", "data_sha256", "other_demand_sha256", "order_sha256", "updates"):
        if manifests["static"][k] != manifests["switch"][k]:
            raise ValueError(f"Unequal continuation protocol: {k}")
    if manifests["static"]["updates"] != EPOCHS * 192 // BATCH_SIZE:
        raise ValueError("Qualifying fixed-epoch run incomplete")
    return loaded, manifests


def score_mode(model, chart, topo, old, new, x0, x, h, z):
    incoming = fields(model, chart, topo, new, x)
    old_field = fields(model, chart, topo, old, x)
    first = {k: propose(model, chart, topo, x, x0, h, ob)[0]
             for k, ob in (("new", incoming), ("old", old_field))}
    amount, costs = equal_move(x, first, new, chart)
    result = np_continue(model, chart, topo, new, x0, x, h, incoming, z)
    net = float((torch.tensor(result["states"][-1], dtype=x.dtype) - x[0]).abs().sum()/2.)
    return {**result, "net": net, "common_first_material": amount, "first": costs}


@torch.no_grad()
def evaluate(root, arms, archive, out):
    if sha256_file(archive) != ARCHIVE_HASH:
        raise ValueError("Stage L archive differs from frozen file")
    records = json.loads(archive.read_text(encoding="utf-8"))["rows"]
    exact = {(r["n"], r["index"], r["seed"], r["direction"]): r for r in records}
    rows, manifests = [], {}
    for seed in range(2):
        base = load_model(root, seed)
        models, manifests[seed] = load_trained(root, arms, seed)
        for n, sample in SPECS:
            gs = generate_delaunay_dataset(8, n, n, regime=TASK["regime"], seed=sample, dtype=torch.float64,
                                           num_scenarios=recommended_fullcover_scenarios(n))
            for i in range(gs.batch_size):
                a = gs.slice(slice(i, i+1))
                b, _ = switch_demands(a)
                for direction, old, new in (("A_to_B", a, b), ("B_to_A", b, a)):
                    r = exact[n, i, seed, direction]
                    if (r["old"], r["new"]) != (batch_fingerprint(old), batch_fingerprint(new)):
                        raise ValueError("Stage L test input differs")
                    chart, topo = _chart(old), prepare_topology(old)
                    x0, path, bh, _ = prefix(base, chart, topo, old)
                    x = path[-1]
                    z = check_score(x, new, chart)
                    old_prefix_obs = [fields(base, chart, topo, old, state) for state in path[:-1]]
                    repl = score_mode(base, chart, topo, old, new, x0, x, bh, z)
                    torch.testing.assert_close(x, x.new_tensor(r["keep"]["states"][0])[None], atol=1e-11, rtol=1e-9)
                    torch.testing.assert_close(x.new_tensor(repl["cost"]), x.new_tensor(r["keep"]["cost"]),
                                               atol=1e-11, rtol=1e-9)
                    row = {"n": n, "index": i, "seed": seed, "direction": direction, "start": z,
                           "unit": r["unit"], "frozen": repl, "old": r["old"], "new": r["new"]}
                    for key, m in models.items():
                        h = None
                        for state, ob in zip(path[:-1], old_prefix_obs, strict=True):
                            _, h = m(ob, topo, h, chart, state, x0)
                        if not torch.any(h != 0):
                            raise ValueError("Missing inherited GRU state")
                        row[key] = score_mode(m, chart, topo, old, new, x0, x, h, z)
                        ux, up, uh, _ = prefix(m, chart, topo, old)
                        uz = check_score(up[-1], new, chart)
                        row[f"own_{key}"] = score_mode(m, chart, topo, old, new, ux, up[-1], uh, uz)
                    rows.append(row)
        print(f"Stage L replay seed {seed}: {len(rows)} completed paired cases", flush=True)
    if len(rows) != len(exact) or len(rows) != 64:
        raise ValueError("Incomplete Stage L paired suite")
    _write_json(out, {"rows": rows, "manifest": manifests, "archive_sha256": ARCHIVE_HASH})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("test", "train", "eval"))
    p.add_argument("--original", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, choices=(0, 1))
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--out", type=Path)
    p.add_argument("--arms", type=Path)
    p.add_argument("--archive", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    enable_strict_determinism(64120 + (args.seed or 0))
    if args.mode == "test":
        validate(args.original, torch.device(args.device))
    elif args.mode == "train":
        fit(args.original, args.out, args.arm, args.seed, torch.device(args.device))
    else:
        evaluate(args.original, args.arms, args.archive, args.out)


if __name__ == "__main__":
    main()
