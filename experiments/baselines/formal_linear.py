"""Locked Suite A. Launch under PYTHONPATH=.:experiments with np/ pointing at the 12-09 linear run."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean
import time

import numpy as np
import torch

from experiments.baselines.fsnet_linear import (
    GraphFSNetLinear, LINEAR_DIFF_ITERS, LINEAR_SOLVER, LINEAR_DISTANCE_WEIGHT,
    LinearMaterialRepair, load_author_solver, max_material_violation)
from experiments.baselines.pinet_projection import GraphPiNet, pinet_project
from run_genfp_factorized import _load_suite_a_train_val
from run_np_linear_stability import sparsify
from run_neural_physarum_v2 import (TASK, _chart, _chunks, _score, _read_references,
                                    _score_components, _write_json)
from src.determinism import batch_fingerprint, enable_strict_determinism, sha256_file
from src.neural_physarum_v2 import NeuralPhysarumV2, rollout

TOL = 1e-6
ROOT = Path("np")
A = load_author_solver(Path("fsnet_author/utils/lbfgs.py"))


def read(f):
    return json.loads(f.read_text())


def historical(seed):
    return ROOT / ("accelerated" if seed >= 2 else "") / "sparse" / f"seed{seed}"


def datasets(seed):
    src = historical(seed)
    manifest = read(src / "protocol.json")
    tr, val = _load_suite_a_train_val(torch.device("cpu"))
    tr, idx = sparsify(tr)
    refs = ROOT / "sparse_refs.json"
    assert manifest["task"] == TASK and manifest["seed"] == seed
    assert idx == manifest["sparse_indices"] and len(idx) == 48
    assert batch_fingerprint(tr) == manifest["training_sha256"] == "b67fa37b5c4a10226222da150fdc7acff3b76e525693fb6e1c9324b3ea5850cc"
    assert batch_fingerprint(val) == manifest["selection_sha256"] == "f7cd68c96eb84f4c6f02409541ae02c1a11c7f93b7d9b12018f02515af5ce8b1"
    assert sha256_file(refs) == manifest["references_sha256"] == "663e67866b046d30a02995985c018f451b1a6e57603bd3be84a4dbf16ac78d7c"
    assert sha256_file(src/"rung3/best.pt") == manifest["models"]["3"]["checkpoint_sha256"]
    assert len(manifest["models"]["3"]["history"]) == 36
    rng = np.random.default_rng(seed)
    order = np.stack([rng.permutation(192) for _ in range(35)])
    meta = {k:manifest[k] for k in ("task","seed","sparse_indices","training_sha256","selection_sha256","references_sha256")}
    meta.update(order_sha256=hashlib.sha256(order.tobytes()).hexdigest(),
                np_ckpt=manifest["models"]["3"]["checkpoint_sha256"], np_epoch=manifest["models"]["3"]["best_epoch"])
    return tr, val, _read_references(tr, refs), order, meta


def model_for(method):
    if method == "np":
        model = NeuralPhysarumV2(3, width=32, observation_encoding="bounded")
    elif method == "pi":
        model = GraphPiNet(water=False)
    else:
        model = GraphFSNetLinear(full_interval=method=="fsbox")
    return model.double()


class CountedRepair(LinearMaterialRepair):
    def __init__(self, chart):
        super().__init__(chart)
        self.residual_calls = 0
        self.grad_calls = 0

    def eq_resid(self, _, y):
        self.residual_calls += 1
        self.grad_calls += int(torch.is_grad_enabled() and y.requires_grad)
        return super().eq_resid(_, y)


def predict(method, model, g, chart, train=False):
    stats = dict(physics_states=1, admm=0, repair_merit=0, repair_grad=0)
    if method == "np":
        with torch.no_grad():
            y = rollout(model, chart, g, steps=15).shares[-1]
        stats["physics_states"] = 15
        return y, 0., stats
    if method == "pi":
        count = []
        with torch.set_grad_enabled(train):
            raw = model.predict_raw(g, chart, uncapped=model.uncapped)
            y = pinet_project(raw, chart, stats_box=count, require_fixed_point=True)
        stats["admm"] = count[0]
        return y, 0., stats
    with torch.set_grad_enabled(train):
        raw = model(g, chart, uncapped=model.uncapped)
    problem = CountedRepair(chart)
    config = A.LBFGSConfig(**LINEAR_SOLVER)
    if train:
        y = A.hybrid_lbfgs_solve(None, raw, problem, max_diff_iter=LINEAR_DIFF_ITERS, config=config)
    else:
        y = A.nondiff_lbfgs_solve(None, raw, problem, config=config).detach()
    stats.update(repair_merit=problem.residual_calls, repair_grad=problem.grad_calls)
    extra = 0.
    if train:
        extra = LINEAR_DISTANCE_WEIGHT * (y-raw).square().sum(1).mean()
        eq = problem.eq_resid(None, raw).square().sum(1).mean()
        ine = problem.ineq_resid(None, raw).square().sum(1).mean()
        if max(float(eq.detach()), float(ine.detach())) >= 1e3:
            extra = extra + 10.*(eq + ine)
    return y, extra, stats


def score(y, graph, chart, task=TASK):
    assert torch.isfinite(y).all()
    v = max_material_violation(y.detach(), chart).item()
    valid = bool((y[chart.edge_mask] > 0).all())
    row = dict(positive=valid, residual=v, feasible=valid and v <= TOL, strict=valid and v <= 1e-10,
               J=None, nominal=None, fault=None, fallbacks=None, score_solves=0)
    if valid:
        with torch.no_grad():
            nom, fault, direct = _score_components(y, graph, chart, task=task)
            w = task["lambda_fail"]
            j = nom.item() if fault is None else (1-w)*nom.item()+w*fault.item()
            assert j > 0 and math.isfinite(j)
            row.update(J=j, nominal=nom.item(), fault=None if fault is None else fault.item(),
                       fallbacks=int(direct),score_solves=1)
    return row


def train(method, seed, root, cost=False, uncapped=False, *, data=None, task=TASK):
    if method == "pi":
        assert len(read(Path("parity.json"))) == 2
    else:
        assert read(Path("fs_native.json"))["qp_gate"]
    tr, val, refs, order, info = datasets(seed) if data is None else data
    root.mkdir(exist_ok=False, parents=True)
    torch.manual_seed(100*seed+3)
    model = model_for(method)
    model.uncapped = uncapped
    # Preserve the adapters' previously declared optimizer settings, not their old splits or selector.
    opt = (torch.optim.AdamW(model.parameters(), lr=.0025, weight_decay=.0001) if method == "pi"
           else torch.optim.Adam(model.parameters(), lr=.0005))
    info.update(method=method, uncapped=uncapped, parameters=sum(p.numel() for p in model.parameters()),
                optimizer=type(opt).__name__, lr=opt.param_groups[0]['lr'], validation="max feasible then min arithmetic J",
                batch=8, tolerance=TOL, source=sha256_file(Path(__file__)))
    _write_json(root/"setup.json",info)
    best, rows, start, updates = None, [], time.perf_counter(), 0
    for ep in range(2 if cost else 36):
        model.train()
        losses, skipped, max_v = [], [], 0.
        if ep:
            for j, ids in enumerate(order[ep-1].reshape(24,8)):
                index = torch.as_tensor(ids)
                g = tr.slice(index)
                chart = _chart(g, task)
                opt.zero_grad(set_to_none=True)
                y, reg, _ = predict(method, model, g, chart, True)
                assert torch.isfinite(y).all()
                max_v = max(max_v, float(max_material_violation(y.detach(), chart).max()))
                if not bool((y.detach()[chart.edge_mask] > 0).all()):
                    skipped.append(j)
                    continue
                obj, _ = _score(y,g,chart,task=task)
                loss = (obj / refs[index]).log().mean() + reg
                if not torch.isfinite(loss):
                    raise FloatingPointError((method,seed,ep,j))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                opt.step()
                updates += 1
                losses.append(loss.item())
        model.eval()
        vals = []
        for g in _chunks(val,1):
            chart = _chart(g, task)
            y, _, _ = predict(method,model,g,chart)
            out = score(y,g,chart,task)
            if out["feasible"]:
                vals.append(out["J"])
        key = (-len(vals), fmean(vals) if vals else math.inf)
        row = dict(epoch=ep, ok=len(vals), val_J=key[1] if vals else None, steps=updates, skipped=skipped,
                   max_train_residual=max_v, loss=fmean(losses) if losses else None, seconds=time.perf_counter()-start)
        if best is None or key < best:
            best = key
            torch.save(dict(state_dict=model.state_dict(),epoch=ep,seed=seed),root/"best.pt")
            info.update(epoch=ep,ckpt=sha256_file(root/"best.pt"))
        rows.append(row)
        _write_json(root/"history.json",rows)
        print(method,seed,ep,updates,key,round(row["seconds"],2),flush=True)
    info.update(steps=updates,seconds=rows[-1]["seconds"],permutations=len(rows)-1)
    _write_json(root/"done.json",info)


def evaluate(method, seed, root):
    from eval_genfp_factorized_main import _groups
    *_, info = datasets(seed)
    hist = read(historical(seed)/"formal.json")
    assert hist["seed"] == seed and hist["checkpoint_sha256"] == info["np_ckpt"]
    old = {(r["group"],r["key"],r["idx"]): r for r in hist["records"]}
    if method == "np":
        root.mkdir(exist_ok=False, parents=True)
        path = historical(seed)/"rung3/best.pt"
        info.update(ckpt=info["np_ckpt"],epoch=info["np_epoch"],steps=840,method=method)
    else:
        done = read(root/"done.json")
        assert all(info[k] == done[k] for k in info) and done["permutations"] == 35
        info = done
        path = root/"best.pt"
    assert info["ckpt"] == sha256_file(path)
    model = model_for(method).eval()
    model.uncapped = info.get("uncapped",False)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state_dict"])
    rows, designs = [], []
    for group,key,pool in _groups():
        fp = batch_fingerprint(pool)
        for idx,g in enumerate(_chunks(pool,1)):
            expected = old.pop((group,key,idx))
            assert expected["archive_inputs_sha256"] == fp,(group,key,idx,fp,expected["archive_inputs_sha256"])
            chart = _chart(g)
            start = time.perf_counter()
            y, _, stats = predict(method, model, g, chart)
            end = time.perf_counter()
            try:
                row = score(y,g,chart)
            except FloatingPointError as exc:
                if str(exc) != "Kirchhoff mass balance residual exceeds tolerance":
                    raise
                v = max_material_violation(y.detach(), chart).item()
                row = dict(positive=bool((y[chart.edge_mask] > 0).all()), residual=v,
                           feasible=False, strict=False, J=None, nominal=None, fault=None,
                           fallbacks=None, score_solves=1, failure=str(exc))
                print("unverified_score", method, seed, group, key, idx, v, flush=True)
            row.update(seconds=end-start, scoring_seconds=time.perf_counter()-end,**stats)
            row.update(group=group,key=key,idx=idx,seed=seed,method=method,inputs=batch_fingerprint(g),
                       pool=fp,ref=expected["reference"],archived_J=expected["checkpoints"]["15"]["objective"])
            rows.append(row)
            designs.append(y.detach().cpu())
    assert not old and len(rows)==128
    torch.save(designs,root/"designs.pt")
    _write_json(root/"frozen.json",dict(model=info, archive=hist["archive_sha256"],rows=rows))
    print(method,seed,len(rows),sum(r["feasible"] for r in rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("method",choices=["np","pi","fs","fsbox"])
    ap.add_argument("seed",type=int,choices=range(5))
    ap.add_argument("stage",choices=["cost","train","evaluate"])
    ap.add_argument("--uncapped", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)
    enable_strict_determinism(args.seed)
    assert not args.uncapped or args.method!="np"
    root = Path("linear_free" if args.uncapped else "linear")/(args.method+str(args.seed)+("_cost" if args.stage=="cost" else ""))
    if args.stage=="evaluate":
        evaluate(args.method, args.seed, root)
    else:
        assert args.method!="np"
        train(args.method, args.seed, root, args.stage=="cost",args.uncapped)


if __name__=="__main__":
    main()
