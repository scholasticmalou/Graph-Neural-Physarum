"""W1 four-arm entry: the original D_match schedule with a zero or a physical edge slot."""

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
from statistics import median
import time

import torch

from run_neural_physarum_v2 import BATCH_SIZE, _chunks, _write_json
from src.determinism import enable_strict_determinism, sha256_file, sha256_tensors
from src.genfp_boundary_head import BoundaryMean
from src.genfp_water_load_observation import WaterLoadMean, load_slots, varying_reservoir_heads
from src.hanoi_hydraulics import track_gga_calls
from src.neural_physarum_v2 import uniform_native_shares
from src.physical_observables import hydraulic_batch, observe
from summarize_genfp_boundary_exposure import alignment, grad_vector
from summarize_genfp_boundary_heads import compare, directions
from train_genfp_boundary_exposure import EPOCHS, PANEL_HASH, train, val_key
from train_genfp_boundary_heads import SEEDS, STEPS, WaterCase, load_panels


ARMS = ("zero", "probe")
VIEWS = ("end", "late_best", "update_matched")
SPLITS = ("id", "ood")


def verify_panels(path, device):
    if sha256_file(path) != PANEL_HASH:
        raise ValueError("Original D_match panel required")
    return load_panels(path, device)


def unchanged(a, b):
    torch.testing.assert_close(a, b, atol=0., rtol=0.)


def gate(panels, device):
    torch.set_num_threads(1)
    enable_strict_determinism(3)
    ds, _, _, _ = verify_panels(panels, device)
    seq = [WaterCase(g.slice(slice(0, 3))) for g in ds["validation"]]
    base = BoundaryMean(metadata=False).double().to(device)
    treatments = [WaterLoadMean(enabled=enabled).double().to(device) for enabled in (False, True)]
    for m in treatments:
        m.load_state_dict(base.state_dict(), strict=False)
    dtype = torch.float64
    q = torch.tensor([[[1., 2., 0.]]], dtype=dtype, device=device)
    dh = q * 2.
    q0 = torch.tensor([[[3., -1., 1.]]], dtype=dtype, device=device)
    dh0 = q0 * 2.
    mask = torch.tensor([[True, True, False]], device=device)
    s = load_slots(q, dh, q0, dh0, mask)
    flip = q.new_tensor([1., -1., 1.])
    unchanged(s, load_slots(q*flip, dh*flip, q0*flip, dh0*flip, mask))
    if torch.equal(s, load_slots(q*flip, dh*flip, q0, dh0, mask)):
        raise ValueError("One-sided reversal was not detected")
    ix = torch.tensor([1, 0, 2], device=device)
    unchanged(s[:, ix], load_slots(q[..., ix], dh[..., ix], q0[..., ix], dh0[..., ix], mask[..., ix]))
    if torch.equal(s, load_slots(q, dh, q0[..., ix], dh0[..., ix], mask)):
        raise ValueError("Same-pipe correspondence was ignored")
    unchanged(s[:, 2], torch.zeros_like(s[:, 2]))
    if not (s.abs() < 1).all():
        raise ValueError("Feature escaped its bounded interval")
    for i, case in enumerate(seq):
        for m in [base, *treatments]:
            m.zero_grad(set_to_none=True)
        records = [case.trace(m) for m in (base, *treatments)]
        for rec in records[1:]:
            unchanged(torch.stack(records[0].shares), torch.stack(rec.shares))
            unchanged(torch.stack(records[0].actions), torch.stack(rec.actions))
        for rec in records:
            case.score(rec.shares[-1])["total"].mean().backward()
        original = dict(base.named_parameters())
        for m in treatments:
            for name, p in m.named_parameters():
                if name in original:
                    a, b = p.grad, original[name].grad
                    if a is None or b is None:
                        if a is not b:
                            raise ValueError("W1 changed an original gradient path")
                    else:
                        torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-10)
        expected = bool(i)
        if bool(treatments[0].load_projection.weight.grad.count_nonzero()):
            raise ValueError("The control learned from a zero slot")
        grad = treatments[1].load_projection.weight.grad
        if bool(grad.count_nonzero()) != expected or not grad.isfinite().all():
            raise ValueError("Unexpected gradient in the proposed observation encoder")
        bound = treatments[1].bind_graph(case.graph, case.topology)
        x = uniform_native_shares(case.chart).requires_grad_()
        g = hydraulic_batch(case.graph, case.topology)
        obs = observe(x, case.chart, g, case.topology, perturb=True, encoding="bounded",
                      pressure="tangent", keep_hydraulic_pair=expected)
        with track_gga_calls() as calls:
            slots = bound.physical_slots(obs, case.chart, x)
        if (slots.requires_grad or bool(slots.count_nonzero()) != expected
                or calls.nominal_calls or calls.n1_calls or calls.other_calls != int(expected)):
            raise ValueError("Missing, illegal, or unmetered physical load observation")
    eq = seq[0].graph
    fixed = torch.zeros_like(eq.node_mask).scatter_(1, eq.res_idx[:, None], True)
    if varying_reservoir_heads(replace(eq, res_mask=fixed)).any():
        raise ValueError("Single source was not exactly zero")
    print(f"W1 {device}: bounds, flipped/padded edges, same-pipe association, original rollout and gradients passed",
          flush=True)


def train_arm(args):
    named_arm = args.arm
    args.arm = "D_match"
    train(args, model_factory=lambda: WaterLoadMean(enabled=named_arm == "probe"))
    raw = json.loads((args.out / "run.json").read_text(encoding="utf-8"))
    enabled = named_arm == "probe"
    m = WaterLoadMean(enabled=enabled).double()
    m.load_state_dict(torch.load(args.out / "e24.pt", weights_only=True, map_location="cpu"))
    projection = float(m.load_projection.weight.detach().norm())
    if (projection > 0) != enabled:
        raise ValueError("Wrong terminal load projection on the enabled or zero arm")
    _write_json(args.out / "w1.json", {"w1_arm": named_arm, "projection_norm": projection,
                                     "run_sha256": sha256_file(args.out / "run.json"),
                                     "impl_sha256": sha256_file(Path(__file__)), "initial": raw["initial_sha256"]})


def paired_records(root, original):
    vals = {}
    for seed in SEEDS:
        vals[seed] = {}
        prior = json.loads((original / f"D_match{seed}" / "run.json").read_text(encoding="utf-8"))
        enable_strict_determinism(3 + seed*100)
        m = WaterLoadMean(enabled=False).double()
        shared = {k: v for k, v in m.state_dict().items() if not k.startswith("load_projection.")}
        if sha256_tensors(shared) != prior["initial_sha256"]:
            raise ValueError("Shared initialization differs from D_match")
        for arm in ARMS:
            d = root / f"{arm}{seed}"
            runfile = d / "run.json"
            a = json.loads(runfile.read_text(encoding="utf-8"))
            w = json.loads((d / "w1.json").read_text(encoding="utf-8"))
            if (a["seed"] != seed or a["arm"] != "D_match" or a["panel_sha256"] != PANEL_HASH
                    or a["order"] != prior["order"] or a["device"] != prior["device"]
                    or a["params"] != prior["params"] + 64 or a["initial_sha256"] != sha256_tensors(m.state_dict())
                    or w["w1_arm"] != arm or w["run_sha256"] != sha256_file(runfile)):
                raise ValueError("Unmatched W1 treatment protocol")
            if (len(a["history"]) != EPOCHS+1
                    or a["views"] != {"end": 24, "late_best": min(a["history"][20:], key=val_key)["epoch"],
                                      "update_matched": 12}):
                raise ValueError("Wrong freeze epoch or late selection")
            for r0, r in zip(prior["history"], a["history"], strict=True):
                for k in ("epoch", "updates", "exposure", "pure_eq_updates"):
                    if r[k] != r0[k]:
                        raise ValueError("Exposure and update counts changed")
                if arm == "zero" and r["epoch"] == 0 and (
                    r["service"] != r0["service"] or any(
                        not math.isclose(x, y, abs_tol=1e-8, rel_tol=1e-8)
                        for x, y in zip(r["log_ratio"], r0["log_ratio"], strict=True)
                    )
                ):
                    raise ValueError("Zero-arm initialization did not reproduce the original")
            for rec in a["checkpoints"].values():
                if rec["sha256"] != sha256_file(d / rec["file"]):
                    raise ValueError("Checkpoint fingerprint mismatch")
                for split in SPLITS:
                    ow = prior["checkpoints"]["24"]["evals"][split]["rows"]
                    nw = rec["evals"][split]["rows"]
                    if [r["witness"] for r in ow] != [r["witness"] for r in nw]:
                        raise ValueError("Unmatched challenge graph")
                    if any(len(p) != STEPS+1 for row in nw for p in row["paths"]):
                        raise ValueError("Missing points in the terminal trajectory")
            vals[seed][arm] = a
        vals[seed]["original"] = prior
    return vals


@torch.no_grad()
def time_case(case, model):
    model.empty_solve_seconds = []
    try:
        with track_gga_calls() as calls:
            t = time.perf_counter()
            case.trace(model)
            elapsed = time.perf_counter()-t
        details = {"graph_count": case.graph.batch_size, "total_s": elapsed,
                   "empty_s": sum(model.empty_solve_seconds), "empty_timed_calls": len(model.empty_solve_seconds),
                   "calls": calls.to_dict()}
        if (calls.nominal_calls != STEPS or calls.n1_calls
                or calls.other_calls != model.extra_observation_calls(case.graph, STEPS)
                or calls.other_calls != details["empty_timed_calls"]):
            raise ValueError("Timed replay has an unexpected solve count")
        return details
    finally:
        model.empty_solve_seconds = None


def grad_and_time(records, data, root):
    validation = [[WaterCase(g) for g in _chunks(head, BATCH_SIZE)] for head in data["validation"]]
    gradients, timings = {}, {}
    for seed, a in records.items():
        gradients[seed], timings[seed] = {}, {}
        for arm in ARMS:
            m = WaterLoadMean(enabled=arm == "probe").double().eval()
            cp = a[arm]["checkpoints"]["24"]["file"]
            m.load_state_dict(torch.load(root / f"{arm}{seed}" / cp, weights_only=True, map_location="cpu"))
            vectors = [[grad_vector(m, case) for case in family] for family in validation]
            totals = [sum(x*c.graph.batch_size for x,c in zip(v,f,strict=True))/20.
                      for v,f in zip(vectors,validation,strict=True)]
            gradients[seed][arm] = {"pooled": alignment(*totals),
                                    "per_batch": [alignment(a,b) for a,b in zip(*vectors,strict=True)]}
            timings[seed][arm] = {}
            for split in SPLITS:
                timings[seed][arm][split] = []
                for h in data[split]:
                    cs = [WaterCase(g) for g in _chunks(h, BATCH_SIZE)]
                    time_case(cs[0], m)
                    rs = [time_case(c,m) for _ in range(3) for c in cs]
                    timings[seed][arm][split].append({"rows": rs, "n": sum(x["graph_count"] for x in rs),
                                                     "median_batch_s": median(x["total_s"] for x in rs)})
    return gradients, timings


def summarize(args):
    torch.set_num_threads(1)
    data, _, _, _ = verify_panels(args.panels, "cpu")
    records = paired_records(args.out, args.original)
    table, flip = {}, {}
    for view in VIEWS:
        table[view], flip[view] = {}, {}
        for split in SPLITS:
            raw = {}
            for seed, vals in records.items():
                raw[seed] = {a: vals[a]["checkpoints"][str(vals[a]["views"][view])]["evals"][split]["rows"]
                             for a in ARMS}
                arch = vals["original"]
                raw[seed]["original"] = arch["checkpoints"][str(arch["views"][view])]["evals"][split]["rows"]
                raw[seed]["E"] = json.loads((args.original / f"E{seed}" / "run.json").read_text(encoding="utf-8"))[
                    "checkpoints"]["24"]["evals"][split]["rows"]
            by_arm = {k: raw[0][k]+raw[1][k] for k in (*ARMS, "original", "E")}
            table[view][split] = {"pool": [compare(by_arm["zero"], by_arm["probe"], h) for h in (0,1)],
                                  "probe_vs_archive": [compare(by_arm["original"], by_arm["probe"], h) for h in (0,1)],
                                  "zero_vs_archive": [compare(by_arm["original"], by_arm["zero"], h) for h in (0,1)],
                                  "equal_vs_E": compare(by_arm["E"], by_arm["probe"], 0),
                                  "by_seed": {s: {"W1": [compare(v["zero"], v["probe"], h) for h in (0,1)],
                                                  "equal_vs_E": compare(v["E"],v["probe"],0)}
                                              for s,v in raw.items()}}
            flip[view][split] = {a: directions(by_arm[a]) for a in (*ARMS, "original")}
    grads, timers = grad_and_time(records, data, args.out)
    size = sum(x["zero"]["verified_flips"] for x in flip["end"].values())
    b0 = sum(x["zero"]["both_signs_correct"] for x in flip["end"].values())
    b1 = sum(x["probe"]["both_signs_correct"] for x in flip["end"].values())
    archived_both = sum(x["original"]["both_signs_correct"] for x in flip["end"].values())
    if size != 40 or archived_both != 3:
        raise ValueError("Archived W0 direction baseline did not reproduce")
    replay = {}
    for seed, rec in records.items():
        drift = [{"epoch": a["epoch"],
                  "max_log_delta": max(abs(x-y) for x,y in zip(a["log_ratio"], b["log_ratio"], strict=True)),
                  "same_service": a["service"] == b["service"]}
                 for a,b in zip(rec["zero"]["history"], rec["original"]["history"], strict=True)]
        replay[seed] = {"rounds": drift, "strict_archive_replay": all(
            r["same_service"] and r["max_log_delta"] <= 1e-8 for r in drift)}
    _write_json(args.out / "W1_summary.json", {"table": table, "direction": flip, "validation_cosines": grads,
                                             "timing": timers, "both": [b0,b1], "archive_both": archived_both,
                                             "historical_zero_replay": replay, "total_flips": size})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("test", "train", "summarize"))
    p.add_argument("--panels", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--original", type=Path)
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    args = p.parse_args()
    if args.mode == "test":
        gate(args.panels, args.device)
    elif args.mode == "train":
        train_arm(args)
    else:
        summarize(args)


if __name__ == "__main__":
    main()
