"""W0: forward-only, same-material load intervention on paired head panels."""

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from src.determinism import enable_strict_determinism, sha256_file
from src.hanoi_hydraulics import HW_ALPHA, solve_hazen_williams
from src.neural_physarum_v2 import uniform_native_shares
from train_genfp_boundary_exposure import PANEL_HASH
from train_genfp_boundary_heads import load_panels
from water_boundary_head_pair import (
    ADAPTER, MIN_RELATIVE_GAIN, SERVICE_TOL_M, choose_witnesses, move_material, paired_panel,
)


SHUFFLES = 32
SCORE_TOL = 1e-10
FLOW_TOL = 1e-10
FRESH_SPECS = {"id": (72, 18, 26, 51276), "ood": (96, 38, 46, 61276)}
STRATUM = {"id": 12, "ood": 8}


def readout(q, drop, empty, x):
    # Empty records are represented in the loaded-flow orientation.
    z = x.clamp_min(torch.finfo(x.dtype).tiny)
    full = (q * drop).mean(0) / z
    dual = full - (1. + 1. / HW_ALPHA) * (q.abs() * empty[..., 1]).mean(0) / z
    return full, dual


def empty_records(full_q, zero_q, zero_drop):
    return torch.stack((zero_q, zero_drop), -1) * full_q.sign().unsqueeze(-1)


def shuffle_record(record, valid, rng):
    idx = valid.nonzero().flatten()
    donor = idx[torch.as_tensor(rng.permutation(len(idx)))]
    shuffled = record.clone()
    shuffled[:, idx] = record[:, donor]
    return shuffled


def direction(score, recv, donor, valid):
    gap = (score[recv] - score[donor]).item()
    scale = score[valid].abs().max().item()
    return int(np.sign(gap)) if abs(gap) > SCORE_TOL * max(1., scale) else 0


def self_checks():
    q = torch.tensor([[2., -1., 3., 0.]], dtype=torch.float64)
    drop = 2. * q
    zero_drop = torch.tensor([[1., -3., -.5, 0.]], dtype=q.dtype)
    x = q.new_full((4,), .25)
    valid = torch.tensor([True, True, True, False])
    flip = q.new_tensor([-1., 1., -1., 1.])
    first = empty_records(q, zero_drop, zero_drop)
    second = empty_records(q * flip, zero_drop * flip, zero_drop * flip)
    torch.testing.assert_close(first, second, atol=0, rtol=0)
    a, b = readout(q, drop, first, x)
    torch.testing.assert_close(b, readout(q * flip, drop * flip, second, x)[1], atol=0, rtol=0)
    torch.testing.assert_close(a, readout(q, drop, torch.zeros_like(first), x)[1], atol=0, rtol=0)
    draws = [shuffle_record(first, valid, np.random.default_rng(i)) for i in range(SHUFFLES)]
    for item in draws:
        torch.testing.assert_close(item[:, -1], first[:, -1], atol=0, rtol=0)
        assert sorted(map(tuple, item[0, valid].tolist())) == sorted(map(tuple, first[0, valid].tolist()))
    assert any(not torch.equal(item, first) for item in draws)
    assert any(not torch.equal(readout(q, drop, item, x)[1], b) for item in draws)
    assert direction(a, 0, 0, valid) == 0


def service(graph, heads):
    user = graph.node_mask & ~graph.effective_res_mask()
    deficit = (graph.effective_h_min()[:, None] - heads).masked_fill(~user[:, None], -torch.inf)
    return deficit.amax((1, 2)) <= SERVICE_TOL_M


def validate_balance(g, st):
    # Check the direction convention independently of the solver's residual.
    u, v = g.edge_index.unbind(1)
    q = st["Q"]
    edges = g.edge_mask[:, None]
    if not all(torch.isfinite(st[key]).all() for key in ("Q", "dH", "H")):
        raise ValueError("Nonfinite hydraulic solution")
    exp = lambda index: index[:, None].expand(-1, g.num_scenarios, -1)
    H = st["H"]
    drop = H.gather(-1, exp(u)) - H.gather(-1, exp(v))
    torch.testing.assert_close(st["dH"] * edges, drop * edges, atol=1e-9, rtol=1e-9)
    net = torch.zeros_like(H).scatter_add_(-1, exp(u), -q * edges).scatter_add_(-1, exp(v), q * edges)
    r = g.effective_res_mask()
    axis = (g.node_mask & ~r)[:, None].expand_as(H)
    torch.testing.assert_close(net[axis], g.demands[axis], atol=1e-9, rtol=1e-9)
    fixed = r[:, None].expand_as(H)
    torch.testing.assert_close(H[fixed], g.effective_res_heads()[:, None].expand_as(H)[fixed],
                               atol=1e-9, rtol=1e-9)


@torch.no_grad()
def case(g, witnesses, *, equal, split, condition):
    chart = ADAPTER.coordinates(g)
    x = uniform_native_shares(chart)
    full = solve_hazen_williams(chart.to_native(x), g)
    empty_graph = replace(g, demands=torch.zeros_like(g.demands))
    empty = solve_hazen_williams(chart.to_native(x), empty_graph)
    validate_balance(g, full)
    validate_balance(empty_graph, empty)
    if equal and (empty["Q"].abs().amax() > FLOW_TOL or empty["dH"].abs().amax() > 1e-9):
        raise ValueError("Equal-head empty flow was not zero")
    if not service(g, full["H"]).all():
        raise ValueError("Panel lost common loaded-state service")
    recv = torch.tensor([w["receiver"] for w in witnesses])
    donor = torch.tensor([w["donor"] for w in witnesses])
    moved = move_material(x, recv, donor, x.new_tensor([w["volume"] for w in witnesses]))
    chart.require_feasible(moved, atol=1e-12)
    label_state = solve_hazen_williams(chart.to_native(moved), g)
    validate_balance(g, label_state)
    cost = lambda sol: (sol["Q"] * sol["dH"] * g.edge_mask[:, None]).sum(-1).mean(-1)
    truth = cost(label_state) / cost(full) - 1.
    torch.testing.assert_close(truth, x.new_tensor([w["exact_relative_gain"][condition] for w in witnesses]),
                               atol=1e-9, rtol=1e-6)
    keep = service(g, label_state["H"])
    gauge = empty_records(full["Q"], empty["Q"], empty["dH"])
    rows = []
    for i in range(g.batch_size):
        q, d, e, v = full["Q"][i], full["dH"][i], gauge[i], g.edge_mask[i]
        a, b = readout(q, d, e, x[i])
        get_sign = lambda s: direction(s, recv[i], donor[i], v)
        if equal and get_sign(a) != get_sign(b):
            raise ValueError("Zero probe changed equal-head ranking")
        r = np.random.default_rng(91811 + i + 1000 * condition + 10000 * (split == "ood"))
        nulls = [readout(q, d, shuffle_record(e, v, r), x[i])[1] for _ in range(SHUFFLES)]
        if equal and any(get_sign(vv) != get_sign(a) for vv in nulls):
            raise ValueError("Zero probe changed shuffled equal-head ranking")
        known = ((recv[i] != donor[i]) and keep[i] and truth[i].abs() >= MIN_RELATIVE_GAIN)
        rows.append({"truth": -int(truth[i].sign()) if known else 0,
                     "relative_change": truth[i].item(), "material_moved": witnesses[i]["volume"],
                     "label_service": bool(keep[i]), "loaded_only": get_sign(a), "aligned": get_sign(b),
                     "shuffled": [get_sign(y) for y in nulls],
                     "valid_scenario_edges": q[:, v].numel(),
                     "near_zero_loaded": int((q[:, v].abs() <= FLOW_TOL).sum()),
                     "near_zero_empty": int((empty["Q"][i][:, v].abs() <= FLOW_TOL).sum()),
                     "receiver_donor_loaded": [float(a[recv[i]]), float(a[donor[i]])],
                     "receiver_donor_aligned": [float(b[recv[i]]), float(b[donor[i]])]})
    return rows


def summarize(witnesses, eq, alt, expected):
    pairs = [{"graph": w["graph"], "receiver": w["receiver"], "donor": w["donor"],
              "archived_flip": w["valid"], "eq": a, "alt": b}
             for w, a, b in zip(witnesses, eq, alt, strict=True)]
    flips, controls, other = [], [], []
    for p in pairs:
        y0, y1 = p["eq"]["truth"], p["alt"]["truth"]
        if p["archived_flip"]:
            if y0 * y1 != -1:
                raise ValueError("Archived flip no longer a valid finite witness")
            flips.append(p)
        elif y0 * y1 == 1:
            controls.append(p)
        else:
            other.append(p)
    if len(flips) != expected:
        raise ValueError("Unexpected positive stratum size")
    correct = lambda p, k: all(p[h][k] == p[h]["truth"] for h in ("eq", "alt"))
    n = {k: sum(correct(p, k) for p in flips) for k in ("loaded_only", "aligned")}
    shuffled = [sum(all(p[h]["shuffled"][i] == p[h]["truth"] for h in ("eq", "alt"))
                for p in flips) for i in range(SHUFFLES)]
    false = {k: sum(p["eq"][k] * p["alt"][k] == -1 for p in controls)
             for k in ("loaded_only", "aligned")}
    p95 = sorted(shuffled)[math.ceil(.95 * SHUFFLES) - 1]
    gate = n["aligned"] > max(n["loaded_only"], p95) and false["aligned"] <= false["loaded_only"]
    return {"flips": len(flips), "clear_same_sign_controls": len(controls),
            "unresolved_controls": len(other), "correct": n,
            "aligned_only": sum(correct(p, "aligned") and not correct(p, "loaded_only") for p in flips),
            "loaded_only_only": sum(correct(p, "loaded_only") and not correct(p, "aligned") for p in flips),
            "shuffled": shuffled, "shuffled_p95": p95, "false_flips": false, "passed": gate,
            "pairs": pairs}


def panel(data, witnesses):
    result = {}
    for split, (eq, alt) in data.items():
        a = case(eq, witnesses[split], equal=True, split=split, condition=0)
        b = case(alt, witnesses[split], equal=False, split=split, condition=1)
        result[split] = summarize(witnesses[split], a, b, STRATUM[split])
    return result


def fresh_panel(archived):
    data, labels = {}, {}
    used = {r["graph"] for w in archived.values() for r in w}
    for split, spec in FRESH_SPECS.items():
        eq, alt = paired_panel(spec)
        records = choose_witnesses(eq, alt)  # Offline labels only; readout never sees gradients.
        if used & {r["graph"] for r in records}:
            raise ValueError("Fresh panel overlaps historical diagnostic topologies")
        pos = [i for i, r in enumerate(records) if r["valid"]]
        neg = [i for i, r in enumerate(records) if not r["valid"]]
        take = STRATUM[split]
        if min(len(pos), len(neg)) < take:
            raise ValueError(f"Fresh panel stratum empty for {split}: {len(pos)}/{len(records)}")
        idx = sorted(pos[:take] + neg[:take])
        data[split] = (eq.slice(torch.tensor(idx)), alt.slice(torch.tensor(idx)))
        labels[split] = [records[i] for i in idx]
    return panel(data, labels)


def main(panels, out):
    start = time.perf_counter()
    torch.set_num_threads(1)
    enable_strict_determinism(11)
    self_checks()
    digest = sha256_file(panels)
    if digest != PANEL_HASH:
        raise ValueError("Not the frozen equal-exposure panel")
    data, witnesses, _, _ = load_panels(panels, "cpu")
    result = panel({k: data[k] for k in STRATUM}, witnesses)
    fresh = fresh_panel(witnesses) if all(r["passed"] for r in result.values()) else None
    obj = {"panel_sha256": digest, "score_tolerance": SCORE_TOL, "flow_tolerance": FLOW_TOL,
           "fixed_shuffles": SHUFFLES, "archived": result, "fresh": fresh,
           "elapsed_s": time.perf_counter() - start}
    out.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for name, measure in (("archived", result), ("fresh", fresh)):
        if measure is not None:
            for split, record in measure.items():
                print(name, split, {k: v for k, v in record.items() if k != "pairs"}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    main(args.panels, args.out)
