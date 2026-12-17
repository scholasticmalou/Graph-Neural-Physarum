"""Explain old W0 false directions; do not refit or evaluate a new policy."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from diagnose_genfp_water_load_response import FRESH_SPECS, PANEL_HASH, empty_records, readout, service
from src.determinism import batch_fingerprint, enable_strict_determinism, sha256_file
from src.hanoi_hydraulics import HW_ALPHA, HW_KAPPA, HANOI_COST_GAMMA, solve_hazen_williams
from src.neural_physarum_v2 import uniform_native_shares
from train_genfp_boundary_heads import load_panels
from water_boundary_head_pair import ADAPTER, dissipation_gradient, move_material, paired_panel


W0_HASH = "6a77bbecbe8d41d3fc125910689fbf9dbb6e919a3b048289d6706b3ad144289c"
FRACTIONS = (0.001, 0.01, 0.1, 0.25, 0.5, 1.0)


def harmful(pair):
    same = pair["eq"]["truth"] * pair["alt"]["truth"] == 1
    flip = pair["eq"]["aligned"] * pair["alt"]["aligned"] == -1
    regressed = any(pair[h]["loaded_only"] == pair[h]["truth"] and
                    pair[h]["aligned"] == -pair[h]["truth"] for h in ("eq", "alt"))
    return same and flip and regressed


def tangent_boundary_drop(graph, loaded):
    u, v = graph.edge_index[0, :, graph.edge_mask[0]]
    g = loaded["g_tan"][0, :, graph.edge_mask[0]]
    n = graph.num_nodes
    B = g.new_zeros((g.shape[-1], n))
    edge = torch.arange(g.shape[-1])
    B[edge, u], B[edge, v] = 1., -1.
    fixed = graph.effective_res_mask()[0]
    free = graph.node_mask[0] & ~fixed
    heads = graph.effective_res_heads()[0].expand(g.size(0), -1).clone()
    L = B.T @ (g[..., None] * B)
    rhs = -(L[:, free, :] @ heads[..., None]).squeeze(-1)
    heads[:, free] = torch.linalg.solve(L[:, free][:, :, free], rhs[..., None]).squeeze(-1)
    drop = heads @ B.T
    residual = (g * drop) @ B[:, free]
    if residual.abs().amax().item() > 1e-8:
        raise ValueError("Harmonic solve failed free-node balance")
    out = loaded["dH"][0].new_zeros(loaded["dH"][0].shape)
    out[:, graph.edge_mask[0]] = drop
    return out


@torch.no_grad()
def audit(graph, pair):
    witness = pair["alt"]
    i, j = pair["receiver"], pair["donor"]
    chart = ADAPTER.coordinates(graph)
    x = uniform_native_shares(chart)
    native = chart.to_native(x)
    full = solve_hazen_williams(native, graph, return_tangent=True)
    empty = solve_hazen_williams(native, replace(graph, demands=torch.zeros_like(graph.demands)))
    drop_h = tangent_boundary_drop(graph, full)
    q, d = full["Q"][0], full["dH"][0]
    zeros = torch.zeros_like(drop_h)
    _, s0 = readout(q, d, empty_records(q, empty["Q"][0], empty["dH"][0]), x[0])
    _, sh = readout(q, d, empty_records(q, zeros, drop_h), x[0])
    _, sh_shift = readout(-q, -d, empty_records(-q, zeros, -drop_h), x[0])
    torch.testing.assert_close(sh, sh_shift, atol=0, rtol=0)
    y, grad = dissipation_gradient(x, chart, graph)
    amount = witness["material_moved"]
    # Report slopes as predicted relative cost change over the full recorded move.
    slope = (grad[0, i] - grad[0, j]) * amount / y[0]
    factor = -HW_KAPPA / HANOI_COST_GAMMA * amount * 9.81 / y[0]
    tangent, zero = (float(factor * (s[i] - s[j])) for s in (sh, s0))
    torch.testing.assert_close(x.new_tensor(tangent), slope, atol=2e-10, rtol=2e-6)
    if -int(torch.sign(x.new_tensor(zero))) != witness["aligned"]:
        raise ValueError("W0 sign not reproduced")
    path = []
    for f in FRACTIONS:
        state = move_material(x, torch.tensor([i]), torch.tensor([j]), x.new_tensor([amount * f]))
        chart.require_feasible(state, atol=1e-12)
        sol = solve_hazen_williams(chart.to_native(state), graph)
        diff = float(sol["mean_diss_kw"][0] / y[0] - 1.)
        path.append({"fraction": f, "relative_cost_change": diff, "service": bool(service(graph, sol["H"])[0])})
    torch.testing.assert_close(x.new_tensor(path[-1]["relative_cost_change"]),
                               x.new_tensor(witness["relative_change"]), atol=1e-9, rtol=1e-6)
    tiny = path[0]["relative_cost_change"] / FRACTIONS[0]
    if slope.item() * tiny <= 0:
        raise ValueError("Loaded derivative must have same sign as independent tiny transfer")
    return {"graph": pair["graph"], "receiver": i, "donor": j, "amount": amount,
            "full_move_linear_prediction": slope.item(), "tangent_prediction": tangent,
            "empty_prediction": zero, "sweep": path,
            "working_point_wrong": zero * tangent < 0,
            "curvature_flips_sign": tiny * path[-1]["relative_cost_change"] < 0}


def main(args):
    if sha256_file(args.panels) != PANEL_HASH or sha256_file(args.w0) != W0_HASH:
        raise ValueError("Expected the original W0 panel and result")
    torch.set_num_threads(1)
    enable_strict_determinism(11)
    archived, _, _, _ = load_panels(args.panels, "cpu")
    W0 = json.loads(args.w0.read_text(encoding="utf-8"))
    out = {"newly_wrong": {}, "non_flip_protection": {}}
    for area in ("archived", "fresh"):
        for split in ("id", "ood"):
            pairs = W0[area][split]["pairs"]
            rewrite = out["non_flip_protection"][f"{area}/{split}"] = {
                "new_wrong_false_flip": [p["graph"] for p in pairs if harmful(p)],
                "still_same_direction_not_necessarily_correct": {
                    key: sum(p["eq"]["truth"] * p["alt"]["truth"] == 1 and
                             p["eq"][key] * p["alt"][key] != -1 for p in pairs)
                    for key in ("loaded_only", "aligned")},
                "old_false": W0[area][split]["false_flips"],
            }
            misses = [p for p in pairs if p["alt"]["truth"] != 0 and
                      p["alt"]["loaded_only"] == p["alt"]["truth"] and
                      p["alt"]["aligned"] == -p["alt"]["truth"]]
            if not misses:
                continue
            eq, alt = archived[split] if area == "archived" else paired_panel(FRESH_SPECS[split])
            ids = {batch_fingerprint(eq.slice(slice(i, i + 1))): i for i in range(eq.batch_size)}
            out["newly_wrong"][f"{area}/{split}"] = [
                audit(alt.slice(slice(ids[p["graph"]], ids[p["graph"]] + 1)), p) for p in misses]
    cases = [r for records in out["newly_wrong"].values() for r in records]
    if len(cases) != 3 or not any(r["graph"].startswith("bf457ac9") for r in cases):
        raise ValueError("Did not reproduce the three newly wrong W0 directions")
    if [h[:8] for h in out["non_flip_protection"]["fresh/ood"]["new_wrong_false_flip"]] != ["bf457ac9"]:
        raise ValueError("Failed to distinguish a regression from a correction of one side")
    args.out.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panels", required=True, type=Path)
    p.add_argument("--w0", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    main(p.parse_args())
