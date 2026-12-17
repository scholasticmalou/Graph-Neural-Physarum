"""Read-only sweep on the sealed E24 synthetic location witnesses."""

import csv
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from audit_frozen_locations import SHARDS, batch_heads, snapshots
from audit_frozen_paths import State, setup
from audit_reverse_service import BAND, EPS, EVIDENCE, TOL, bounded, prepare, trace_flow
from src.hanoi_hydraulics import track_gga_calls


OUT = Path(__file__).resolve().parent / 'GENFP_SERVICE_REACH_2026-12-13'


def fields(H, b, users, scale, kernels, downstream, leverage, valid, lead, worst):
    # The worst-scenario convention reproduces the prior audit. The other
    # convention generates sources per scenario, then takes the edgewise max.
    raw = (H - b) / scale
    positive = np.maximum(lead - raw, 0.) * users
    src = positive / np.hypot(positive, BAND)
    if worst:
        active = H == H.min(0)
        src *= active / active.sum(0)
    load = np.einsum('sev,sv->se', kernels, src)
    aggregate = np.sum if worst else np.max
    lam = aggregate(load, axis=0)
    phi = aggregate(load * leverage, axis=0)
    reference = leverage[:, valid].mean() + 1e-12
    forward = aggregate(np.einsum('sev,sv->se', downstream, src), axis=0)
    return np.stack((bounded(lam), phi / (phi + reference), bounded(forward)), axis=-1)


def inspect_pair(a, b, pair, incidence):
    delta = a[:, :2] - b[:, :2]
    e, f = pair
    out = {}
    for tag, signal in [('before', a), ('after', b)]:
        up, phi, down = signal[e] - signal[f]
        out['lambda_' + tag] = float(up)
        out['phi_' + tag] = float(phi)
        out['negative_down_' + tag] = float(-down)
        out['up_minus_down_' + tag] = float(up - down)
    # Edge -> node -> edge via shared endpoints. The fixed linear mean is
    # a probe of available information, independent of the trained readout.
    support = np.max(abs(delta), axis=1)
    avg = incidence / np.maximum(incidence.sum(1, keepdims=True), 1)
    for depth in range(3):
        out[f'reach{depth}'] = float(max(support[e], support[f]))
        out[f'contrast{depth}'] = float(np.max(abs(delta[e] - delta[f])))
        if depth < 2:
            node_max = (incidence * support).max(1)
            support = (incidence.T * node_max).max(1)
            delta = .5 * incidence.T @ (avg @ delta)
    return out


def check_small_transfers(state, x, rec):
    """Use centered, budget-neutral differences only on the preselected lost cases."""
    w = rec['chosen']
    e, f = w['recv'], w['give']
    p, q = w['p'], w['q']
    room = torch.minimum(x - state.co.lower, state.co.upper - x)[0, [e, f]].min().item()
    h = min(1e-6, .2 * room)
    assert h > 0
    move = torch.zeros_like(x)
    move[0, e], move[0, f] = h, -h
    with track_gga_calls() as calls:
        H, _ = batch_heads(state, x, torch.cat([x+move, x-move, x+move/2, x-move/2]))
    assert calls.total_calls == 1
    first = (H[0] - H[1]) / (2*h)
    half = (H[2] - H[3]) / h
    return dict(step=h, p_full=first[p], q_full=first[q], p_half=half[p], q_half=half[q])


def downstream_reach(kernels, H, users, incidence, b, bp, scale, cfg, e, f):
    lead, worst = cfg
    changed = np.maximum(lead - (H-b)/scale, 0.) != np.maximum(lead - (H-bp)/scale, 0.)
    if worst:
        changed &= H == H.min(0)
    support = ((kernels > 0) & (changed & users)[:, None, :]).any(axis=(0, 2))
    direct = bool(support[[e, f]].any())
    for _ in range(2):
        support = incidence.T @ (incidence @ support) > 0
    return dict(downstream=direct, downstream2=bool(support[[e, f]].any()))


@torch.no_grad()
def audit(job):
    i, seed = job
    data = []
    for meta, (g, x, _, actor) in snapshots(i, seed):
        if 'cut' not in meta['tags']:
            continue
        rec = EVIDENCE[f'{i}_{seed}.json', meta['index'], meta['time']]
        assert rec['key'] == meta['key'] and len(actor.layers) == 2 and actor.mode == 'mean'
        if not rec['strict']:
            continue
        state = State(g)
        sol = state.solve(x)
        users = state.top.free[0].numpy()
        valid = state.top.edge_mask[0].numpy()
        edges = state.top.edge_index[0].numpy()
        H, Q = sol['H'][0].numpy(), sol['Q'][0].numpy()
        b = g.effective_h_min()[0].numpy()
        p = rec['p']
        assert abs(H[:, p].min() - b[p] - rec['room']) < 1e-7
        scale = max(1e-6, abs(g.effective_res_heads()[0].numpy()[state.top.fixed[0].numpy()].max() - b[users].min()))
        incidence = np.zeros((len(b), len(valid)))
        incidence[edges[:, valid], np.flatnonzero(valid)] = 1.
        gain = abs(H[:, edges[0]] - H[:, edges[1]]) / (scale * np.where(valid, x[0].numpy(), 1.))
        kernels = np.stack([trace_flow(edges, users, h, q, valid)[0] for h, q in zip(H, Q, strict=True)])
        downstream = np.stack([trace_flow(edges, users, -h, -q, valid)[0] for h, q in zip(H, Q, strict=True)])
        worst = H == H.min(0)
        K = (kernels * (worst / worst.sum(0))[:, None]).sum(0)
        modes = {'worst_band': (BAND, True), 'scenario_gap': (0., False), 'scenario_band': (BAND, False)}

        def features(threshold, cfg):
            return fields(H, threshold, users, scale, kernels, downstream, gain, valid, *cfg)

        orig = {k: features(b, v) for k, v in modes.items()}
        chosen = rec['chosen']
        derivative = check_small_transfers(state, x, rec) if meta['relost'] else None
        for w, ref in rec['strict']:
            q, e, f = w['q'], w['recv'], w['give']
            selected = chosen['q'] == q
            if selected:
                assert (p, e, f) == (chosen['p'], chosen['recv'], chosen['give'])
            bp = b.copy()
            bp[[p, q]] = w['bb']
            np.testing.assert_allclose((H.min(0) - bp)[[p, q]], (H.min(0) - b)[[q, p]], rtol=0, atol=1e-7)
            assert abs(bp[users].min() - b[users].min()) < 1e-8
            off = not K[[e, f]][:, [p, q]].any()
            for mode, cfg in modes.items():
                new = features(bp, cfg)
                flow_paths = downstream_reach(downstream, H, users, incidence, b, bp, scale, cfg, e, f)
                data.append(dict(shard=i, seed=seed, index=meta['index'], t=meta['time'], key=meta['key'],
                                 p=p, q=q, recv=e, give=f, selected=selected, interior=ref['interior'],
                                 relost=meta['relost'], immediate=selected and chosen['original']['immediate'][1] >= -TOL,
                                 off_path=off, mode=mode, **inspect_pair(orig[mode], new, (e, f), incidence),
                                 **flow_paths, **(derivative if selected and derivative else {})))
    return data


def summarize(rows):
    out = {'n': len(rows), 'graphs': len({r['key'] for r in rows})}
    for key in ('lambda', 'phi', 'negative_down', 'up_minus_down'):
        a, b = (np.array([r[f'{key}_{which}'] for r in rows]) for which in ('before', 'after'))
        out[key] = dict(change=int(sum(abs(a-b) > EPS)), toward=int(sum(a-b > EPS)),
                        original=int(sum(a > EPS)), swapped=int(sum(b < -EPS)),
                        both=int(sum((a > EPS) & (b < -EPS))))
    for key in ('reach', 'contrast'):
        out[key] = [sum(r[key+str(j)] > EPS for r in rows) for j in range(3)]
    out['exact_zero_2'] = sum(r['reach2'] == 0 for r in rows)
    out['downstream'] = [sum(r[k] for r in rows) for k in ('downstream', 'downstream2')]
    tiny = [r for r in rows if 'step' in r]
    if tiny:
        a = np.array([[r['p_full'], -r['q_full']] for r in tiny])
        b = np.array([[r['p_half'], -r['q_half']] for r in tiny])
        small = np.array([r['step'] for r in tiny])
        stable = (abs(a - b) <= .01 * abs(b)).all(1)
        opposite = (a > 0).all(1) & (b > 0).all(1)
        out['centered'] = dict(n=len(tiny), opposite=int(opposite.sum()),
                               stable_opposite=int((stable & opposite).sum()),
                               min_signed_head_diff=float((b * small[:, None]).min()))
    return out


if __name__ == '__main__':
    setup()
    prepare()
    with get_context('fork').Pool(6) as pool:
        rows = [r for batch in pool.map(audit, SHARDS, chunksize=1) for r in batch]
    result = {}
    for mode in ('worst_band', 'scenario_gap', 'scenario_band'):
        group = [r for r in rows if r['mode'] == mode]
        inner = [r for r in group if r['interior']]
        lost = [r for r in group if r['selected'] and r['relost']]
        saved = [r for r in lost if r['immediate']]
        off = [r for r in saved if r['off_path']]
        assert [len(x) for x in (group, inner, lost, saved, off)] == [1455, 1433, 74, 45, 30]
        result[mode] = {k: summarize(v) for k, v in dict(interior=inner, relost=lost, rescued=saved,
                         rescued_off=off, rescued_silent=[r for r in saved if r['reach2'] == 0],
                         interior_off=[r for r in inner if r['off_path']]).items()}
    baseline = result['worst_band']['interior']['lambda']
    assert (baseline['change'], baseline['toward'], baseline['both']) == (510, 445, 131)
    assert result['worst_band']['interior_off']['n'] == 914
    assert result['scenario_gap']['relost']['reach'][2] <= 1
    assert result['scenario_band']['rescued_silent']['downstream'] == [22, 22]
    with OUT.with_suffix('.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    OUT.with_suffix('.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, indent=2))
