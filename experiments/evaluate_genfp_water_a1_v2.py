"""A1-v2. Reproduce A1 inputs and score sealed nominal policies without fitting."""
from dataclasses import asdict
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from unittest.mock import patch

import networkx as nx
import torch

import evaluate_genfp_water_a1 as original
import src.hanoi_hydraulics as hydraulics
from src.determinism import batch_fingerprint, enable_strict_determinism, sha256_file, sha256_tensors
from src.genfp_global_service import GlobalService, service_features
from src.neural_physarum_v2 import rollout, uniform_native_shares
from src.physical_observables import prepare_topology
from train_genfp_water_w1_dual import W1_HASHES, make_model


CITIES = ('balerma', 'zhijiang', 'modena', 'pescara', 'hanoi')
ARCHIVES = {'W1': 'w1', 'M': 'margin', 'E24': 'converged'}
CHECKPOINTS = {
    'W1': ('archived_w1/probe{}/e24.pt', W1_HASHES['probe']),
    'M': ('ref/prior/out/margin{}/e12.pt', (
        '44408fb74d91a4752d59b56931445eaa47afd9d8005fa05f10854ee76eac2772',
        '8918c630e1ac1da5a03100e0885007c92c7e21bd14cadf36574f4326979369dd')),
    'E24': ('ref/out/global{}/e24.pt', (
        'a1a08feaa9160931b831bf0bd726a29c866d920401f7adc04dce13e26e1bbc7d',
        'deca708f95ceb346337587d29020d9d0edaeddb7ee70b417cece26c3413a5c91')),
}
PROTOCOL = Path('GENFP_WATER_A1_V2_2026-12-13.md')
LOCK = Path('sealed.json')
OUT = Path('out')
TOL = original.SERVICE_TOL_M


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    temp = path.with_suffix('.part')
    temp.write_text(json.dumps(value, allow_nan=False))
    temp.replace(path)


def verify(path, expected):
    if sha256_file(path) != expected:
        raise ValueError(f'Unexpected input hash for {path}')


def frozen(arm, seed, device):
    template, expected = CHECKPOINTS[arm]
    path = Path(template.format(seed))
    verify(path, expected[seed])
    actor = make_model('probe', 'cpu', dual=False)
    if arm == 'E24':
        actor.global_service = GlobalService(actor.memory.hidden_size).double()
        assert sum(p.numel() for p in actor.global_service.parameters()) == 624
    actor.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
    actor.requires_grad_(False).eval()
    digest = sha256_tensors(actor.state_dict())
    assert digest == read('ref/locked.json')['weights'][ARCHIVES[arm]+str(seed)]
    return actor.to(device), digest


def inventory():
    assert TOL == 1e-4
    verify('ref/locked.json', '41b8b57f45665cdaa03186b47c8ef2e0842cf20cd1a305454d5a6c4ba1274110')
    verify('a1/inputs.sha256', 'a3ab32b9ca418ccc515139d826943564535e5d77217be8c8fb9489300ea84618')
    verify('a1/outputs.sha256', '068379c2c4f3cd45e2d3639ded5af22d788bc7e52e804ee2eaa27b538926124b')
    for manifest in ('a1/inputs.sha256', 'a1/outputs.sha256'):
        for line in Path(manifest).read_text().splitlines():
            digest, name = line.split(maxsplit=1)
            if name.startswith(('out/', 'baseline/case_scores/', 'archived_w1/probe', 'archive/raw_data/')):
                verify(Path('a1')/name, digest)
    weights, cities = {}, {}
    for arm, (template, hashes) in CHECKPOINTS.items():
        for seed in (0, 1):
            _, state = frozen(arm, seed, 'cpu')
            weights[arm+str(seed)] = dict(path=template.format(seed), checkpoint=hashes[seed], state=state)
    for city in CITIES:
        g, adapter, _ = original.real(city, 'cpu')
        prior = read(f'a1/out/{city}.json')
        assert batch_fingerprint(g) == prior['graph_sha256'] and prior['tol_m'] == TOL
        assert asdict(adapter) == prior['adapter'] and adapter.lambda_fail == 0
        assert g.lengths.dtype == torch.float64 and g.num_scenarios == 1
        cities[city] = dict(graph=prior['graph_sha256'], inp=prior['inp'], archive=sha256_file(f'a1/out/{city}.json'))
    source = [Path(__file__), PROTOCOL, Path(original.__file__), Path(hydraulics.__file__),
              Path('src/genfp_global_service.py'), Path('src/genfp_receiver_gnn.py'),
              Path('src/genfp_water_load_observation.py'), Path('src/physical_observables.py'),
              Path('src/neural_physarum_v2.py'), Path('src/box_softmax.py')]
    return dict(weights=weights, cities=cities, torch=torch.__version__,
                files={str(f.name):sha256_file(f) for f in source})


def network_map(city, g):
    path = Path(hydraulics.EPANET_MULTI_WDN_SPECS[city]['rel_path'])
    labels, coordinates, links = set(), {}, []
    section = None
    for raw in path.read_text(encoding='utf-8', errors='ignore').splitlines():
        line = raw.partition(';')[0].strip()
        if not line:
            continue
        if line.startswith('['):
            section = line.strip('[]').upper()
            continue
        parts = line.split()
        if section in ('JUNCTIONS', 'RESERVOIRS'):
            labels.add(parts[0])
        elif section == 'COORDINATES' and len(parts) >= 3:
            coordinates[parts[0]] = [float(parts[1]), float(parts[2])]
        elif section == 'PIPES' and (len(parts) < 8 or parts[7].upper() != 'CLOSED'):
            links.append(parts[1:3])
    labels = sorted(labels, key=lambda v: (0,int(v)) if v.isdigit() else (1,v))
    edges = g.edge_index[0].T.tolist()
    assert links == [[labels[i], labels[j]] for i,j in edges]
    assert len(labels) == g.node_mask.shape[1]
    graph = nx.Graph()
    graph.add_edges_from(edges)
    sources = g.effective_res_mask()[0].nonzero().flatten().tolist()
    distances = {s:nx.single_source_shortest_path_length(graph,s) for s in sources}
    nodes = []
    for j, label in enumerate(labels):
        d = min(ds[j] for ds in distances.values())
        nodes.append(dict(index=j, node_id=label, xy=coordinates.get(label), reservoir=j in sources,
                          degree=graph.degree[j], hops=d, nearest=[labels[s] for s in sources if distances[s][j]==d],
                          elevation_m=float(g.elevations[0,j]), required_m=float(g.effective_h_min()[0,j]),
                          demand_lps=float(1000*g.demands[0,0,j])))
    return dict(nodes=nodes, edges=edges)


def timed(policy, chart, graph, top, steps, device, warm):
    samples, ledgers = [], []
    for _ in range(5):
        with hydraulics.track_gga_calls() as calls:
            if device == 'cuda':
                torch.cuda.synchronize()
            start = perf_counter()
            path = rollout(policy, chart, graph, steps=steps, topology=top)
            if device == 'cuda':
                torch.cuda.synchronize()
            samples.append(1000*(perf_counter()-start))
        assert calls.nominal_calls == steps and calls.other_calls == steps*int(policy.reads_load_probe)
        assert not calls.n1_calls and calls.total_calls == calls.total_batch_scenarios
        ledgers.append(calls.to_dict())
        for now, ref in zip(path.shares, warm.shares, strict=True):
            torch.testing.assert_close(now, ref, rtol=0, atol=0)
    assert all(v == ledgers[0] for v in ledgers)
    return dict(ms=samples, median_ms=median(samples), calls_per_run=ledgers[0])


def audit_path(actor, tag, seed, graph, adapter, top, path, contexts):
    # Reuse the exact A1 score and capture its single nominal solve per state.
    states = []
    original_solver = hydraulics.solve_hazen_williams
    fixed = top.fixed
    threshold = graph.effective_h_min()
    scale = (graph.effective_res_heads().masked_fill(~fixed,-torch.inf).amax(1)
             - threshold.masked_fill(~top.free,torch.inf).amin(1)).abs().clamp_min(1e-6)

    def store(*args, **kwargs):
        start = perf_counter()
        sol = original_solver(*args, **kwargs)
        elapsed = 1000*(perf_counter()-start)
        head = sol['H'].amin(1)
        margin = (head-threshold).masked_fill(~top.free,0.)
        z = service_features(margin/scale[:,None], top.free)
        states.append(dict(g=z[0].tolist(), head=head[0].tolist(), scale_m=float(scale),
                           nodes_below=int((margin < -TOL).sum()), solve_ms=elapsed,
                           min_margin_m=float(margin[top.free].min())))
        return sol

    start = perf_counter()
    with patch.object(hydraulics, 'solve_hazen_williams', store):
        result = original.trajectory(path.shares, graph, adapter, tag)
    result['offline_ms'] = 1000*(perf_counter()-start)
    assert len(states) == len(result['path']) == 16 and result['offline_gga']['total_calls'] == 16
    assert len(contexts) == (15 if tag=='E24' else 0)
    for j,(record,physical) in enumerate(zip(result['path'],states,strict=True)):
        assert record['service'] == (physical['nodes_below']==0)
        assert abs(record['nom_max_deficit']-max(0.,-physical['min_margin_m']))<1e-10
        if contexts and j<15:
            z, c = contexts[j]
            torch.testing.assert_close(z, z.new_tensor(physical['g']),atol=1e-12,rtol=1e-12)
            physical['c'] = c.tolist()
        record.update(physical)
    result['seed'] = seed
    return result


def compare_prior(row, old):
    errors = {}
    for key in ('material',*original.KEYS):
        current = torch.tensor([v[key] for v in row['path']],dtype=torch.float64)
        history = torch.tensor([v[key] for v in old['path']],dtype=torch.float64)
        torch.testing.assert_close(current,history,rtol=1e-10,atol=1e-10)
        errors[key] = float((current-history).abs().max())
    assert all(row[k]==old[k] for k in ('first_service','best_service','least_deficit'))
    assert row['calls'] == old['calls'] and row['offline_gga']==old['offline_gga']
    return errors


@torch.no_grad()
def evaluate(city, device):
    assert city in CITIES and (device=='cpu' or city=='balerma')
    graph, adapter, _ = original.real(city, device)
    old = read(f'a1/out/{city}.json')
    chart = adapter.coordinates(graph)
    top = prepare_topology(graph)
    rows = []
    for arm in ARCHIVES:
        for seed in (0,1):
            actor, digest = frozen(arm, seed, device)
            bound = actor.bind_graph(graph, top, 0.)
            contexts = []
            def capture(module, args, out):
                contexts.append((service_features(*args)[0].clone(),out[0].clone()))
            hook = actor.global_service.register_forward_hook(capture) if arm=='E24' else None
            try:
                with hydraulics.track_gga_calls() as warm_calls:
                    baseline = rollout(bound, chart, graph, steps=15, topology=top)
            finally:
                if hook is not None:
                    hook.remove()
            assert torch.equal(baseline.shares[0], uniform_native_shares(chart))
            timing = timed(bound, chart, graph, top, 15, device, baseline)
            assert timing['calls_per_run'] == warm_calls.to_dict()
            if city=='balerma':
                with hydraulics.track_gga_calls() as one_calls:
                    first = rollout(bound, chart, graph, steps=1, topology=top)
                timing['first'] = timed(bound, chart, graph, top, 1, device, first)
                assert one_calls.to_dict()==timing['first']['calls_per_run']
                assert torch.equal(first.shares[-1],baseline.shares[1])
            if device=='cpu':
                row = audit_path(actor,arm,seed,graph,adapter,top,baseline,contexts)
                row.update(calls=warm_calls.to_dict(),timing=timing)
                if arm=='W1':
                    prior = next(z for z in old['runs'] if z['method']=='probe' and z['seed']==seed)
                    row['a1_max_abs'] = compare_prior(row, prior)
                end = row['path'][-1]
                print(city,arm,seed,end['total'],end['nom_max_deficit'],end['nodes_below'],flush=True)
            else:
                row = dict(method=arm,seed=seed,timing=timing)
                print(city,arm,seed,device,timing['median_ms'],flush=True)
            assert sha256_tensors(actor.cpu().state_dict())==digest
            rows.append(row)
    case = dict(city=city,device=device,runs=rows,inputs=sha256_file(LOCK),
                hardware=torch.cuda.get_device_name(0) if device=='cuda' else 'CPU 1 thread')
    if device=='cpu':
        case.update(network=network_map(city,graph),budget=float(graph.budget),adapter=asdict(adapter),
                    history=[r for r in old['runs'] if r['method'] in ('unit','fixed','np','fsnet')])
    save(OUT/f'{city}_{device}.json',case)


if __name__=='__main__':
    torch.set_num_threads(1)
    enable_strict_determinism(0)
    command=sys.argv[1]
    seal=inventory()
    if command=='seal':
        with LOCK.open('x') as f:
            json.dump(seal,f,indent=2)
        print('Verified six weights, A1 references and all five cities',sha256_file(LOCK))
    else:
        assert read(LOCK)==seal
        evaluate('balerma' if command=='cuda' else command, 'cuda' if command=='cuda' else 'cpu')
        assert inventory()==seal
