"""Sealed nominal A1-v3. Run with the archived shared-gate launcher."""
from dataclasses import asdict
import json
from multiprocessing import get_context
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from evaluate_service_gates import model, c, setup, a
import src.neural_physarum_v2 as npv

ROOT = Path(__file__).resolve().parent
G = Path.cwd()
V2 = G.parent / 'bioai_a1v2_20261213_oqrzGe'
sys.path.extend(map(str, (V2, V2 / 'a1', V2 / 'a1/experiments')))
import evaluate_genfp_water_a1_v2 as ref

LOCK = ROOT / 'sealed.json'
PROTOCOL = ROOT / 'GENFP_WATER_A1_V3_2026-12-13.md'
OUT = ROOT / 'out'
SOURCES = {
    'S0': ('out/shared0/e8.pt', 'e6258cd2c9a828f487befb60c12510e476b79f22d0b5ef6086885a8699c8074b',
           'c6cfea1d5017c09fca89ffc896cba01200114fc6ae0afae948aeb2a8d90cdb19'),
    'S1': ('out/shared1/e8.pt', '7ff98472e3e9d9bb7a560f803566b44819db3cb7bde806490449733aec08452c',
           '97a986b7e6db413ba9570da1f0f25c33b3e859c383363793724b542e5f7a9672'),
    'O0': ('prev/out/both0/e24.pt', '45c3b0badf13363d501063b07732b4b4ad1ad3ef9bb030ce7888caa1a6faaca7',
           'fd44d6ecd81c2d51082253f94ead8d111d16462b1ebf600c081e6d4463eeba0e'),
    'O1': ('prev/out/both1/e24.pt', 'a57cd1c7c7ed95e5c930ce17c37b8578651568b38643c1f0c5be28989169f11e',
           'df7882aeb2b462a6d7f2598554fd632d7387233d270285414b39f8c7c39d9dab'),
}
hash_file = ref.sha256_file


def inventory():
    os.chdir(G)
    ref.verify('locked.json', '1a205f2218f5467b92427ccf8ba40ccadce6984b95c5eed7f049d0c873e29dae')
    ref.verify(V2 / ref.LOCK, 'baa4e1f498fa9ec63d7acc277233093006327b2bc63842fbffe0740cfd84f1bb')
    for key, (path, expected, state) in SOURCES.items():
        ref.verify(path, expected)
        assert a.sha256_tensors(actors[key].state_dict()) == state
        assert not actors[key].training and not any(p.requires_grad for p in actors[key].parameters())
    files = [Path(__file__), PROTOCOL, G/'service_gates_lab.sh', G/'locked.json',
             V2/ref.LOCK, V2/'summarize_genfp_water_a1_v2.py']
    files += sorted((G/'src').glob('*.py'))
    files += [Path(sys.modules[m].__file__).absolute() for m in
              ('evaluate_service_gates', 'train_service_gates', 'evaluate_conditional', 'train_service_pair')]
    os.chdir(V2)
    old = ref.read(ref.LOCK)
    assert ref.inventory() == old
    cities = {}
    for city in ref.CITIES:
        path = V2/'out'/f'{city}_cpu.json'
        assert ref.read(path)['inputs'] == hash_file(ref.LOCK)
        cities[city] = dict(**old['cities'][city], v2=hash_file(path))
    return dict(cities=cities, weights={k:list(v) for k,v in SOURCES.items()},
                files={str(f):hash_file(f) for f in files}, torch=torch.__version__,
                history=hash_file(ref.LOCK), launcher=str(G))


class SharedPolicy:
    """Expose the same observation options as the embedded W1 load adapter."""
    def __init__(self, bound):
        self.bound = bound
        self.uses_perturbation = bound.load.uses_perturbation
        self.observation_encoding = bound.load.observation_encoding
        self.pressure = bound.load.pressure
        self.reads_load_probe = bound.reads_load_probe

    def __call__(self, *args):
        return self.bound(*args)


def full_state(*args, **kwargs):
    # Both paths need H/Q even on graphs that skip the empty-load solve.
    kwargs['keep_hydraulic_pair'] = True
    return observe(*args, **kwargs)


observe = npv.observe


def audit(actor, arm, seed, graph, adapter, top, path, contexts, events):
    flows = []
    native = ref.hydraulics.solve_hazen_williams

    def capture(*args, **kwargs):
        sol = native(*args, **kwargs)
        flows.append(sol['Q'][0, 0].tolist())
        return sol

    with patch.object(ref.hydraulics, 'solve_hazen_williams', capture):
        row = ref.audit_path(actor, arm, seed, graph, adapter, top, path, [])
    assert len(flows) == 16 and len(contexts) == 15
    assert len(events) == (15 if arm == 'S' else 0)
    for t, state in enumerate(row['path']):
        state['flow'] = flows[t]
        if t == 15:
            break
        z, out = contexts[t]
        torch.testing.assert_close(z, z.new_tensor(state['g']), atol=1e-12, rtol=1e-12)
        state['broadcast'] = out.tolist()
        state['action'] = path.actions[t][0].tolist()
        if arm == 'S':
            event = events[t]
            assert torch.equal(event['l'], event['gate']) and torch.equal(event['rho'], event['q'])
            assert float(event['last']) == (float(events[t-1]['l']) if t else 0.)
            state['shared'] = {k:float(event[k]) for k in ('alpha','rho','gate','last','m')}
    return row


@torch.no_grad()
def evaluate(city):
    old = ref.read(V2/'out'/f'{city}_cpu.json')
    graph, adapter, _ = ref.original.real(city, device)
    assert asdict(adapter) == old['adapter'] and adapter.lambda_fail == 0.
    chart = adapter.coordinates(graph)
    top = ref.prepare_topology(graph)
    lock = hash_file(LOCK)
    if device == 'cpu':
        assert ref.network_map(city, graph) == old['network']
        assert float(graph.budget) == old['budget']
    rows = []
    for key, actor in actors.items():
        arm, seed = key[0], int(key[1])
        dest = OUT/f'{city}_{device}_{key}.json'
        if dest.exists():
            saved = ref.read(dest)
            assert saved['inputs'] == lock and saved['device'] == device and saved['city'] == city
            assert (saved['run']['method'], saved['run']['seed']) == (arm, seed)
            rows.append(saved['run'])
            continue
        policy = actor.bind_graph(graph, top, 0.)
        if arm == 'S':
            policy = SharedPolicy(policy)
        assert policy.uses_perturbation and policy.observation_encoding == 'bounded' and policy.pressure == 'tangent'
        contexts, events = [], []
        with patch.object(npv, 'observe', full_state):
            hook = actor.global_service.net.register_forward_hook(
                lambda module, args, out: contexts.append((args[0][0].clone(), out[0].clone())))
            if arm == 'S':
                actor.sink = events.append
            try:
                with ref.hydraulics.track_gga_calls() as warm:
                    path = ref.rollout(policy, chart, graph, steps=15, topology=top)
            finally:
                hook.remove()
                if arm == 'S':
                    actor.sink = None
            assert torch.equal(path.shares[0], ref.uniform_native_shares(chart))
            timing = ref.timed(policy, chart, graph, top, 15, device, path)
            assert warm.to_dict() == timing['calls_per_run']
            if city == 'balerma':
                with ref.hydraulics.track_gga_calls() as single:
                    first = ref.rollout(policy, chart, graph, steps=1, topology=top)
                timing['first'] = ref.timed(policy, chart, graph, top, 1, device, first)
                assert single.to_dict() == timing['first']['calls_per_run']
                assert torch.equal(first.shares[-1], path.shares[1])
        if device == 'cpu':
            row = audit(actor, arm, seed, graph, adapter, top, path, contexts, events)
            row.update(calls=warm.to_dict(), timing=timing)
            for k in ('material', 'head', 'total', 'g'):
                assert row['path'][0][k] == old['runs'][0]['path'][0][k]
        else:
            row = dict(method=arm, seed=seed, timing=timing)
        assert a.sha256_tensors(actor.state_dict()) == SOURCES[key][2]
        ref.save(dest, dict(city=city, device=device, inputs=lock, run=row))
        print(device, city, key, timing['median_ms'], row.get('first_service'), flush=True)
        rows.append(row)
    case = dict(city=city, device=device, inputs=lock, runs=rows,
                hardware=torch.cuda.get_device_name(0) if device=='cuda' else 'CPU 1 thread')
    if device == 'cpu':
        case.update(network=old['network'], budget=old['budget'], adapter=old['adapter'],
                    lower=chart.lower[0].tolist(), upper=chart.upper[0].tolist(),
                    history=old['runs'] + old['history'])
    ref.save(OUT/f'{city}_{device}.json', case)


if __name__ == '__main__':
    setup()
    command = sys.argv[1]
    assert command in ('seal', 'cpu', 'cuda')
    device = 'cuda' if command == 'cuda' else 'cpu'
    actors = {}
    for key in SOURCES:
        seed = int(key[1])
        m = model('shared', seed) if key[0] == 'S' else c.historical('both', seed)
        actors[key] = m.requires_grad_(False).eval().to(device)
    seal = inventory()
    if command == 'seal':
        with LOCK.open('x') as fh:
            json.dump(seal, fh, indent=2)
        OUT.mkdir()
        print('sealed', hash_file(LOCK))
    else:
        assert ref.read(LOCK) == seal and OUT.is_dir()
        if device == 'cuda':
            evaluate('balerma')
        else:
            with get_context('fork').Pool(len(ref.CITIES)) as pool:
                pool.map(evaluate, ref.CITIES)
        assert inventory() == seal
        print('verified', command, hash_file(LOCK))
