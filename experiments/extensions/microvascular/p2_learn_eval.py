"""Evaluate the two sealed heads plus the neutral soft reference. Synthetic panels only."""
import json
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from p2_learn import (ROOT, SPLITS, ARMS, SEEDS, base, frozen, old, validate, compress,
                      policy, head, state, sha, read, save, GATE, PREV, X2,
                      count, rollout, check_ledger)
from p2_learn_fit import sealed, check_run

DEST = ROOT / "runs"
LABELS = (*ARMS, "halfsoft")


def setup():
    pack = old.archive()
    ref = read(X2 / "finished.json")
    source = read(GATE / "synthetic.json")
    groups, index = {}, {}
    keys_seen = set()
    for split in ("train_64", "val_20", *frozen.SPLITS):
        g = old.data(pack, split)
        keys = frozen.sample_keys(g)
        assert keys == ref["setup"][split]["keys"] == source["setup"][split]["keys"]
        assert len(set(keys)) == len(keys) and not keys_seen.intersection(keys)
        keys_seen.update(keys)
        index[split] = dict(keys=keys)
        if split not in frozen.SPLITS:
            continue
        # Reuse the sealed T0 currents. The previously evaluated decisions are not inputs.
        name = split + "_damage_gated0.npz"
        src = GATE/"scores"/name
        assert sha(src) == source["files"][name]
        with np.load(src) as z:
            init = {"Q":torch.from_numpy(z["D_Q"][0])}
        groups[split] = (dict(D=g, N=base.flow_boundary(g, init),
                              M=base.control(g, init, (0,3))), None, keys)
        index[split].update(physics_t0=source["files"][name], setup_solves=0)
        event = "event_" + split
        if event in frozen.EVENTS:
            cases = pack["thrombosis_events"][split]
            assert cases == ref["setup"][event]["events"] == source["setup"][event]["events"]
            injured, mask = frozen.original.damaged(g,cases)
            mapping = [keys[v["graph_idx"]] for v in cases]
            assert ref["setup"][event]["keys"] == mapping
            groups[event] = (dict(D=injured),mask,mapping)
            index[event] = dict(keys=mapping,events=cases)
    assert set(groups) == set(SPLITS)
    return groups, index


def run(m, net, arm, g, occ):
    calls = []
    hook = m.core.memory.register_forward_hook(lambda *args: calls.append(1))
    tic = perf_counter()
    try:
        with count() as ledger:
            _, _, _, controls, records = rollout(m, net, arm, g, occ, True)
    finally:
        hook.remove()
    seconds = perf_counter()-tic
    assert len(calls) == len(controls) == 15
    check_ledger(ledger,g.batch_size)
    data = compress(records)
    data.update(compress(controls), tgt=g.edge_mask & g.capillary_mask,
                qmin=g.q_min_capillary, valid=g.edge_mask)
    assert all(torch.isfinite(v).all() for v in data.values())
    return data, dict(seconds=seconds, systems=dict(ledger), memory=len(calls))


def certify(path, split, label, seed, meta):
    graphs, mask, keys = panels[split]
    name = split + "_damage_gated" + str(seed) + ".npz"
    error = 0.
    with np.load(path) as z, np.load(GATE/"scores"/name) as f, np.load(PREV/"runs"/name) as prev:
        info = json.loads(str(z["meta"]))
        assert all(info[k]==meta[k] for k in ("keys","seed","label","lock","backbone","head","x1","gate"))
        assert info["keys"] == keys == json.loads(str(f["meta"]))["keys"] == json.loads(str(prev["meta"]))["keys"]
        for b, g in graphs.items():
            stats = info[b]
            assert stats["memory"] == 15
            check_ledger(stats["systems"],g.batch_size)
            error = max(error, validate(z,graphs["D"],mask,b,
                              dict(calls={"systems":stats["systems"]["all_systems"]})))
            get = lambda k:z[b+"_"+k]
            for k in ("x","power","Q","P","G","cap_deficit"):
                np.testing.assert_allclose(get(k)[0], f[b+"_"+k][0], rtol=1.e-10, atol=1.e-10)
            np.testing.assert_allclose(get("full")[0], f[b+"_x"][1], rtol=0., atol=1.e-12)
            np.testing.assert_allclose((get("source")[0]+get("full")[0])*.5,
                                       prev[b+"_half_x"][1],rtol=0.,atol=1.e-12)
            y, s, v, theta = get("x")[1:],get("source"),get("full"),get("theta")
            if label=="halfsoft":
                assert (theta==.5).all()
            if label=="h":
                np.testing.assert_allclose(y,s+(v-s)*theta[...,None],rtol=0,atol=1.e-13)
            for anchor, amount in ((s,theta),(v,1.-theta)):
                np.testing.assert_allclose(.5*abs(y-anchor).sum(-1), get("B")*amount, rtol=0, atol=3.e-12)
            feats = get("features")
            assert not feats[0,...,1].any()
            np.testing.assert_allclose(feats[1:,...,1],np.diff(feats[...,0],axis=0),rtol=0,atol=1.e-14)
            assert (get("dist")<=get("room")+3.e-12).all()
            assert (get("members")<=get("tgt")[None]).all()
            assert not (get("weight")[~get("members")]).any()
            assert not ((get("beta")[:-1]==0)&(get("B")>1.e-12)).any()
    return error


@torch.no_grad()
def execute(job):
    split, label, seed = job
    gset, mask, keys = panels[split]
    name = split + "_damage_gated" + str(seed) + ".npz"
    gate = sha(GATE/"scores"/name)
    x1 = sha(PREV/"runs"/name)
    assert gate == original["files"][name] and x1 == previous["files"][name]
    m, net = models[seed], nets[label,seed]
    info = dict(keys=keys,seed=seed,label=label,split=split,lock=lock,
                backbone=state(m.state_dict()),head=state(net.state_dict()),x1=x1,gate=gate)
    path = DEST/f"{split}_{label}{seed}.npz"
    if not path.exists():
        packet = {}
        for side, g in gset.items():
            result, info[side] = run(m, net, "sq" if label=="halfsoft" else label, g, mask)
            packet.update({side+"_"+k:v for k,v in result.items()})
        assert info["backbone"] == state(m.state_dict()) and info["head"] == state(net.state_dict())
        frozen.write_packet(path,packet,info)
    err = certify(path,split,label,seed,info)
    print("PASS",path.name,err,flush=True)
    return path.name, sha(path), err


if __name__ == "__main__":
    torch.set_num_threads(1)
    seal = sealed()
    assert seal == read(ROOT/"sealed.json")
    lock = dict(seal=sha(ROOT/"sealed.json"), runner=sha(Path(__file__)))
    original, previous = read(GATE/"synthetic.json"), read(PREV/"finished.json")
    models = {s:policy(s) for s in SEEDS}
    nets = {(a,s):check_run(seal["stamp"],a,s)[1] for a in ARMS for s in SEEDS}
    nets.update({("halfsoft",s):head(s).eval().requires_grad_(False) for s in SEEDS})
    panels, index = setup()
    DEST.mkdir(exist_ok=True)
    jobs = [(p,a,s) for p in SPLITS for a in LABELS for s in SEEDS]
    start = perf_counter()
    with get_context("fork").Pool(8) as pool:
        result = list(pool.imap_unordered(execute,jobs))
    assert len(set(f for f,_,_ in result)) == len(jobs) == 30
    assert seal == sealed() and lock["runner"] == sha(Path(__file__))
    receipt = dict(lock=lock, setup=index, files={k:h for k,h,_ in sorted(result)},
                   peak_mass=max(err for _,_,err in result),seconds=perf_counter()-start)
    save(ROOT/"finished.json",receipt)
    print("COMPLETE",sha(ROOT/"finished.json"),receipt["peak_mass"],flush=True)
