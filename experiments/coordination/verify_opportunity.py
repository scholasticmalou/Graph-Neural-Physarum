"""Independent C3-D artifact integrity, raw power replay and held-state intervention."""
import json
import sys
from pathlib import Path
import tarfile

import numpy as np
import torch

from .c3_gate_report import requirements
from .c3_opportunity import factors
from .decision_audit import C, SEED, COUNT
from .delayed import relay
from .policy_c3 import Coordinator, mv
from .prepare_c3 import digest, make_gains
from .refresh_policy import Refresh
from .report_c3 import load, save
from .response_price import credit
from .verify_c3_credit import audit_power


def check_inputs(root, orig, prior):
    panel = root/"held"
    finished = json.loads((panel/"finished.json").read_text())
    assert finished["lock"] == digest(panel/"lock.json")
    assert finished["runner"] == digest(Path(__file__).with_name("finish_opportunity.py"))
    lock = json.loads((panel/"lock.json").read_text())
    for name,sha in lock["hashes"].items():
        if name.startswith("runs/"):
            path = orig/name
        elif name.startswith("credit/"):
            path = prior/name
        elif name.startswith("experiments/"):
            path = Path(name)
        else:
            path = root/name
        if name.endswith("confirm_opportunity.py") and digest(path)!=sha:
            with tarfile.open(root/"confirm_d.tgz") as archive:
                source = archive.extractfile(name).read()
                assert digest(source)==sha
                assert path.read_bytes()==source.replace(
                    b'    report(dest,["relay","credit"],["now_scale","use_post_net","credit","shift","both","help"])',
                    b'    report(dest,["relay","credit"])')
        else:
            assert digest(path)==sha, name
    old = {v for split in json.loads((orig/"data"/"manifest.json").read_text())["files"].values()
           for v in split["hashes"]}
    old.update(json.loads((prior/"data"/"confirm.json").read_text())["hashes"])
    old.update(digest(h.tobytes()) for seed in (SEED,SEED+1) for h in make_gains(seed,COUNT))
    new = json.loads((panel/"draws.json").read_text())
    assert len(set(new["hashes"]))==new["n"]==lock["size"]
    assert old.isdisjoint(new["hashes"])
    assert digest(panel/"draws.npz")==new["sha"]==finished["fresh"]
    for sub in ("reach","distributed"):
        for f in (root/sub).glob("*/history.json"):
            r = json.loads(f.read_text())
            seed = r["config"]["seed"]
            base = json.loads((orig/"runs"/f"now_scale_{seed}"/"history.json").read_text())
            assert all(base["config"][k]==r["config"][k] for k in ("order","init"))
            assert len(r["rows"])==24 and sum(s["updates"] for s in r["rows"])==504
            assert digest(f.with_name("last.pt"))==r["sha"]
    print("locked files",len(lock["hashes"]),"new",new["n"],"eligible",new["possible"])


@torch.no_grad()
def held(h, x, positions, net, seed, stages, ids, flags):
    scene = Refresh(torch.from_numpy(h))
    x = torch.from_numpy(x)
    memory = None
    previous = torch.zeros_like(x[:,:C])
    rows = []
    for t in range(15):
        obs = scene.observe(x)
        cap, plan, z = factors(scene,x,obs)
        s = scene.u*obs[0][:,:C]
        m = obs[2]
        a = credit(m,z,s)
        add = mv(scene.k.transpose(1,2),a)*plan[0]
        truth = ((-m).relu()-(-scene.observe(x+plan[0])[2]).relu())/s
        error = (add.sum(1)-truth.sum(1)).abs()
        assert error.max()<1e-9
        v = relay(m,z,s,previous)
        next_actions = []
        for message in (v,0*v,v.roll(1,1)):
            w = (-(m+z)/.01).softmax(1) + a + message
            b = mv(scene.k.transpose(1,2),w)
            logits, hidden = net(scene.inputs(x,obs,plan,b),memory)
            use = logits.sigmoid()
            gross = cap*use
            gamma = 10/gross.sum(1,True).clamp_min(10)
            p = x-gamma*gross
            if not next_actions:
                saved = hidden, (gamma*use*(-b).relu())[:,:C]
            rates = scene.observe(p)[1]
            next_actions.append((p,rates.mean(1),(1.5-rates[:,:C]).relu().mean(1)))
        memory,previous = saved
        x,rate,loss = next_actions[0]
        np.testing.assert_allclose(positions[:,t+1],x.numpy(),rtol=1e-6,atol=1e-8)
        array = torch.stack([error, v.sum(1), (v*(m>=0)).sum(1)] +
                            [u for p,r,l in next_actions[1:]
                             for u in ((x-p).abs().sum(1), rate-r, l-loss)],1).numpy()
        for j in np.flatnonzero(stages==0):
            rows.append(dict(draw=ids[j], seed=seed, t=t, possible=int(flags[ids[j]]),
                             **dict(zip(("identity_error","mass","served_mass",
                                         "off_move","off_gain","off_def_saved",
                                         "shift_move","shift_gain","shift_def_saved"),array[j]))))
    return rows


def verify(root,old,prior):
    check_inputs(root,old,prior)
    with np.load(root/"held"/"draws.npz") as f:
        ids,x,st,flags = f["ids"],f["p"],f["stage"],f["feasible"]
        h = f["h"][ids]
    panel = root/"held"/"fresh"
    meta = json.loads((panel/"done.json").read_text())
    for path, sha in meta["files"].items():
        assert digest(panel/path)==sha
    t = load(panel/"scores.csv")
    held_steps,verified = [],[]
    for f in sorted(panel.glob("*.npz")):
        arm, seed = f.stem.rsplit("_",1)
        seed = int(seed)
        records = t[(t.arm==arm)&(t.seed==seed)]
        np.testing.assert_array_equal(records.draw,ids)
        with np.load(f) as fp:
            p = fp["power"]
        move, err = audit_power(h,x,p,records)
        verified.append(dict(arm=arm,seed=seed,l1=move,maxerr=err))
        if arm=="relay":
            model = Coordinator().double()
            model.load_state_dict(torch.load(root/"distributed"/f"credit_{seed}"/"last.pt",
                                  map_location="cpu",weights_only=True)["model"])
            model.eval()
            with np.load(panel/f"credit_{seed}.npz") as same:
                np.testing.assert_allclose(p[:,:2],same["power"][:,:2],rtol=1e-9,atol=1e-9)
                np.testing.assert_allclose(p[st!=0],same["power"][st!=0],rtol=1e-6,atol=1e-7)
            held_steps.extend(held(h,x,p,model,seed,st,ids,flags))
    assert len(held_steps)==2*15*len(flags) and len(verified)==12
    save(panel/"held_states.csv",held_steps)
    save(panel/"replayed.csv",verified)
    gates = requirements(panel)
    for r in gates:
        if r["target"]=="relay" and r["reference"] in ("use_post_net","now_scale"):
            print(r["reference"],r["joint"],r["A_low"],r["B_lo"],r["C_lo"])


if __name__=="__main__":
    torch.set_num_threads(1)
    verify(*map(Path,sys.argv[1:]))
