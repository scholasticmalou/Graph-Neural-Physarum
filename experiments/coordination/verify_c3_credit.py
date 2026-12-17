"""Joint acceptance audit: replay stored powers, verify locks and compare intervention paths."""
from pathlib import Path
import argparse
import json
import numpy as np
import torch

from .decision_audit import C, TARGET
from .report_c3 import load, save
from .prepare_c3 import digest
from .policy_c3 import Coordinator, STEPS
from .refresh_policy import Refresh
from .value_credit import step
from .c3_gate_report import requirements


def audit_power(h, x, p, rows):
    diag = np.diagonal(h,axis1=1,axis2=2)
    cross = h.copy()
    i = np.arange(100)
    cross[:,i,i] = 0
    rate = np.log2(1+diag[:,None]*p/(1+p@cross.transpose(0,2,1)))
    ok = rate[:,:,:C].min(2) >= TARGET-1e-8
    diff = np.diff(p,axis=1)
    assert p.min() >= -1.e-10 and p.max() <= 1+1.e-10
    assert abs(diff).sum(2).max() <= 10+1.e-8
    np.testing.assert_allclose(x, p[:,0], atol=1e-12, rtol=0)
    np.testing.assert_array_equal(ok[:,-1],rows["last"])
    np.testing.assert_array_equal(ok.any(1),rows.ever)
    np.testing.assert_array_equal(ok[:,-1] & ~(ok[:,:-1]&~ok[:,1:]).any(1),rows.kept)
    np.testing.assert_allclose(rate[:,-1].mean(1),rows.rate,atol=1.e-10,rtol=0)
    np.testing.assert_allclose(100*(rate[:,-1].mean(1)/rate[:,0].mean(1)-1),
                               rows.gain,atol=1.e-9,rtol=0)
    return float(abs(diff).sum(2).max()), float((abs(rate[:,-1].mean(1)-rows.rate)).max())


@torch.no_grad()
def intervene(h,x,p,net,seed,ids,stage,flags):
    w = Refresh(torch.from_numpy(h))
    state = torch.from_numpy(x)
    prev = None
    trajectory, arms = [], ("orig","current","unweighted")
    for t in range(STEPS):
        obs = w.observe(state)
        trial = []
        for timing,flat in (("post",False),("now",False),("post",True)):
            y, memory, d = step(w,state,obs,"use_"+timing+"_net",net,prev,False,flat)
            trial.append(y)
            if not flat and timing=="post":
                actual = y
                next_hidden = memory
        trajectory.append([((y-actual).abs().sum(1).numpy(),
                            w.observe(y)[1].mean(1).numpy()) for y in trial])
        state,prev = actual,next_hidden
        np.testing.assert_allclose(state.numpy(),p[:,t+1],atol=1e-7,rtol=1e-7)
    arr = np.array(trajectory)
    return [dict(seed=seed, draw=i, stage="ABC"[s], possible=int(flags[i]),
                 variant=arms[j], action_l1=arr[:,j,0,k].sum(),
                 delta_rate=(arr[:,j,1,k]-arr[:,0,1,k]).mean())
            for k,(i,s) in enumerate(zip(ids,stage)) for j in (1,2)]


def panel(root, old, name):
    folder = root/"credit"/name
    stamp = json.loads((folder/"done.json").read_text())
    for f,sha in stamp["files"].items():
        assert digest(folder/f)==sha, f
    path = (root if name=="confirm" else old)/"data"/(name+".npz")
    assert digest(path)==stamp["panel"]
    scores = load(folder/"scores.csv")
    with np.load(path) as a:
        ids,stage,valid,x = a["ids"],a["stage"],a["feasible"],a["p"]
        h = a["h"][ids]
    if name == "test":
        archived = load(old/"evaluation"/"scores.csv")
        for arm in ("now_scale","post_write","post_scale","now_write"):
            a = archived[(archived.arm==arm)&(archived.variant=="orig")]
            b = scores[scores.arm==arm]
            for k in ("draw","last","kept","ever","gain","loss"):
                np.testing.assert_allclose(a[k],b[k],atol=1e-8)
    stored, held = [], []
    for file in sorted(folder.glob("*.npz")):
        arm,seed = file.stem.rsplit("_",1)
        seed = int(seed)
        tab = scores[(scores.arm==arm)&(scores.seed==seed)]
        np.testing.assert_array_equal(tab.draw,ids)
        power = np.load(file)["power"]
        budget,err = audit_power(h,x,power,tab)
        stored.append(dict(arm=arm,seed=seed,l1=budget,maxerr=err))
        if arm=="use_post_net":
            data = root/"credit"/file.stem/"last.pt"
            net = Coordinator().double()
            net.load_state_dict(torch.load(data, map_location="cpu", weights_only=True)["model"])
            net.eval()
            held.extend(intervene(h,x,power,net,seed,ids,stage,valid))
    assert len(stored)==12
    save(folder/"heldout_switch.csv",held)
    save(folder/"verified.csv",stored)
    gates = requirements(folder)
    assert len(gates)==len(load(folder/"joint.csv"))
    primary = next(r for r in gates if r["target"]=="use_post_net" and r["reference"]=="now_scale")
    print(name, len(ids), len(stored), len(held), primary)
    return primary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("old",type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    hashes = json.loads((args.root/"credit"/"lock.json").read_text())
    for path,sha in hashes.items():
        base = args.old if path.startswith("runs/") else args.root
        source = Path("experiments")/path.partition("experiments/")[2] if "experiments/" in path else base/path
        assert digest(source)==sha, source
    results = [panel(args.root,args.old,k) for k in ("test","confirm")]
    assert all(r["joint"] for r in results)
    print("joint", True)
