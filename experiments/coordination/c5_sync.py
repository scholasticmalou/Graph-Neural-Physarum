"""Frozen C5 execution intervention. Run from the archived C3 root; write outside it."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from experiments.coordination.audit_marginal import inputs, model
from experiments.coordination.c3_opportunity import factors
from experiments.coordination.delayed import relay, run
from experiments.coordination.policy_c3 import mv
from experiments.coordination.prepare_c3 import digest
from experiments.coordination.refresh_policy import Refresh
from experiments.coordination.response_price import credit


def settle(x, margin, cross, use, mode):
    n = margin.size(1)
    cap = torch.cat((margin.relu(), x[:, n:]), 1)
    raw = cap * use
    if mode != "old":
        assert mode in ("A", "B")
        help_ = mv(cross, raw)
        available = margin.relu()+help_ if mode=="A" else (margin+help_).relu()
        raw = torch.cat((use[:, :n]*torch.minimum(x[:, :n], available), raw[:, n:]), 1)
    scale = 10/raw.sum(1, True).clamp_min(10)
    return x-scale*raw, scale


@torch.no_grad()
def roll(h, x, net, mode, send, kind):
    scene = Refresh(h)
    cross = scene.u[..., None]*scene.cross[:, :50]
    hidden = None
    history = [x]
    last = x.new_zeros((len(x), 50))
    for _ in range(15):
        obs = scene.observe(x)
        _, plan, z = factors(scene, x, obs)
        m = obs[-1]
        required = scene.u*obs[0][:, :50]
        price = (-(m+z)/.01).softmax(1)+credit(m,z,required)
        if send:
            price = price+relay(m,z,required,last)
        b = mv(scene.k.transpose(1,2), price)
        _, own, ext = plan
        if kind=="net":
            logits, hidden = net(scene.inputs(x,obs,plan,b), hidden)
            use = logits.sigmoid()
        elif kind=="rule":
            use = ext/(own+ext)*(.5-.5*b/(b.abs()+.02))
        else:
            use = torch.full_like(x, float(kind))
        x, scale = settle(x,m,cross,use,mode)
        last = (scale*use*(-b).relu())[:, :50]
        history.append(x)
    return torch.stack(history,1)


def gate(device):
    x = torch.ones(1,3,device=device,dtype=torch.double)
    m = x.new_tensor([[-.2,0.]])
    f = x.new_tensor([[[0,1,0],[0,0,.5]]])
    for mode in ("A","B"):
        y,_ = settle(x,m,f,x.new_tensor([[1,1,.4]]),mode)
        torch.testing.assert_close(y,x.new_tensor([[1,.8,.6]]))
    assert torch.equal(settle(x,m,f,x*0,"B")[0],x)


def main(out):
    torch.set_num_threads(1)
    lock = inputs()
    pin = json.loads(Path("held/fresh/done.json").read_text())
    with np.load("held/draws.npz") as d:
        h = torch.from_numpy(d["h"][d["ids"]])
        x = torch.from_numpy(d["p"])
        stage = d["stage"]
        assert d["feasible"].sum()==231 and len(x)==974
    for device in ("cpu","cuda"):
        gate(device)
        track,initial = h[:12].to(device),x[:12].to(device)
        net = model(0,device,lock)
        with torch.no_grad():
            for send in (0,1):
                ref = run(track,initial,"relay" if send else "off",net,trace=True)[1]
                torch.testing.assert_close(roll(track,initial,net,"old",send,"net"),ref,rtol=0,atol=1e-12)
    h,x = h.cuda(),x.cuda()
    log = dict(script=digest(Path(__file__)), panel=digest(Path("held/draws.npz")),
               models={}, timings={}, old_error={})
    for mode in ("old","A","B"):
        for kind,seed in (("net",0),("net",1),("rule",0),("0.5",0),("1",0)):
            net = model(seed,"cuda",lock) if kind=="net" else None
            for send in ((0,1) if kind in ("net","rule") else (0,)):
                key = f"{mode}_{kind}_{seed}_{send}"
                torch.cuda.synchronize()
                start = time.perf_counter()
                power = roll(h,x,net,mode,send,kind).cpu().numpy()
                log["timings"][key] = time.perf_counter()-start
                if mode=="old" and kind=="net":
                    f = Path("held/fresh")/(("relay" if send else "credit")+f"_{seed}.npz")
                    assert digest(f)==pin["files"][f.name]
                    diff = np.max(np.abs(power-np.load(f)["power"]))
                    log["old_error"][key] = float(diff)
                    assert diff<1.e-7,diff
                assert np.isfinite(power).all() and power.min()>=-1e-12
                np.save(out/(key+".npy"),power)
                log["models"][key] = digest(out/(key+".npy"))
                print(key,log["timings"][key],log["old_error"].get(key),flush=True)
    (out/"gate.json").write_text(json.dumps(log,indent=2))


if __name__=="__main__":
    main(Path(sys.argv[1]))
