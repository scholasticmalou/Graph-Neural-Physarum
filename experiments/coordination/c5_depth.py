"""B depth intervention. Run from locked C3 root with C5 directory on PYTHONPATH."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from c5_sync import inputs, model, factors, credit, relay, Refresh, mv, digest


def execute(x,m,f,a,depth):
    u = x[:,50:]*a[:,50:]
    r = torch.cat((m.relu()*a[:,:50],u),1)
    for _ in range(depth):
        room = (m+mv(f,r)).relu().minimum(x[:,:50])
        r = torch.cat((room*a[:,:50],u),1)
    scale = 10/r.sum(1,True).clamp_min(10)
    return x-r*scale,scale


@torch.no_grad()
def roll(h,x,net,depth,send,kind,collect=False):
    s = Refresh(h)
    f = s.u[...,None]*s.cross[:,:50]
    hidden = None
    pending = x.new_zeros((len(x),50))
    powers,debug = [x],[]
    for t in range(15):
        obs = s.observe(x)
        _,plan,z = factors(s,x,obs)
        required,m = s.u*obs[0][:,:50],obs[2]
        w = (-(m+z)/.01).softmax(1)+credit(m,z,required)
        if send:
            w = w+relay(m,z,required,pending)
        b = mv(s.k.transpose(1,2),w)
        _,own,ext = plan
        if kind=="net":
            def read(signal):
                v,hnew = net(s.inputs(x,obs,plan,signal),hidden)
                return v.sigmoid(),hnew
            if collect and t==14:
                zero = read(torch.zeros_like(b))[0]
                shift = read(mv(s.k.transpose(1,2),w.roll(1,1)))[0]
                nohist = read(mv(s.k.transpose(1,2),w-relay(m,z,required,pending)))[0]
            a,hidden = read(b)
        elif kind=="rule":
            a = ext/(own+ext)*(.5-.5*b/(b.abs()+.02))
        else:
            a = torch.full_like(x,float(kind))
        if collect:
            other,_ = execute(x,m,f,a,2)
            debug.append(other)
            if t==14:
                signals = torch.stack([a,b,zero,shift,nohist],1)
        x,scale = execute(x,m,f,a,depth)
        pending = (scale*a*(-b).relu())[:,:50]
        powers.append(x)
    result = torch.stack(powers,1)
    if collect:
        return result,torch.stack(debug,1),signals
    return result


def main(out,old):
    torch.set_num_threads(1)
    lock = inputs()
    gate = json.loads((old/"gate.json").read_text())
    assert gate["panel"]==digest(Path("held/draws.npz"))
    batch = np.load("held/draws.npz")
    h = torch.from_numpy(batch["h"][batch["ids"]])
    x = torch.from_numpy(batch["p"])
    for device in ("cpu","cuda"):
        n = model(0,device,lock)
        short = roll(h[:8].to(device),x[:8].to(device),n,2,1,"net").cpu()
        if device=="cpu":
            ref = short
        else:
            torch.testing.assert_close(short,ref,atol=1e-8,rtol=1e-8)
    h,x = h.cuda(),x.cuda()
    log = dict(old=digest(old/"gate.json"),script=digest(Path(__file__)),times={},errors={})
    for kind,seed in (("net",0),("net",1),("rule",0),("0.5",0),("1",0)):
        net = model(seed,"cuda",lock) if kind=="net" else None
        for send in ((0,1) if kind in ("net","rule") else (0,)):
            key = f"B_{kind}_{seed}_{send}"
            capture = send and kind=="net"
            data = roll(h,x,net,1,send,kind,capture)
            if capture:
                data,other,signals = data
                np.savez(out/f"trace{seed}.npz",other=other.cpu().numpy(),signals=signals.cpu().numpy())
            path = old/(key+".npy")
            assert digest(path)==gate["models"][key]
            err = float(np.max(np.abs(np.load(path)-data.cpu().numpy())))
            assert err<1e-10
            log["errors"][key]=err
            start=time.monotonic()
            y = roll(h,x,net,2,send,kind).cpu().numpy()
            log["times"][key]=time.monotonic()-start
            np.save(out/path.name,y)
    log["files"]={p.name:digest(p) for p in out.glob("*.np*")}
    (out/"gate.json").write_text(json.dumps(log,indent=2))
    print(log["errors"],log["times"])


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
