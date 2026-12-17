"""D0. Separate global need, local action prices and the physical ability to help."""
from pathlib import Path

import numpy as np
import torch

from .fit_credit import MODES, WORK, code
from .policy_c3 import C, STEPS, TARGET, limit, mv
from .refresh_policy import Refresh
from .value_credit import importance, run
from .score_refresh import load_networks
from .evaluate_c3 import metrics, replay
from .train_c3 import dataset, DATA
from .report_c3 import save


def factors(s,x,obs):
    i,r,m = obs
    cap = s.capacity(x,obs,"slack")
    d = -limit(cap)
    v = s.direct/(s.direct+i)
    c = mv(s.cross.transpose(1,2), importance(r)/i)
    z = mv(s.k,d)
    return cap,(d,v,c),z


def decision(s,x,obs,net,memory,mode):
    cap,plan,z = factors(s,x,obs)
    m = obs[2]
    b = s.price(m,z,True)
    if mode in ("no_price","neither"):
        b = torch.zeros_like(b)
    inputs = s.inputs(x,obs,plan,b)
    if mode in ("no_global","neither"):
        inputs[...,12:15] = 0.
    a, memory = net(inputs,memory)
    move = limit(cap*a.sigmoid())
    # For a violated user, its own capacity is zero. Releasing all other
    # capacities simultaneously gives an upper bound before the common cap.
    w = (-(m+z)/.01).softmax(1)
    top = w.argmax(1,keepdim=True)
    debt = (-m).relu()
    total = z*cap.sum(1,True).clamp_min(10.)/10.
    ratio = (total/debt.clamp_min(1e-14)).clamp(0.,1.)
    at = lambda a:a.gather(1,top).squeeze(1)
    log = torch.stack([w.amax(1),at(debt),at(ratio),move.sum(1),
                       (m<0).double().sum(1),obs[1].mean(1),
                       (TARGET-obs[1][:,:C]).relu().mean(1)],1)
    return x-move,memory,plan[0],log


@torch.no_grad()
def audit():
    torch.set_num_threads(1)
    h,ids,p = dataset("valid","cuda")
    with np.load(DATA/"valid.npz") as data:
        feasible = data["feasible"]
        sel = data["stage"]==0
    x = p[sel]
    h = h[ids[sel]]
    scene = Refresh(h)
    networks = load_networks(WORK,MODES,code(),"cuda")
    scores, history = [], []
    for seed in (0,1):
        net = networks["use_post_net",seed]
        original = run(h,x,"use_post_net",net,trace=True)
        for mode in ("original","no_global","no_price","neither"):
            pos = [x]
            rates,plans,logs = [],[],[]
            state = None
            for _ in range(STEPS):
                obs = scene.observe(pos[-1])
                rates.append(obs[1])
                y,state,d,log = decision(scene,pos[-1],obs,net,state,mode)
                pos.append(y)
                plans.append(d)
                logs.append(log)
            rates.append(scene.observe(pos[-1])[1])
            arrays = [torch.stack(seq,1) for seq in (rates,pos,plans)]
            if mode=="original":
                for a,b in zip(original,arrays):
                    torch.testing.assert_close(a,b,rtol=0,atol=1.e-10)
            r,power,d = [a.cpu().numpy() for a in arrays]
            replay(h.cpu().numpy(),power,r)
            stats = metrics(r,power,d)
            log = torch.stack(logs,1).cpu().numpy()
            for j,flag in enumerate(feasible):
                meta = dict(seed=seed,draw=j,possible=int(flag),mode=mode)
                scores.append(dict(**meta,**{k:float(v[j]) for k,v in stats.items()}))
                for t,values in enumerate(log[j]):
                    wr,df,possible,mov,bad,rate,loss = values
                    next_loss = np.maximum(TARGET-r[j,t+1,:C],0).mean()
                    history.append(dict(**meta,t=t,price=wr,debt=df,fraction=possible,
                        move=mov,bad=bad,rate=rate,loss=loss,benefit=loss-next_loss,
                        change=r[j,t+1].mean()-rate))
            for sub in (True,False):
                take = feasible==sub
                print(seed,mode,sub,"last",stats["last"][take].sum(),
                      "rate/def/move",*[round(stats[k][take].mean(),5) for k in ("rate","loss","move")])
    save(Path("frozen_valid.csv"),scores)
    save(Path("frozen_steps.csv"),history)


if __name__=="__main__":
    audit()
