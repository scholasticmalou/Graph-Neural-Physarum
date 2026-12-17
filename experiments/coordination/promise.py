"""Same-price, same-budget reference and a simultaneous release experiment."""
import torch
from .policy_c3 import mv, limit, STEPS
from .refresh_policy import Refresh
from .value_credit import importance


def promise(scene,x,obs,mode,net=None,memory=None):
    kind,when,rule = mode.split("_")
    i,rate,m = obs
    r = scene.capacity(x,obs,"slack")
    cap_factor = 10/r.sum(1,True).clamp_min(10)
    d = -cap_factor*r
    response = mv(scene.k,d)
    b = scene.price(m,response,when=="post")
    c = mv(scene.cross.transpose(1,2),importance(rate)/i)
    v = scene.direct/(scene.direct+i)
    if rule=="net":
        raw,memory = net(scene.inputs(x,obs,(d,v,c),b),memory)
        take = raw.sigmoid()
    elif rule=="load":
        take = c/(v+c)
    elif rule=="price":
        take = c/(v+c)*(.5-.5*b/(b.abs()+1/scene.count))
    elif rule=="all":
        take = 1.
    else:
        raise ValueError(rule)
    urgency = (-m/(scene.u*i[:,:scene.count])).relu().amax(1,True)
    if kind=="floor":
        upper = r
    elif kind=="joint":
        effect = (r[:,:scene.count]+response/cap_factor).relu()
        upper = torch.cat(((m+urgency*effect).relu(),r[:,scene.count:]),dim=1)
    else:
        raise ValueError(kind)
    guaranteed = urgency*r
    move = guaranteed+(upper-guaranteed)*take
    return x-limit(move),memory,d


def run(h,x,mode,net=None,steps=STEPS,trace=False):
    scene = Refresh(h)
    memory = None
    obs = scene.observe(x)
    states,rates,plans = [x],[obs[1]],[]
    for _ in range(steps):
        x,memory,d = promise(scene,x,obs,mode,net,memory)
        obs = scene.observe(x)
        rates.append(obs[1])
        states.append(x)
        plans.append(d)
    rr = torch.stack(rates,1)
    return (rr,torch.stack(states,1),torch.stack(plans,1)) if trace else rr
