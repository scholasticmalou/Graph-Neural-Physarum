"""C3-D3: causal relay before a single price transpose, with no extra prediction."""
import torch

from .c3_opportunity import factors
from .policy_c3 import STEPS, mv
from .refresh_policy import Refresh
from .response_price import credit


def relay(m,z,required,previous):
    debt = (-m).relu()
    denom = debt+z.relu()
    strength = (debt/denom.clamp_min(1.e-14)).amax(1,True)
    return strength*previous/(1+required*previous)


def run(h,x,mode,net=None,steps=STEPS,trace=False):
    scene = Refresh(h)
    obs = scene.observe(x)
    memory = None
    previous = torch.zeros_like(obs[2])
    rates,powers,plans = [obs[1]],[x],[]
    for _ in range(steps):
        cap,plan,z = factors(scene,x,obs)
        m = obs[2]
        required = scene.u*obs[0][:,:scene.count]
        a = credit(m,z,required)
        v = relay(m,z,required,previous)
        if mode=="shift":
            v = v.roll(1,dims=1)
        elif mode=="off":
            v = v*0
        elif mode!="relay":
            raise ValueError(mode)
        price = (-(m+z)/.01).softmax(1) + a + v
        b = mv(scene.k.transpose(1,2),price)
        f = scene.inputs(x,obs,plan,b)
        score,memory = net(f,memory)
        use = score.sigmoid()
        gross = cap*use
        gamma = 10/gross.sum(1,True).clamp_min(10)
        previous = (gamma*use*(-b).relu())[:,:scene.count]
        x = x-gamma*gross
        obs = scene.observe(x)
        rates.append(obs[1])
        if trace:
            powers.append(x)
            plans.append(plan[0])
    rates = torch.stack(rates,1)
    return (rates,torch.stack(powers,1),torch.stack(plans,1)) if trace else rates
