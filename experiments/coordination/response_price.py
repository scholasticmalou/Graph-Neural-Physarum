"""D2. Attach the achievable finite service improvement to the responsible coordinates."""
import torch
from .policy_c3 import STEPS, TARGET, mv, limit, compress
from .refresh_policy import Refresh
from .c3_opportunity import factors
from .reachable import reach


def credit(m,z,required):
    debt = (-m).relu()
    gain = z.relu()
    active = (gain>0) & (debt>0)
    # Do not divide by vanishing response on the flat part of the secant.
    den = torch.where(active,torch.maximum(gain,debt),torch.ones_like(gain))
    return torch.where(active, debt/den, 0.)/required


def features(s,x,obs,mode):
    cap,plan,z = factors(s,x,obs)
    m = obs[2]
    w = (-(m+z)/.01).softmax(1)
    a = credit(m,z,s.u*obs[0][:,:s.count])
    if mode=="spread":
        a = a.mean(1,True).expand_as(a)
    elif mode not in ("credit","both"):
        raise ValueError(mode)
    b = mv(s.k.transpose(1,2),w+a)
    f = s.inputs(x,obs,plan,b)
    if mode=="both":
        scale = reach(m,z,cap)
        short = (TARGET-obs[1][:,:s.count]).relu()*scale
        summary = torch.stack([(compress(m,.1)*scale).amin(1),short.mean(1),short.amax(1)],dim=1)
        f = torch.cat((f[:,:,:12],summary[:,None,:].expand(-1,x.size(1),-1),f[:,:,15:]),2)
    return f,cap,plan[0]


def run(h,x,mode,net=None,steps=STEPS,trace=False):
    s = Refresh(h)
    state = None
    obs = s.observe(x)
    rates,powers,plans = [obs[1]],[x],[]
    for _ in range(steps):
        f,cap,d = features(s,x,obs,mode)
        score,state = net(f,state)
        x = x-limit(cap*score.sigmoid())
        obs = s.observe(x)
        rates.append(obs[1])
        if trace:
            powers.append(x)
            plans.append(d)
    rates = torch.stack(rates,1)
    return (rates,torch.stack(powers,1),torch.stack(plans,1)) if trace else rates
