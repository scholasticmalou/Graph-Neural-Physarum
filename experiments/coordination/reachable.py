"""C3-D1: keep the local request intact, condition the broadcast on one-step help."""
import torch
from .policy_c3 import TARGET, STEPS, mv, limit, compress
from .refresh_policy import Refresh
from .c3_opportunity import factors


def reach(m, response, cap):
    help_all = response.relu()*(cap.sum(1, True)/10.).clamp_min(1.)
    debt = (-m).relu()
    # Dividing by the larger operand avoids differentiating an unbounded ratio.
    scale = torch.maximum(help_all,debt)
    return torch.where(debt>0, help_all/scale.clamp_min(1.e-14), 1.)


def misalign(a,m):
    # This permutation is a diagnostic intervention, never an input to a fitted arm.
    n = (m < 0).sum(1, True).clamp_min(1)
    idx = m.argsort(dim=1,stable=True)
    rank = torch.arange(m.size(1),device=m.device)[None,:]
    alt = torch.where(rank<n, (rank+1)%n, rank)
    return a.scatter(1,idx,a.gather(1,idx.gather(1,alt)))


def inputs(s,x,obs,mode):
    cap,plan,z = factors(s,x,obs)
    m = obs[2]
    b = s.price(m,z,True)
    f = s.inputs(x,obs,plan,b)
    if mode=="raw":
        return f,cap,plan[0]
    a = reach(m,z,cap)
    if mode=="cycle":
        a = misalign(a,m)
    elif mode!="help":
        raise ValueError(mode)
    short = (TARGET-obs[1][:,:s.count]).relu()*a
    global_state = torch.stack([(compress(m,.1)*a).amin(1),short.mean(1),short.amax(1)],dim=1)
    f = torch.cat((f[:,:,:12],global_state[:,None].expand(-1,x.size(1),-1),f[:,:,15:]),dim=2)
    return f,cap,plan[0]


def run(h,x,mode,net=None,steps=STEPS,trace=False):
    s = Refresh(h)
    state = None
    obs = s.observe(x)
    rates,powers,plans = [obs[1]],[x],[]
    for _ in range(steps):
        f,cap,d = inputs(s,x,obs,mode)
        score,state = net(f,state)
        x = x-limit(cap*score.sigmoid())
        obs = s.observe(x)
        rates.append(obs[1])
        if trace:
            powers.append(x)
            plans.append(d)
    rates = torch.stack(rates,1)
    return (rates,torch.stack(powers,1),torch.stack(plans,1)) if trace else rates
