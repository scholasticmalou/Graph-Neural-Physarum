"""D2 paired fits and the interaction with D1. No model selection on test graphs."""
from functools import partial
from pathlib import Path

import torch

from .policy_c3 import mv
from .refresh_policy import Refresh
from .c3_opportunity import factors
from .fit_reach import references, launch, total, stamp as first_stamp, OUT, D1
from .fit_credit import MODES, WORK, code as e_code
from .prepare_c3 import DATA, digest
from .reachable import run as first_run
from .response_price import run, credit
from .score_refresh import evaluate, load_networks

ROOT = Path("distributed")
MODES_D = ("credit","both")


def stamp():
    files = [Path(__file__),Path(__file__).with_name("response_price.py"),
             Path("experiments/protocols/GENFP_C3_RESPONSE_PRICE_2026-12-17.md")]
    return {**first_stamp(), **{p.name:digest(p) for p in files}}


def specific(device):
    from .train_c3 import dataset
    bank,ids,x = dataset("train",device)
    s = Refresh(bank[ids[:256]])
    p = x[:256]
    obs = s.observe(p)
    cap,_,z = factors(s,p,obs)
    d = -cap*(10/cap.sum(1,True).clamp_min(10))
    m = obs[2]
    need = s.u*obs[0][:,:s.count]
    a = credit(m,z,need)
    received = mv(s.k.transpose(1,2),a)*d
    amount = ((-m).relu()-(-m-z).relu())/need
    error = float((received.sum(1)-amount.sum(1)).abs().max())
    assert received.min()>-1.e-10 and error < 1.e-9
    assert (a[m>=0]==0).all() and (a>0).any()
    tiny = p.new_tensor([0.,1.e-20,.5,1.],requires_grad=True)
    unit = torch.ones_like(tiny)
    trial = credit(-unit,tiny,unit)
    torch.testing.assert_close(trial,p.new_tensor([0.,1.,1.,1.]))
    assert torch.isfinite(torch.autograd.grad(trial.sum(),tiny)[0]).all()
    return dict(credit_error=error)


def methods():
    ref = references()
    for (name,seed),net in load_networks(OUT,D1,first_stamp(),"cuda").items():
        ref[name,seed] = partial(first_run,mode=name,net=net,trace=True)
    for (name,seed),net in load_networks(WORK,MODES,e_code(),"cuda").items():
        if name=="use_post_net":
            for variant in ("credit","both","spread"):
                ref["frozen_"+variant,seed] = partial(run,mode=variant,net=net,trace=True)
    for (name,seed),net in load_networks(ROOT,MODES_D,stamp(),"cuda").items():
        ref[name,seed] = partial(run,mode=name,net=net,trace=True)
    return ref


def score():
    evaluate(DATA/"valid.npz",ROOT/"valid",methods(),list(MODES_D),False)
    total(ROOT/"valid")


if __name__=="__main__":
    launch(__spec__.name,ROOT,MODES_D,run,stamp,specific,score)
