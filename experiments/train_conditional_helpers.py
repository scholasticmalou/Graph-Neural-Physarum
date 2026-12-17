"""Shared deterministic initialization, update order and coverage counters."""
from pathlib import Path
import torch
from audit_frozen_paths import STAMP, a, e, u, write_result
from src.genfp_conditional import Conditional

digest=e.digest


def make(arm,s,device='cpu'):
    with torch.random.fork_rng(devices=[]):
        base=u.c.base('w1',s)
        start=u.c.base('margin',s)
        assert a.sha256_tensors(base.state_dict())==STAMP['weights']['w1'+str(s)]
        assert a.sha256_tensors(start.state_dict())==STAMP['weights']['margin'+str(s)]
        torch.random.default_generator.manual_seed(3+100*s)
        if arm=='direct':
            return Conditional(base,start,'both',direct=True).double().to(device)
        return Conditional(base,start,arm).double().to(device)


def schedule(s):
    for rec in e.read(Path(f'prior/out/margin{s}/manifest.json'))['history']*2:
        for ids,loose,nom in u.plan(rec,'pair'):
            assert torch.equal(ids,loose)
            for h in (0,1):
                yield rec['task'],ids,nom,h


def coverage(logs):
    def extract(name):
        return torch.stack([v[name] for v in logs])
    active=extract('alpha')>0
    l=extract('l')
    rho=extract('rho')[5:]
    seen=active.cumsum(0)[4:-1]>0
    outside=~active[5:]
    grad=(1-extract('alpha')[5:])*l[4:-1]*rho*(1-rho)
    ans=[]
    for sl in (slice(0,8),slice(8,None)):
        exits=(outside & active[4:-1])[:,sl]
        after=(outside & seen)[:,sl]
        ans.append(dict(n=after.numel(),active=int(active[5:,sl].sum()),prefix=int(active[:5,sl].sum()),
                        exits=int(exits.sum()),exited=int(exits.any(0).sum()),after=int(after.sum()),
                        eligible=int((grad[:,sl]>0).sum()),rho_sum=float(rho[:,sl][after].sum()),
                        level_sum=float(l[5:,sl][after].sum()),max_delta=float(extract('delta')[5:,sl].abs().max())))
    return ans
