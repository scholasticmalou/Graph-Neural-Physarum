"""Four matched E24 arms with identical initial weights and training schedules."""
import json
from pathlib import Path
import sys
import time

import torch

from train_global_convergence import cost_loss, rate
from train_global_service import Recorder, attach, u
from src.genfp_service_paths import ServicePaths, ARMS
from src.hanoi_hydraulics import track_gga_calls

a,e = u.a,u.e
PROTOCOL = Path('experiments/GENFP_SERVICE_PAIR_2026-12-13.md')


def create(m,arm,s):
    attach(m,s)
    m.service_paths = ServicePaths(arm,m.memory.hidden_size).to(m.readout.weight)
    return m


def model(arm,s,epoch=24,device='cpu'):
    m = create(u.c.base('margin',s,device),arm,s)
    if epoch:
        m.load_state_dict(torch.load(f'out/{arm}{s}/e{epoch}.pt',map_location=device,weights_only=True))
    return m.eval()


class Trial(Recorder):
    def __init__(self,arm,s):
        super().__init__('global',s)
        self.output_label = arm
        self.stats = []
        self.activity = []

    def setup(self,m,opt,root):
        create(m,self.output_label,self.seed)
        ref = torch.load(f'ref/out/global{self.seed}/e0.pt',weights_only=True)
        assert a.sha256_tensors(ref)==a.sha256_tensors({k:v for k,v in m.state_dict().items() if k in ref})
        params = [*m.global_service.parameters(),*m.service_paths.parameters()]
        assert sum(p.numel() for p in params)==624+96
        opt.add_param_group(dict(params=params,lr=.0025))
        m.context_sink = self.record
        m.service_paths.register_forward_hook(self.observe)
        opt.register_step_pre_hook(self.gradients)
        self.snapshot(m,root,0)

    def observe(self,module,args,out):
        if torch.is_grad_enabled():
            self.activity.append([float(t.detach().norm(dim=-1).amax()) for t in out])

    def gradients(self,opt,args,kwargs):
        node,edge = opt.param_groups[1]['params'][-2:]
        g = torch.cat([node.grad,edge.grad],1).norm(dim=0)
        assert len(self.activity)==30 and g.isfinite().all()
        self.stats.append(dict(gradient=g.tolist(),output=self.activity))
        self.activity=[]


def train(arm,s):
    assert arm in ARMS and s in (0,1)
    env = a.enable_strict_determinism(3+100*s)
    trial = Trial(arm,s)
    stamp = e.digest(Path('physics/seal.json'))
    start = time.monotonic()
    with track_gga_calls() as calls:
        u.train('global',s,service_trial=trial,cycles=2,cost_loss=cost_loss,head_rate=rate)
    dest = Path(f'out/{arm}{s}')
    assert len(trial.stats)==384
    metadata = dict(arm=arm,seed=s,environment=env,seconds=time.monotonic()-start,
                    protocol=e.digest(PROTOCOL),witness=stamp,calls=calls.to_dict(),activity=trial.stats)
    (dest/'trial.json').write_text(json.dumps(metadata,allow_nan=False))
    print('complete',arm,s,metadata['seconds'],metadata['calls'])


if __name__=='__main__':
    torch.set_num_threads(1)
    train(sys.argv[1],int(sys.argv[2]))
