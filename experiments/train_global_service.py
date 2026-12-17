"""Exact Pair schedule. Add a zero-start graph broadcast as a second optimizer group."""
from pathlib import Path
import sys

import torch

import train_condition as u
from src.genfp_global_service import GlobalService

ARMS = ("pair","global")


def attach(m,s):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(3+100*s)
        m.global_service=GlobalService(m.memory.hidden_size).to(m.readout.weight)
    return m


def model(arm,s,epoch,device="cpu"):
    assert arm in ARMS
    m=u.c.base("margin",s,device)
    if arm=="global":
        attach(m,s)
    if epoch:
        path=Path(f"out/{arm}{s}/e{epoch}.pt")
        m.load_state_dict(torch.load(path,map_location=device,weights_only=True))
    return m.eval()


class Recorder:
    def __init__(self,arm,s):
        self.arm,self.seed=arm,s
        self.reset()

    def setup(self,m,opt,root):
        assert opt.param_groups[0]["lr"]==2.5e-4
        if self.arm=="global":
            attach(m,self.seed)
            m.context_sink=self.record
            opt.add_param_group(dict(params=m.global_service.parameters(),lr=2.5e-3))
        self.snapshot(m,root,0)

    def record(self,context,edge,mask):
        if self.active and len(self.values)>=5:
            cs,cl=context.double().chunk(2)
            norm=(edge.double().square().sum(2)*mask).sum(1)/mask.sum(1)
            a,b=norm.chunk(2)
            self.values.append(((cs-cl).norm(dim=1)/((a+b)*.5).sqrt().clamp_min(1e-12)).tolist())
        elif self.active:
            self.values.append(None)

    def capture(self):
        self.active=False
        if self.arm=="pair":
            return {}
        assert len(self.values)==20
        return dict(ratio=self.values[5:])

    def reset(self):
        self.active=True
        self.values=[]

    @staticmethod
    def snapshot(m,root,ep):
        path=root/"temp.pt"
        torch.save(m.state_dict(),path)
        path.replace(root/f"e{ep}.pt")


if __name__=="__main__":
    arm,s=sys.argv[1],int(sys.argv[2])
    torch.set_num_threads(1)
    u.a.enable_strict_determinism(3+100*s)
    u.train(arm,s,service_trial=Recorder(arm,s))
