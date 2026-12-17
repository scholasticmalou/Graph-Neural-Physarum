"""Train the same Global Service actor to E24 with a tighter efficiency target."""
import math
from pathlib import Path
import sys

import torch

from train_global_service import Recorder, u

UPDATES = 384


def rate(i):
    assert 0 <= i < UPDATES
    return .00025 + .00225 * .5 * (1 + math.cos(math.pi * i / (UPDATES-1)))


def cost_loss(y, ref):
    assert y.shape == ref.shape and y.ndim == 1 and not ref.requires_grad
    return ((y/ref).log()-1e-8).relu()


class MatchedStart(Recorder):
    def setup(self, m, opt, root):
        super().setup(m,opt,root)
        original = torch.load('e12'/root/'e0.pt',weights_only=True)
        assert u.a.sha256_tensors(m.state_dict()) == u.a.sha256_tensors(original)
        assert sum(p.numel() for p in opt.param_groups[1]['params']) == 624


if __name__=='__main__':
    torch.set_num_threads(1)
    s=int(sys.argv[1])
    assert s in (0,1) and len(list(Path('diag').glob('*.json')))==40
    u.a.enable_strict_determinism(3+100*s)
    u.train('global',s,service_trial=MatchedStart('global',s),cycles=2,cost_loss=cost_loss,head_rate=rate)
