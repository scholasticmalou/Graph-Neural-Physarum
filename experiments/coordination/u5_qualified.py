"""U5: train for efficiency only at currently qualified states; keep all service losses."""
from pathlib import Path
from unittest.mock import patch
import sys
import torch
import u3_run as run
import u1_transport as tr
import src.genfp.aligned as policy

base=tr.rollout


def qualified(net,ds,task,mode='full',steps=15):
    original,history=base(net,ds,task,mode,steps)
    _,cost,margin,_=history
    if torch.is_grad_enabled():
        value=(cost[:,1:]/cost[:,:1]).log() if task.power_weight is None else cost[:,1:]
        unearned=value*(margin[:,1:]<0)
        removed=.5*(unearned.mean()+unearned[:,-1].mean())
        original=original-removed
    return original,history


if __name__=='__main__':
    features=policy.features
    pin=run.signature()
    pin[Path(__file__).name]=run.lp.sha(__file__)
    with patch.object(policy,'features',lambda f,b:features(f,b).detach()), \
         patch.object(run,'signature',lambda:pin),patch.object(tr,'rollout',qualified):
        run.main(sys.argv)
