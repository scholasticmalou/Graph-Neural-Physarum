"""Keep all X22 modules; isolate physical feedback from re-adapting the shared backbone."""
import os
import sys
from pathlib import Path

HOME = Path(__file__).resolve().parent
PANEL = Path(os.environ["GENFP_X24"])
sys.path.insert(0,str(PANEL))
from p2_feedback_eval import evaluate, gate_lock
from p2_feedback_transfer import (X22, inherited, sha, read, save, require, torch, batches,
                                  state, stack, rollout, source, blocks, original)

ARMS = ("old_heads","global_heads","old_live","global_live")
JOBS = tuple((a,s) for a in ARMS for s in (0,1))
SPEC = HOME/"GENFP_MICRO_FEEDBACK_ADAPT_2026-12-16.md"
TRAIN = HOME/"fit"
ORIGIN = "e5c3f751c0728def151fb202be5aed94f8ebebf6820bc17995afec5155a6f372"


def lock():
    parent = PANEL/"release/complete.json"
    assert __debug__ and sha(parent)==ORIGIN
    assert read(parent)["lock"]==gate_lock() and read(parent)["rows"]==5364
    return dict(parent=ORIGIN,protocol=sha(SPEC),model=sha(Path(__file__)),
                gate=sha(HOME/"p2_adapt_gate.py"))


def mode(arm):
    require(arm in ARMS, "wrong arm")
    return "both" if arm.startswith("global_") else "ref"


def active(net,arm):
    a,b = blocks(net)
    modules = dict(quota=a,step=b)
    if arm.endswith("_live"):
        modules.update(coord=tuple(net.fixed["coord"].parameters()),
                       base=tuple(p for n,p in net.fixed["base"].named_parameters()
                                  if not n.startswith(("core.edge_fault.","core.node_fault."))))
    return modules


def audit(net,arm):
    params = active(net,arm)
    ids = [id(p) for block in params.values() for p in block]
    require(len(ids)==len(set(ids)), "overlapping groups")
    require(set(ids)=={id(p) for p in net.parameters() if p.requires_grad}, "wrong live modules")
    require(sum(p.numel() for p in net.parameters())==27861, "wrong capacity")
    return params


def fixed(net):
    return state({k:p for k,p in net.named_parameters() if not p.requires_grad})


def group_state(net,arm):
    names = {id(p):k for k,p in net.named_parameters()}
    return {k:state({names[id(p)]:p for p in params}) for k,params in audit(net,arm).items()}


def build(arm,seed,device="cpu"):
    net = inherited(seed).to(device)
    mode(arm)
    for block in active(net,arm).values():
        for p in block:
            p.requires_grad_(True)
    audit(net,arm)
    return net


def optimizer(net,arm):
    groups = [dict(params=list(ps),multiplier=.05 if k=="base" else 1.,label=k)
              for k,ps in audit(net,arm).items()]
    return torch.optim.AdamW(groups,lr=.005,weight_decay=1e-4)


def step_grad(net,arm,loss,check=False):
    params = audit(net,arm)
    ps = tuple(p for block in params.values() for p in block)
    if check:
        ordinary = torch.autograd.grad(loss.sum(),ps,retain_graph=True)
    eye = torch.eye(len(loss),device=loss.device,dtype=loss.dtype)
    per = torch.autograd.grad(loss,ps,eye,is_grads_batched=True)
    if check:
        for single,batch in zip(ordinary,per,strict=True):
            torch.testing.assert_close(single,batch.sum(0),atol=1e-8,rtol=2e-7)
    assert not per[len(params["quota"])][:,:,1:3].any()
    log = {}
    i = 0
    for k,block in params.items():
        grad = torch.cat([u.flatten(1) for u in per[i:i+len(block)]],dim=1)
        n = grad.norm(dim=1)
        scaled = grad/n.clamp_min(1.)[:,None]
        assert scaled.isfinite().all() and scaled.norm(dim=1).max()<1.+1e-10
        mean = scaled.mean(0)
        for p,chunk in zip(block,mean.split([p.numel() for p in block]),strict=True):
            p.grad = chunk.reshape_as(p).clone()
        log[k] = dict(norm=mean.norm().item(),peak=n.max().item(),clips=int((n>1).sum()),
                      mean_raw=n.mean().item())
        i += len(block)
    return log
