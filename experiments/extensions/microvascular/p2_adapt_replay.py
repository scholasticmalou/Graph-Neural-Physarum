"""Read-only epoch replay for triage. Never overwrite a training checkpoint."""
import argparse
from p2_adapt import (TRAIN, mode, build, optimizer, step_grad, torch, batches, rollout,
                      fixed, state, read)


def replay(arm,seed):
    torch.set_num_threads(1)
    folder = TRAIN/f"{arm}{seed}"
    r = torch.load(folder/"resume.pt",map_location="cpu",weights_only=True)
    net = build(arm,seed)
    opt = optimizer(net,arm)
    net.load_state_dict(r["state"])
    opt.load_state_dict(r["opt"])
    j = len(r["log"])
    assert j==len(read(folder/"history.json")) and j%8==0
    assert fixed(net)==r["origin"]["fixed"]
    print("resume",arm,seed,j,state(net.state_dict()),flush=True)
    for info,g,occ in batches(seed):
        if info["step"]<j:
            continue
        print("step",info["step"],flush=True)
        for group in opt.param_groups:
            group["lr"]=info["lr"]*group["multiplier"]
        opt.zero_grad(set_to_none=True)
        r = rollout(net,g,occ,mode(arm))
        print("forward",r["info"]["ledger"],r["info"]["fixes"],flush=True)
        norms = step_grad(net,arm,r["loss"])
        print("grads",norms,flush=True)
        opt.step()
        if info["step"]==j+7:
            break


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm")
    parser.add_argument("seed",type=int)
    args=parser.parse_args()
    replay(args.arm,args.seed)
