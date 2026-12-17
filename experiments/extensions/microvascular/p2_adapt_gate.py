"""CPU and CUDA: before the first update, verify identity and gradient routes."""
from p2_adapt import (HOME, ARMS, lock, mode, inherited, build, step_grad, optimizer, audit,
                      group_state, fixed, batches, state, save, sha, torch, rollout, stack, blocks)
from p2_feedback_gate import close, bad, mismatch


def check(device,seed):
    meta,graph,occ = next(batches(seed))
    g,mask = graph.to(device),occ.to(device)
    parent = inherited(seed).to(device)
    initial = state(parent.state_dict())
    values,outputs = {},{}
    for arm in ARMS:
        net = build(arm,seed,device)
        assert state(net.state_dict())==initial
        inactive = next(net.fixed["base"].core.edge_fault.parameters())
        inactive.requires_grad_(True)
        bad(lambda: audit(net,arm))
        inactive.requires_grad_(False)
        unchanged = fixed(net)
        orig = group_state(net,arm)
        opt = optimizer(net,arm)
        with torch.no_grad():
            ref = rollout(parent,g,mask,mode(arm),True)
        r = rollout(net,g,mask,mode(arm),True)
        x = stack(r,"x","frames")
        y = stack(ref,"x","frames")
        close(x,y,1.e-10,1.e-8)
        close(r["loss"],ref["loss"],1.e-10,1.e-8)
        starts = [r["actions"][0]["eta"],r["actions"][0]["alpha"]]
        if arm.endswith("_live"):
            starts += [r["actions"][0][k] for k in ("change","hidden")]
        early = torch.autograd.grad(r["ell"][-1].sum(),starts,retain_graph=True)
        assert all(torch.isfinite(t).all() and t.norm()>1.e-14 for t in early)
        grads = step_grad(net,arm,r["loss"],check=True)
        assert all(z["norm"]>1.e-14 for z in grads.values())
        if arm.endswith("_live"):
            a,b = blocks(net)
            for name in ("quota","step"):
                same = values[arm.replace("live","heads")]["grads"][name]
                assert abs(grads[name]["norm"]-same["norm"]) < 1e-8
        opt.step()
        assert fixed(net)==unchanged and all(p.isfinite().all() for p in net.parameters())
        assert all(not p.requires_grad or p.grad is not None for p in net.parameters())
        assert all(p.grad is None for p in net.parameters() if not p.requires_grad)
        now = group_state(net,arm)
        assert all(now[k]!=orig[k] for k in orig)
        opt.zero_grad(set_to_none=True)
        post = rollout(net,g,mask,mode(arm))
        after = step_grad(net,arm,post["loss"],check=True)
        info = dict(grads=grads,step2=after,first_to_last=[v.norm().item() for v in early],
                    delta=mismatch(x,y),parent=initial,groups=orig,frozen=unchanged,
                    parameters={k:sum(p.numel() for p in ps) for k,ps in audit(net,arm).items()},
                    physical_states=3*16*len(mask),response=r["info"]["response"])
        print(device,seed,arm,info["delta"],info["parameters"],flush=True)
        values[arm] = info
        outputs[arm] = x.detach().cpu()
        del r,ref,post,net,starts,x,y
    return values,outputs


def main():
    torch.set_num_threads(1)
    dest = HOME/"gate.json"
    assert not dest.exists()
    bad(lambda: mode("reinit"))
    proof = dict(lock=lock(),device=torch.cuda.get_device_name(),checks={})
    for seed in (0,1):
        cpu,x = check("cpu",seed)
        cuda,y = check("cuda",seed)
        errors = {}
        for k in x:
            close(x[k],y[k],1.e-7,1.e-6)
            errors[k] = mismatch(x[k],y[k])
            assert cpu[k]["parent"]==cuda[k]["parent"]
        proof["checks"][str(seed)] = dict(cpu=cpu,cuda=cuda,errors=errors)
    save(dest,proof)
    print("PASS",sha(dest),flush=True)


if __name__=="__main__":
    main()
