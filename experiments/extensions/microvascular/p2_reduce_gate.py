"""Synthetic training batches only. Verify the interventions before frozen evaluation."""
from p2_reduce import (ROOT, LABELS, lock, batches, sha, save, torch, core, get, load,
                       inherited, state, intervention, verify_action, CLOSE, checked)


def reject(fn):
    try:
        fn()
    except (ValueError, AssertionError):
        return
    raise AssertionError("broken intervention accepted")


@torch.no_grad()
def gate(seed):
    _,g,occ = next(batches(seed))
    base=load("global_live",seed)[0]
    fixed=state(base.state_dict())
    reference=core.rollout(base,g,occ,"both",True)
    frozen=core.rollout(inherited(seed),g,occ,"both",True)
    other=core.rollout(load("old_live",seed)[0],g,occ,"ref",True)
    a=reference["actions"][0]
    reject(lambda: get("unknown",seed))
    reject(lambda: verify_action("only_f",a))
    reject(lambda: verify_action("full_move",a))
    reject(lambda: verify_action("neural",a))
    reject(lambda: verify_action("uniform",dict(a,raw=a["raw"]*0,rank=a["rank"]*0,change=a["change"]*0)))
    out={}
    for label in LABELS:
        ref = frozen if label=="frozen_neural" else other if label=="continued_brake" else reference
        old = ref["actions"][0]
        net,mode,_ = get(label,seed)
        key = state(net.state_dict())
        seen = []
        def hook(module,args):
            seen.append(args[0][:,:,49])
        handle = net.fixed["coord"].register_forward_pre_hook(hook)
        try:
            with intervention(label), checked() as fixes:
                r=core.rollout(net,g,occ,mode,True)
        finally:
            handle.remove()
        assert state(net.state_dict())==key and len(seen)==15
        for action in r["actions"]:
            verify_action(label,action)
        now = r["actions"][0]
        for field in ("source","full","hidden","q_s","q_f","weight","credit"):
            CLOSE(now[field],old[field],0.)
        if label=="no_credit":
            assert not torch.stack(seen).any()
            reject(lambda: CLOSE(now["change"],old["change"],0.))
        else:
            assert torch.stack(seen).abs().max()>0
            CLOSE(seen[0],old["rank"]/torch.hypot(old["rank"],old["rank"].new_tensor(10.)))
        if label in ("neural","frozen_neural"):
            CLOSE(now["change"],old["change"],0.)
        if label=="rank":
            CLOSE(now["rank"],old["rank"],0.)
        if label not in ("only_s","only_f","half_quota"):
            CLOSE(old["theta"],now["theta"],0.)
        if label not in ("continued_brake",):
            reject(lambda: CLOSE(core.stack(ref,"x","frames"),core.stack(r,"x","frames")))
        out[label]=dict(trajectory_delta=(core.stack(ref,"x","frames")-core.stack(r,"x","frames")).abs().max().item(),
                        model=key,info=r["info"],corrections=fixes)
        print(seed,label,out[label]["trajectory_delta"],flush=True)
    repeat=core.rollout(base,g,occ,"both",True)
    CLOSE(core.stack(reference,"x","frames"),core.stack(repeat,"x","frames"),0.)
    assert state(base.state_dict())==fixed
    return dict(origin=fixed,interventions=out,sessions=len(LABELS)+4,equilibria=(len(LABELS)+4)*128)


if __name__=="__main__":
    torch.set_num_threads(1)
    file=ROOT/"gate.json"
    assert not file.exists()
    sig=lock()
    results={str(seed):gate(seed) for seed in (0,1)}
    assert sig==lock()
    save(file,dict(lock=sig,results=results))
    print("PASS",sha(file),flush=True)
