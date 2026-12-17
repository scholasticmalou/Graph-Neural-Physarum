"""U8 train only the common/conditioned 97-parameter residual."""
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import math
from goal_core import *


def gate():
    assert read(HERE/"gate.json")["lock"]==proof()
    return digest(HERE/"gate.json")


def run(item):
    name,seed=item
    torch.set_num_threads(1)
    net=model(seed,name)
    params=list(net.drive.residual.parameters())
    opt=torch.optim.AdamW(params,lr=.005,weight_decay=.0001)
    dr=FIT/f"{name}{seed}"
    dr.mkdir(exist_ok=True)
    locked=gate()
    history=[]
    if (dr/"resume.pt").is_file():
        old=torch.load(dr/"resume.pt",map_location="cpu",weights_only=True)
        assert old["gate"]==locked
        net.drive.residual.load_state_dict(old["model"])
        opt.load_state_dict(old["opt"])
        history=old["history"]
    for i,(spec,panel) in enumerate(batches(seed)):
        if i<len(history):
            assert history[i]["spec"]==spec
            continue
        start=perf_counter()
        lr=.0005+.0045*(1+math.cos(math.pi*i/(EPOCHS*4-1)))/2
        opt.param_groups[0]["lr"]=lr
        opt.zero_grad(set_to_none=True)
        loss,trace,first=path(panel,net)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        assert all(v.grad is None for v in net.parameters() if not v.requires_grad)
        assert torch.isfinite(loss)
        with torch.no_grad():
            z=trace["gain"][-1]
            ok=trace["violation"][-1]<=1.e-6
            wins=(ok&(z>1.e-8)).reshape(2,-1)
            diverge=(first["p"][:16]-first["p"][16:]).abs().sum(-1).mean()*.5
            history.append(dict(spec=spec,loss=float(loss),lr=lr,norm=float(norm),served=int(ok.sum()),
                both=int(wins.all(0).sum()),split=float(diverge),seconds=perf_counter()-start))
        opt.step()
        if (i+1)%4==0:
            torch.save(dict(history=history,model=net.drive.residual.state_dict(),opt=opt.state_dict(),
                            gate=locked),dr/"next.pt")
            (dr/"next.pt").replace(dr/"resume.pt")
            save(dr/"history.json",history)
            print(dr.name,spec["epoch"],round(float(loss.detach()),4),
                  sum(a["both"] for a in history[-4:]),round(sum(a["seconds"] for a in history[-4:]),1),flush=True)
    assert len(history)==EPOCHS*4 and gate()==locked
    torch.save(net.drive.residual.state_dict(),dr/"end.pt")
    return dr.name,digest(dr/"end.pt")


if __name__=="__main__":
    torch.set_num_threads(1)
    FIT.mkdir(exist_ok=True)
    assert not (FIT/"seal.json").exists()
    sig=gate()
    with ProcessPoolExecutor(4) as pool:
        models=dict(pool.map(run,[(k,s) for s in (0,1) for k in ARMS]))
    assert gate()==sig and len(models)==4
    hashes={}
    for s in (0,1):
        a,b=[read(FIT/f"{arm}{s}/history.json") for arm in ARMS]
        assert [r["spec"] for r in a]==[r["spec"] for r in b]
        for arm in ARMS:
            hashes[arm+str(s)]=digest(FIT/f"{arm}{s}/history.json")
    save(FIT/"seal.json",dict(models=models,histories=hashes,gate=sig))
    print("PASS",digest(FIT/"seal.json"))
