"""Run the exact U8 schedule and objective with a different residual input encoding."""
from fields_core import *


def gate():
    assert read(HERE/"gate.json")["lock"]==pin()
    return digest(HERE/"gate.json")


def train(task):
    goal_fit.gate,goal_fit.model,goal_fit.FIT=gate,model,FIT
    name,h=goal_fit.run(task)
    dr=FIT/name
    seed=name[-1]
    old=U8/f"fit/early{seed}"
    history=read(dr/"history.json")
    original=read(old/"history.json")
    for a,b in zip(history,original,strict=True):
        assert a["spec"]==b["spec"] and a["lr"]==b["lr"]
    if name.startswith("separate"):
        a,b=[torch.load(f/"end.pt",weights_only=True,map_location="cpu") for f in (old,dr)]
        for k in a:
            torch.testing.assert_close(a[k],b[k],rtol=1e-8,atol=1e-10)
        print("CONTROL",name,max(float((a[k]-b[k]).abs().max()) for k in a),flush=True)
    return name,h


if __name__=="__main__":
    torch.set_num_threads(1)
    locked=gate()
    FIT.mkdir(exist_ok=True)
    assert not (FIT/"seal.json").exists()
    with ProcessPoolExecutor(6) as pool:
        models=dict(pool.map(train,[(arm,s) for s in (0,1) for arm in COORDINATES]))
    assert locked==gate() and len(models)==6
    save(FIT/"seal.json",dict(gate=locked,models=models,histories={k:digest(FIT/k/"history.json") for k in models}))
    print("PASS",digest(FIT/"seal.json"))
