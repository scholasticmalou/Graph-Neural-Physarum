from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
from execute_micro import (HERE,FIT,torch,stream,init,pin,ARMS,state,sha,save,read,rollout)


def proof():
    gate=read(HERE/"gate.json")
    assert pin()==gate["lock"]
    return sha(HERE/"gate.json")


def worker(task):
    name,seed=task
    path=FIT/f"{name}{seed}"
    path.mkdir(exist_ok=True)
    actor,adapt,layer=init(name,seed)
    locked=(state(actor.state_dict()),state(adapt.state_dict()))
    initial=state(layer.state_dict())
    assert initial==read(HERE/"gate.json")["result"]["cpu"][str(seed)][name]["weights"]
    sig=dict(gate=proof(),parent=locked,initial=initial,arm=name,seed=seed)
    opt=torch.optim.AdamW(layer.parameters(),lr=.005,weight_decay=.0001)
    history=[]
    if (path/"resume.pt").exists():
        m=torch.load(path/"resume.pt",weights_only=True)
        assert m["sig"]==sig
        layer.load_state_dict(m["layer"])
        opt.load_state_dict(m["opt"])
        history=m["history"]
    for info,g,mask in stream(seed):
        t=info["step"]
        if t<len(history):
            assert all(info[k]==history[t][k] for k in info)
            continue
        tic=perf_counter()
        opt.param_groups[0]["lr"]=info["lr"]
        opt.zero_grad(set_to_none=True)
        r=rollout(actor,adapt,layer,g,mask)
        loss=r["loss"].mean()
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(layer.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        history.append(dict(**info,loss=float(loss.detach()),grad=float(grad),info=r["info"],
                            service=r["ok"].sum(0).tolist(),last=r["ok"][-1].tolist(),
                            ratio=r["ell"][-1].detach().exp().tolist(),seconds=perf_counter()-tic))
        del r,loss
        if len(history)%8==0:
            assert locked==(state(actor.state_dict()),state(adapt.state_dict()))
            temp=path/"temp.pt"
            torch.save(dict(sig=sig,layer=layer.state_dict(),opt=opt.state_dict(),history=history),temp)
            temp.replace(path/"resume.pt")
            save(path/"history.json",history)
            k=history[-8:]
            print(path.name,len(history)//8,round(sum(v["loss"] for v in k)/8,5),
                  sum(sum(v["last"]) for v in k),round(sum(v["seconds"] for v in k),1),flush=True)
    assert len(history)==192
    if not (path/"e24.pt").exists():
        torch.save(layer.state_dict(),path/"e24.pt")
    assert state(torch.load(path/"e24.pt",weights_only=True))==state(layer.state_dict())
    save(path/"done.json",dict(**sig,model=sha(path/"e24.pt"),history=sha(path/"history.json")))
    return path.name,sha(path/"done.json")


if __name__=="__main__":
    torch.set_num_threads(1)
    FIT.mkdir(exist_ok=True)
    assert not (FIT/"sealed.json").exists()
    sig=proof()
    with ProcessPoolExecutor(4) as pool:
        done=dict(pool.map(worker,[(k,i) for i in (0,1) for k in ARMS]))
    assert sig==proof() and len(done)==4
    save(FIT/"sealed.json",dict(gate=sig,files=done))
    print("PASS",sha(FIT/"sealed.json"))
