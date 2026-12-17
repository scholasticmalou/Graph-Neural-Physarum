"""U17 FSNet on thermal and linear tasks. Only fixed-length training uses train inputs."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from experiments.baselines.external_graph import DesignGraph,Predictor,repair
from experiments.baselines.external_admission import AUTHOR,load_author_solver,permute
from experiments.baselines.external_learning import update
from experiments.baselines.transfer_data import DIR,SPEC,EPOCHS,batches,suite
from experiments.baselines.fit_external import save
from experiments.transport_adapters import Thermal
from src.determinism import sha256_file as sha

RUN = Path("fit")
SOURCE = Path(__file__).parent


def verify():
    seal = json.loads((DIR/"seal.json").read_bytes())
    assert sha(SPEC)==seal["protocol"] and sha(SOURCE/"transfer_data.py")==seal["script"]
    return dict(data=sha(DIR/"seal.json"),protocol=sha(SPEC),author=sha(AUTHOR),
                scripts={p:sha(SOURCE/p) for p in ("transfer_data.py","transfer_fit.py","external_graph.py",
                    "external_learning.py","fsnet_water.py")})


class PublicGraph(DesignGraph):
    def __init__(self,ds,task):
        super().__init__(ds,task)
        if isinstance(ds,Thermal):
            # Only unused node entries of edge-only channels. Keep input width and predictor capacity.
            self.static[:,:self.n,7] = ds.hot.heat/36.
            self.static[:,:self.n,8] = ds.hot.rad/(5.670374419e-8*.04)
            self.static[:,:self.n,9] = ds.hot.ambient/305.
            self.static[:,:self.n,10] = (self.origin.equilibrium.state.p-ds.hot.ambient)/10.
        assert self.static.isfinite().all()


def batch(ds,task,net,opt,author,gate=False):
    g = PublicGraph(ds,task)
    z = net(g)
    if gate:
        copy,order = permute(g)
        torch.testing.assert_close(net(copy),z[:,order],atol=1.e-11,rtol=1.e-10)
        assert abs(g.shares(z)-ds.initial).sum()>1.e-10
    active = bool(g.constraint.any())
    if active:
        assert g.constraint.any(1).all()
        after,penalty,solver = repair(g,z,author,training=True)
    else:
        after,penalty = z,0.
    reading = g.measure(after)
    loss = reading.cost.mean()+penalty
    norm = update(loss,net.parameters(),opt)
    assert all(torch.isfinite(p).all() for p in net.parameters())
    return dict(loss=float(loss.detach()),grad=norm,steps=solver.derivatives if active else 0,
                n=len(z),calls=g.bills*len(z),repair=active)


def train(kind,seed,pilot=False):
    torch.set_num_threads(1)
    lock = verify()
    data = suite(kind,"train")
    torch.manual_seed(seed)
    model = Predictor(20).double()
    author = load_author_solver(AUTHOR)
    opt = torch.optim.Adam(model.parameters(),lr=.0005)
    if pilot:
        timings = []
        for i,(ds,task) in enumerate(batches(kind,data,0,seed)):
            if kind=="function" and i not in (0,4):
                continue
            tick = perf_counter()
            row = batch(ds,task,model,opt,author,True)
            timings.append(dict(seconds=perf_counter()-tick,**row))
            if len(timings)>=(8 if kind=="heat" else 2):
                break
        assert max(r["seconds"] for r in timings)<30
        if kind=="function":
            assert [r["repair"] for r in timings]==[False,True]
        save(Path("pilot_"+kind+".json"),dict(pin=lock,rows=timings))
        print(kind,[(round(z["seconds"],3),z["calls"]) for z in timings],flush=True)
        return
    assert json.loads(Path("pilot_"+kind+".json").read_bytes())["pin"]==lock
    folder = RUN/f"{kind}{seed}"
    folder.mkdir(parents=True,exist_ok=True)
    path,history = folder/"last.pt",[]
    if path.exists():
        old = torch.load(path,weights_only=True,map_location="cpu")
        assert old["pin"]==lock and old["seed"]==seed and old["kind"]==kind
        model.load_state_dict(old["model"])
        opt.load_state_dict(old["opt"])
        history = old["history"]
    for e in range(len(history),EPOCHS[kind]):
        tick = perf_counter()
        rows = [batch(ds,task,model,opt,author) for ds,task in batches(kind,data,e,seed)]
        assert sum(v["n"] for v in rows)==len(data)*(1 if kind=="heat" else 2)
        info = dict(epoch=e+1,seconds=perf_counter()-tick,updates=rows)
        history.append(info)
        state = dict(pin=lock,kind=kind,seed=seed,history=history,model=model.state_dict(),opt=opt.state_dict())
        temp = path.with_suffix(".tmp")
        torch.save(state,temp)
        temp.replace(path)
        save(folder/"history.json",history)
        print(kind,seed,e+1,round(info["seconds"],2),sum(v["calls"] for v in rows),flush=True)
    assert len(history)==EPOCHS[kind]
    torch.save(model.state_dict(),folder/"end.pt")
    save(folder/"complete.json",dict(pin=lock,kind=kind,seed=seed,epochs=len(history),
         weights=sha(folder/"end.pt"),history=sha(folder/"history.json"),
         calls=sum(v["calls"] for t in history for v in t["updates"]),
         params=sum(p.numel() for p in model.parameters()),seconds=sum(t["seconds"] for t in history)))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("kind",choices=list(EPOCHS))
    parser.add_argument("seed",type=int,choices=(0,1))
    parser.add_argument("--pilot",action="store_true")
    train(**vars(parser.parse_args()))
