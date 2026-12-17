"""Fixed E12 rollout scoring and counterfactual requirements on a disjoint panel."""
import json
from pathlib import Path
import sys

import torch
import evaluate_closedloop as old
import train_condition as u

a,c,e = u.a,u.c,u.e
PANELS = (*old.PANELS,"next")


def trained(arm,s):
    root = Path(f"out/{arm}{s}")
    model = c.base("margin",s)
    meta = e.read(root/"manifest.json")
    assert meta["weights"] == e.digest(root/"e12.pt")
    assert meta["initial"] == a.sha256_tensors(model.state_dict())
    assert meta["arm"] == arm and meta["seed"] == s
    model.load_state_dict(torch.load(root/"e12.pt",weights_only=True))
    return model.eval()


def lock():
    stamps = {}
    for arm in u.ARMS:
        for s in (0,1):
            root = Path(f"out/{arm}{s}")
            source = Path(f"prior/out/margin{s}/manifest.json")
            info = e.read(root/"manifest.json")
            assert info["source"] == e.digest(source) and info["history"] == e.digest(root/"history.json")
            assert all(e.digest(Path(k))==v for k,v in info["refs"].items())
            log = e.read(root/"history.json")
            assert len(log)==12
            for ref,row in zip(e.read(source)["history"],log,strict=True):
                assert ref["task"]==row["task"] and ref["epoch"]==row["epoch"]
                batches = [(i.tolist(),j.tolist(),k.tolist(),h) for i,j,k in u.plan(ref,arm) for h in (0,1)]
                assert len(row["updates"])==16
                for sample,rec in zip(batches,row["updates"],strict=True):
                    assert sample==(rec["strict"],rec["loose"],rec["normal"],rec["head"])
            stamps[arm+str(s)] = a.sha256_tensors(trained(arm,s).state_dict())
    stamps.update(e.fingerprint(old.controls()))
    with Path("locked.json").open("x") as f:
        json.dump(dict(weights=stamps,protocol=e.digest(Path("experiments/GENFP_CONDITION_2026-12-12.md"))),f)


def assess(model, cases, detailed):
    result = {}
    if detailed:
        original,_,x0,x,_ = cases["tight"]
        cases = dict(cases,loose=(original,original,x0,x,None))
    for task,batch in cases.items():
        traces = []
        sink = (lambda path,trace:traces.append((path,trace))) if detailed else None
        rows = e.evaluate(model,"path",batch,None,trace_sink=sink)
        if detailed:
            path,trace = traces[0]
            for i,r in enumerate(rows):
                r["diss_t"] = [float(sol[1][i]) for sol in trace]
                assert r["diss_t"][-1] == r["diss"]
            if task=="loose":
                co = a.ADAPTER.coordinates(original)
                for key in ("tight","wide"):
                    g = cases[key][1]
                    blind = [e.score(g,co,y) for y in path]
                    for (_,p),(_,q) in zip(blind,trace,strict=True):
                        torch.testing.assert_close(p,q)
                    d = torch.stack([b[0] for b in blind])
                    for i,actual in enumerate(result[key]):
                        depth = d[:,i].amax(1)
                        assert abs(float(depth[0])-actual["start"])<1e-9
                        new = (d[1:,i]>e.TOL)&(d[0,i]<=e.TOL)
                        actual["blind_path"] = depth.tolist()
                        actual["blind_clean"] = bool(depth[-1]<=e.TOL and not new.any())
        result[task] = rows
    return result


@torch.no_grad()
def run(indices,reference):
    models = old.controls()
    if not reference:
        models.update({k+str(s):trained(k,s) for k in u.ARMS for s in (0,1)})
        assert e.fingerprint(models)==e.read(Path("locked.json"))["weights"]
    hashes = e.fingerprint(models)
    previous = e.read(Path("previous/GENFP_CLOSEDLOOP_2026-12-12.json"))["files"]
    for i in indices:
        split,h,j = e.JOBS[i%20]
        assert 0<=i<80 and (not reference or i>=60)
        folder = Path(PANELS[i//20])
        cases = e.inputs(split,h,j,True,folder=folder)
        detailed = i>=60 and "tight" in cases
        outputs = {k:{} for k in cases}
        if detailed:
            outputs["loose"]={}
        if not reference:
            source = Path(f"eval/ref{i}.json" if i>=60 else f"previous/eval/{i}.json")
            data = e.read(source)
            if i<60:
                assert e.digest(source)==previous[str(i)]
            assert data["shard"]==i and data["seal"]==e.digest(folder/"seal.json")
            assert (data["split"],data["head"],data["j"])==(split,h,j)
        for name,m in models.items():
            if not reference and name[:-1] in old.CONTROLS:
                assert data["hashes"][name]==hashes[name]
                for task in outputs:
                    outputs[task][name]=data["outputs"][task][name]
            else:
                for task,rows in assess(m,cases,detailed).items():
                    outputs[task][name]=rows
        assert e.fingerprint(models)==hashes
        file = Path(f"eval/{'ref' if reference else ''}{i}.json")
        file.write_text(json.dumps(dict(shard=i,head=h,j=j,split=split,seal=e.digest(folder/"seal.json"),
            hashes=hashes,outputs=outputs),allow_nan=False))
        print(file,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    a.enable_strict_determinism(0)
    if sys.argv[1]=="lock":
        lock()
    else:
        run(list(map(int,sys.argv[2:])),sys.argv[1]=="ref")
