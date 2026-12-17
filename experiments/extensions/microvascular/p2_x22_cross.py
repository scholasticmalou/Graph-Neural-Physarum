"""Fixed X20 cut, swap the two readouts independently. No feedback from the actual candidate."""
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

from p2_x22_eval import contract
from p2_x22_model import BASE, OUT, original, torch, read, save, state, sha
from p2_x22_fit import load
from p2_x20_model import control, old, ops, np

sys.path.insert(0,os.environ["GENFP_X21"])
import p2_x21_replay as parent

DEST = BASE / "cross"


def locked():
    complete=OUT/"complete.json"
    record=read(complete)
    assert record["lock"]==contract()
    proof=parent.DEST/"complete.json"
    parent.pin(proof,"fa29987df0afdc3e6889f180e85d65f6078cb27e63b28fe6c7fa67a3cb8d8272")
    assert parent.lock()==read(proof)["lock"]
    return dict(code=sha(Path(__file__)), evaluation=sha(complete), witnesses=sha(proof))


@torch.no_grad()
def contrast(task):
    torch.set_num_threads(1)
    tag, side, seed=task
    name=f"{tag}_{side}_{seed}"
    sig=locked()
    path=DEST/(name+".csv")
    meta=path.with_suffix(".json")
    if meta.exists():
        assert read(meta)["lock"]==sig and read(meta)["csv"]==sha(path)
        return name,sha(meta)
    start=perf_counter()
    records=parent.select_rows(*task)
    models=[original.load(seed),load(seed)]
    for entry in ("base","coord"):
        assert state(models[0].fixed[entry].state_dict())==state(models[1].fixed[entry].state_dict())
    g,occ,d,source=parent.bind(*task,records,models[0])
    key=f"direct{seed}_"+(side if tag==300 else "small")
    raw=original.FULL/(key+"_"+str(tag)+"_"+side+".npz")
    assert sha(raw)==source["raw"]
    with np.load(raw) as z:
        ci=torch.from_numpy(z["context"][[int(r["t"])-1 for r in records],[int(r["j"]) for r in records]])
    flow,co=ops.Flow(g),g.coordinates()
    cut=parent.packet(records,d,g,flow)
    x=d["x"]
    margin=(d["Q"].abs()-flow.min+1.e-6)/flow.scale
    rows=[]
    with ops.count() as cost:
        for a,net in enumerate(models):
            theta=(6*net.head(ci).squeeze(1)).sigmoid()
            p=old.settle(d["source"],d["full"],d["raw"],theta)
            co.require_feasible(p)
            ops.check_mass(p,d["source"],d["full"],theta)
            preview=old.parent.realized_preview(flow,g,co,x,p,d)
            features=control(old.features(g,flow,d,x,p,preview,d,margin)[0],"ratio10")
            if a==0:
                parent.close(theta,d["theta"])
                parent.close(p,d["proposal"])
            for b,m in enumerate(models):
                field=f"{a}{b}"
                rate=m.fixed["step"](features).squeeze(-1).sigmoid()
                y=x+rate[:,None]*(p-x)
                move=ops.tv(y,x)
                co.require_feasible(y)
                parent.close(move,rate*ops.tv(p,x),2e-12)
                real=ops.solved(g,co,occ,y)
                slack=parent.margins(flow,real["Q"])
                worst=slack.amin(1)
                gain=1-real["dissipation"]*ops.POWER/d["power"]
                assert torch.equal(worst>=0,real["cap_feasible"])
                if not (a or b):
                    parent.close(rate,d["alpha"])
                    parent.close(y,d["next_x"],2e-12)
                    parent.close(real["Q"],d["next_Q"])
                    parent.close(gain,1-d["next_power"]/d["power"])
                for j,v in enumerate(records):
                    orig=-float(v["change"])
                    rows.append(dict(pair=v["pair"],side=side,batch=tag,seed=seed,j=v["j"],t=v["t"],
                        graph=v["graph"],occluded=v["occluded"],group=v["group"],arm=field,
                        theta=float(theta[j]),alpha=float(rate[j]),move=float(move[j]),change=float(ops.tv(y,d["next_x"])[j]),
                        margin=float(worst[j]),gain=float(gain[j]),target=float(slack[j,cut[j,0]]),
                        served=int(worst[j]>=0),half=int(parent.witness(float(worst[j]),float(gain[j]),orig))))
    assert len(rows)==cost["equilibria"]==cost["all_systems"]==4*len(records)
    with path.open("w",encoding="utf8",newline="") as fp:
        out=csv.DictWriter(fp, fieldnames=list(rows[0]),lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    save(meta,dict(lock=sig,csv=sha(path),cost=dict(cost),states=len(records),seconds=perf_counter()-start))
    print("matched",name,len(records),flush=True)
    return name,sha(meta)


if __name__=="__main__":
    torch.set_num_threads(1)
    sig=locked()
    DEST.mkdir(exist_ok=True)
    assert not (DEST/"complete.json").exists()
    with ProcessPoolExecutor(4) as pool:
        jobs=dict(pool.map(contrast,parent.TAGS))
    assert len(jobs)==12 and sum(read(DEST/(name+".json"))["states"] for name in jobs)==360
    save(DEST/"complete.json",dict(lock=sig,jobs=jobs))
    print("CROSS",sha(DEST/"complete.json"))
