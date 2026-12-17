"""X24 attribution after the freeze: separate propagated credit from neural residual inputs."""
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from p2_feedback_transfer import (BASE, sha, read, save, ops, old, original, torch, np,
                                  slope_pair, predicted_margin)
from p2_feedback_eval import close, gate_lock

DEST = BASE/"onset"


def bind(tag,seed,arm):
    job = f"{arm}{seed}_" + ("D" if tag==300 else "small")
    key = f"{tag}_D"
    file = BASE/"release"/(job+".json")
    proof = read(BASE/"release/complete.json")
    assert sha(file)==proof["jobs"][job]
    info = read(file)["fields"][key]
    raw = BASE/f"fields/{job}_{key}.npz"
    assert sha(raw)==info["raw"]
    fields = "x Q P G power source full theta rank change proposal alpha q_s q_f weight"
    with np.load(raw) as z:
        d = {k:torch.from_numpy(z[k][0]) for k in fields.split()}
        for k in ("x","Q","power"):
            d["next_"+k] = torch.from_numpy(z[k][1])
    return d,info["history"]


@torch.no_grad()
def run(task):
    tag,seed = task
    torch.set_num_threads(1)
    graphs,ids = original.prev.get_graphs(tag)
    g = graphs["D"][0]
    co,flow = g.coordinates(),ops.Flow(g)
    a,ia = bind(tag,seed,"ref")
    b,ib = bind(tag,seed,"both")
    assert ia==ib==ids["keys"]
    for k in ("x","Q","P","G","power","source","full"):
        close(a[k],b[k],0.)
    close(a["theta"],b["theta"],1.e-10)
    x,s,f = a["x"],a["source"],a["full"]
    neg,pos = slope_pair(g,None,co.to_native(x),a["G"],x)
    dp = flow.drop(a["P"])
    records = []
    with ops.count() as calls:
        for variant,i,j in (("00",a,a),("01",a,b),("10",b,a),("11",b,b)):
            z = old.settle(s,f,i["rank"]+j["change"],b["theta"])
            co.require_feasible(z)
            ops.check_mass(z,s,f,b["theta"])
            if i is j:
                close(z,i["proposal"])
            # A shared positive fraction and a direction-only physical derivative.
            y = x+b["alpha"][:,None]*(z-x)
            move = ops.tv(y,x)
            actual = ops.solved(g,co,None,y)
            gain = 1-actual["dissipation"]*ops.POWER/a["power"]
            tangent = (torch.where(y<x,neg,pos)*(y-x)*dp.square()).sum(1)*ops.POWER/a["power"]
            margin = predicted_margin(flow,actual["Q"])
            if variant=="11":
                close(y,b["next_x"])
                close(gain,1-b["next_power"]/a["power"])
            for n,graph in enumerate(ia):
                records.append(dict(batch=tag,seed=seed,j=n,graph=graph,variant=variant,
                                    theta=b["theta"][n].item(),alpha=b["alpha"][n].item(),
                                    margin=margin[n].item(),gain=gain[n].item(),tv=move[n].item(),
                                    slope=tangent[n].item(),
                                    old_gain=(1-a["next_power"][n]/a["power"][n]).item(),
                                    weight_tv=ops.tv(a["weight"],b["weight"])[n].item(),
                                    changed=ops.tv(z,b["proposal"])[n].item()))
    assert len(records)==calls["equilibria"]==calls["all_systems"]
    return records


if __name__=="__main__":
    torch.set_num_threads(1)
    index=BASE/"release/complete.json"
    assert sha(index)=="e5c3f751c0728def151fb202be5aed94f8ebebf6820bc17995afec5155a6f372"
    assert read(index)["lock"]==gate_lock()
    tasks = [(t,i) for t in original.prev.TAGS for i in (0,1)]
    with ProcessPoolExecutor(5) as pool:
        rows = sum(pool.map(run,tasks),[])
    assert len(rows)==896
    DEST.mkdir(exist_ok=False)
    path = DEST/"onset.csv"
    with path.open("x",newline="") as fp:
        w = csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    save(DEST/"complete.json",dict(parent=sha(index),csv=sha(path),script=sha(Path(__file__)),
                                   equilibria=len(rows),setup_equilibria=0))
    for arm in ("00","01","10","11"):
        data = [v for v in rows if v["variant"]==arm]
        print(arm,"desc",sum(v["slope"]<0 for v in data),"win",sum(v["gain"]>1.e-8 and v["margin"]>=0 for v in data),
              "bad",sum(v["margin"]<0 for v in data),"weight",np.mean([v["weight_tv"] for v in data]))
