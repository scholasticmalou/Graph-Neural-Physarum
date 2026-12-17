"""After the C4-A primary tables: compare *the same* first directions across continuations."""
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from .action_value import ROOT, FORK, best, better, read, save, digest, auc, bootstrap


def relative_gap(v):
    """Last axis names proposal sources. Positive sign favors source zero."""
    lo = v.min(axis=-1)
    return 100*(v[...,1]-v[...,0])/abs(lo)


def conflict(gaps):
    """Minimum regret of one common choice for two equally weighted continuations."""
    flip = (gaps[:,0]*gaps[:,1]<0) & (abs(gaps).min(1)>1e-6)
    return flip, np.where(flip,abs(gaps).min(1)/2,0.)


def raw_rows():
    for file in sorted(ROOT.glob("*.npz")):
        if file.stem=="train":
            continue
        meta = read(file.with_suffix(".json"))
        assert meta["sha"]==digest(file)
        with np.load(file) as z:
            for block in meta["blocks"]:
                name = block["block"]
                def source(seed, key):
                    # Swapping local own/other is necessary for fixed proposal identities.
                    return z[f"{name}/{seed}/1/{key}"]
                if file.stem!="valid":
                    path = FORK/("linear" if file.stem.startswith("elec") else "micro")/file.name
                    assert digest(path)==meta["fork"]
                    with np.load(path) as raw:
                        np.testing.assert_array_equal(raw[f"{name}/0/1/first"],raw[f"{name}/1/1/first"])
                # Same two proposals at the same x; hidden states may differ.
                a,b = [source(i,"A") for i in (0,1)]
                np.testing.assert_allclose(a[:,:7]+a[:,7:14],b[:,:7],atol=1e-12)
                v = []
                for i in (0,1):
                    current = best(z[f"{name}/{i}/p"][:,:1],z[f"{name}/{i}/ok"][:,:1])
                    path = source(i,"track")[[i,1-i]]
                    seen = np.minimum.accumulate(np.where(path[...,1]>0,path[...,0],np.inf),axis=2)
                    v.append(np.minimum(current[None,:,None],seen))
                paths = np.stack(v,axis=0).transpose(2,0,3,1)
                np.testing.assert_allclose(paths[:,0,0],paths[:,1,0],atol=1e-9,rtol=1e-8)
                for spec,series in zip(block["items"],paths,strict=True):
                    yield spec,series


def main():
    by_task = defaultdict(list)
    with (ROOT/"cases.csv").open() as fp:
        rows = {(r["case"],int(r["seed"])):r for r in csv.DictReader(fp) if r["t"]=="1"}
    for item,series in raw_rows():
        for s in range(2):
            row = rows[item["case"],s]
            costs = [float(row[key] or "inf") for key in ("own","swap")]
            np.testing.assert_allclose(series[s,-1,[s,1-s]],costs)
        by_task[item["task"]].append((item,series))
    summary,detail,horizon,ranking,spread = [],[],[],[],[]
    for task,pairs in sorted(by_task.items()):
        items,paths = zip(*pairs)
        v = np.stack(paths)
        common = np.isfinite(v[:,:,-1]).all((1,2))
        graph = np.array([r["graph"] for r in items])[common]
        gaps = relative_gap(v[common,:,-1])
        flip,minimum = conflict(gaps)
        # Compare exchange of the first direction with exchange of the entire continuation.
        four = v[common,:,-1]
        reference = four.min((1,2))[:,None,None]
        relative = 100*(four-reference)/abs(reference)
        move = abs(relative[:,:,0]-relative[:,:,1]).mean(1)
        driver = abs(relative[:,0]-relative[:,1]).mean(1)
        ci = bootstrap(np.stack((move,driver,driver-move),1),graph)
        spread.append(dict(task=task,common=len(move),move=move.mean(),driver=driver.mean(),
            delta_lo=ci[0,2],delta_hi=ci[1,2],mean_best_fixed=relative.mean(0).min(),
            best_direction_only=relative.min(2).mean(0).min(),
            best_continuation_only=relative.min(1).mean(0).min()))
        ci = bootstrap(np.stack((100.*flip,minimum),1),graph)
        summary.append(dict(task=task,n=len(v),common=common.sum(),graphs=len(set(graph)),
            flips=flip.sum(),over01=(minimum>.05).sum(),over1=(minimum>.5).sum(),
            graphs_flipped=len(set(graph[flip])),rate_lo=ci[0,0],rate_hi=ci[1,0],
            lower=minimum.mean(),lower_lo=ci[0,1],lower_hi=ci[1,1]))
        for j,i in enumerate(np.flatnonzero(common)):
            detail.append(dict(**items[i],v00=v[i,0,-1,0],v01=v[i,0,-1,1],
                v10=v[i,1,-1,0],v11=v[i,1,-1,1],flip=int(flip[j]),floor=minimum[j]))
        for s in range(2):
            cost = v[:,s,-1][:,[s,1-s]]
            assert cost.shape==(len(v),2)
            valid = np.isfinite(cost).all(1)
            for q in "OAHR":
                score = np.array([float(rows[r["case"],s]["prob_"+q]) for r in items])
                win = better(cost[:,1],cost[:,0])
                ranking.append(dict(task=task,seed=s,view=q,common=valid.sum(),n=len(v),
                    wins=win[valid].sum(),auc_all=auc(win,score),auc_both=auc(win[valid],score[valid])))
        for k in (1,2,3,5,10,15):
            # A common viable incumbent for both proposals is required to compare costs.
            early,late = v[:,:,k-1],v[:,:,-1]
            m = np.isfinite(early).all(2)
            early_gap = relative_gap(early[m])
            late_gap = relative_gap(late[m])
            strict = (abs(early_gap)>1e-6)&(abs(late_gap)>1e-6)
            wrong = strict & (early_gap*late_gap<0)
            horizon.append(dict(task=task,cut=k,common=m.sum(),strict=strict.sum(),flip=wrong.sum(),
                large=(wrong&(abs(late_gap)>1)).sum(),
                regret=np.mean(np.where(wrong,abs(late_gap),0.)[strict]) if strict.any() else None))
    hashes = {}
    for label,tab in (("continuation",summary),("cross",detail),("horizon",horizon),
                      ("eligible",ranking),("spread",spread)):
        file = ROOT/(label+".csv")
        save(file,tab)
        hashes[label] = digest(file)
    (ROOT/"audit.json").write_text(json.dumps(dict(main=digest(ROOT/"summary.json"),
         audit=digest(Path(__file__)),files=hashes),indent=2))


if __name__=="__main__":
    main()
