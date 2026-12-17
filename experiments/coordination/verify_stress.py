"""Recompute the archived C4-R outcomes; no model calls or scenario changes."""
import csv
import json
from pathlib import Path
import numpy as np

from .decision_audit import C, TARGET, GAMMA
from .measured_large import collect, depth, PROTOCOL as LARGE
from .measured_stress import ROOT, PROTOCOL, blocks, gains, feasible
from .prepare_c3 import digest
from .report_c3 import save
from .verify_delayed import earliest_lock

TOL = 1.e-8
BASE = Path("archive/genfp_c3_dist_20261217")


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def inspect(folder):
    record = read(folder/"done.json")
    for f, sha in record["files"].items():
        assert digest(folder/f)==sha, f
    return record


def physical(h, power):
    diag = h.diagonal(axis1=1,axis2=2)
    cross = h.copy()
    j = np.arange(h.shape[1])
    cross[:,j,j] = 0.
    signal = diag[:,None]*power
    others = np.einsum("bij,btj->bti",cross,power)
    return np.log1p(signal/(1+others))/np.log(2)


def obstruction(h):
    c = h.shape[1]//2
    u = GAMMA/h.diagonal(axis1=1,axis2=2)[:,:c]
    f = u[...,None]*h[:,:c,:c]
    f[:,np.arange(c),np.arange(c)] = 0.
    # p_i >= u_i + f_ij*p_j. Test 1- and 2-row contradictions, independently of labels.
    prod = f*f.transpose(0,2,1)
    alone = (u>1+1e-9).any(1)
    pair = (prod>=1+1e-9).any((1,2))
    pair_box = (u[:,:,None] + f*u[:,None] + prod>1+1e-9).any((1,2))
    return alone, pair, pair_box & ~alone


def opportunity(source, reuse, h, valid, ys, detail):
    c = h.shape[1]//2
    steps = depth(h,c)
    alone, pair, pair_box = obstruction(h)
    assert not ((alone|pair|pair_box)&valid).any()
    assert not ((steps<16)&~valid).any()
    for draw in range(len(h)):
        d = steps[draw]
        group = "no_solution" if not valid[draw] else (
            "initial" if d==0 else "one" if d==1 else "multi" if d<16 else "late")
        row = dict(source=source,reuse=reuse,draw=draw,depth=d,group=group,
                   alone=int(alone[draw]),pair=int(pair[draw]),pair_box=int(pair_box[draw]))
        for arm, result in ys.items():
            row[arm] = int(result[draw])
            assert not result[draw] or (valid[draw] and d<=15)
        detail.append(row)


def summary(detail):
    out = []
    for source, reuse in sorted({(s["source"],s["reuse"]) for s in detail}):
        panel = [s for s in detail if (s["source"],s["reuse"])==(source,reuse)]
        for g in ("initial","one","multi","late","no_solution"):
            block = [r for r in panel if r["group"]==g]
            record = dict(source=source,reuse=reuse,group=g,n=len(block))
            for key in ("on_0","on_1","off_0","off_1","alone","pair","pair_box"):
                record[key] = sum(r[key] for r in block)
            out.append(record)
    return out


def wireless(src, folder, detail):
    sample, meta = collect() if src=="large" else blocks(src)
    signed = read(folder/"done.json")["meta"]
    assert meta == (signed if src=="large" else signed[src])
    outcomes = rows(folder/"cases.csv")
    pairs = rows(folder/"pairs.csv")
    total = 0
    for reuse in (1,2):
        with np.load(folder/f"{src}_{reuse}.npz") as a:
            for key,value in sample.items():
                np.testing.assert_array_equal(a[key],value)
            h = gains(a["raw"],a["columns"],reuse)
            np.testing.assert_allclose(h,a["h"],rtol=1.e-12,atol=0.)
            h = a["h"]
            c = h.shape[-1]//2
            valid = feasible(h,c)
            np.testing.assert_array_equal(valid,a["possible"])
            subset = [r for r in outcomes if r["source"]==src and int(r["reuse"])==reuse]
            assert len(subset)==9*len(h)
            ys = {}
            for arm, seed in sorted({(r["arm"],r["seed"]) for r in subset}):
                chosen = [r for r in subset if r["arm"]==arm and r["seed"]==seed]
                np.testing.assert_array_equal([int(r["draw"]) for r in chosen],np.arange(len(h)))
                key = arm+"_"+seed
                p = a[key]
                assert p.shape == (len(h),16,2*c)
                assert (p[:,0]==1.).all() and (p>=-1e-10).all() and (np.diff(p,axis=1)<=1e-12).all()
                assert abs(np.diff(p,axis=1)).sum(-1).max()<=10+TOL
                rate = physical(h,p)
                loss = np.maximum(TARGET-rate[:,:,:c],0.)
                good = loss<=TOL
                assert not (good[:,:-1]&~good[:,1:]).any()
                ok = good.all(-1)
                ys[key] = ok[:,-1]
                for field, value in dict(last=ok[:,-1],held=ok.all(1),initial=ok[:,0],able=valid&~ok[:,0]).items():
                    np.testing.assert_array_equal([r[field]=="True" for r in chosen],value)
                for field, value in dict(rate=rate[:,-1].mean(1), loss=loss[:,-1].mean(1),
                                         first=np.where(ok.any(1),ok.argmax(1),16)).items():
                    np.testing.assert_allclose([float(r[field]) for r in chosen],value,atol=1.e-10,rtol=0)
                total += len(p)
            opportunity(src,reuse,h,valid,ys,detail)
            e = a["equal"]
            np.testing.assert_allclose(abs(e[0]-1).sum(1),abs(e[1]-1).sum(1),atol=1.e-12)
            rates = physical(h,e.transpose(1,0,2))
            pair = [r for r in pairs if r["source"]==src and int(r["reuse"])==reuse]
            assert len(pair)==len(h)
            for j in (0,1):
                np.testing.assert_allclose(rates[:,j].mean(-1),[float(r[f"rate{j}"]) for r in pair],
                                           atol=1e-10,rtol=0)
    return total


def transport(folder):
    record = inspect(folder)
    assert digest(Path(__file__).with_name("transfer_stress.py"))==record["script"]
    assert digest(Path("archive/genfp_service_stress_20261216/source/intake.json"))==record["inputs"]
    scores = rows(folder/"transport.csv")
    assert len(scores)==896
    audit = []
    for row in rows(folder/"pairs.csv"):
        name, load = row["case"], row["label"]
        with np.load(folder/f"{name}_{load}.npz") as a:
            old = Path(f"archive/genfp_service_stress_20261216/{row['kind']}_stress/{name}.npz")
            for method in ("shared0","shared1","MD","BT"):
                sub = [r for r in scores if r["case"]==name and r["label"]==load
                       and r["method"]==method and r["cut"]=="full"]
                assert len(sub)==2
                x,ok,cost,accepted = [a[method+"/"+key] for key in ("x","ok","cost","accepted")]
                np.testing.assert_allclose(x.sum(-1),1.,atol=1e-8,rtol=0)
                assert x.min()>=-1e-8
                ix = np.flatnonzero(accepted[:,0])
                success = ix[ok[ix,0]]
                for obs in sub:
                    step = int(obs["at"]) if obs["at"] else -1
                    if obs["selection"]=="last":
                        assert step==ix[-1]
                    elif len(success):
                        assert ok[step,0]
                        np.testing.assert_allclose(cost[step,0],cost[success,0].min(),rtol=1e-8)
                    else:
                        assert step==-1
                    if step>=0:
                        assert bool(ok[step,0])==(obs["ok"]=="True")
                        np.testing.assert_allclose(cost[step,0],float(obs["cost"]),rtol=1e-10)
                if load=="1.0":
                    with np.load(old) as ref:
                        np.testing.assert_allclose(x,ref["static/"+method+"/x"],atol=1e-8,rtol=1e-8)
                audit.append(dict(case=name,load=load,method=method,n=len(x),last=int(ok[ix[-1],0]),
                                  best=int(len(success)>0),held=int(bool(len(success)) and
                                  ok[ix[ix>=success[0]],0].all()),gap=a[method+"/gap"][ix[-1],0],
                                  cost=cost[ix[-1],0]))
            initial = a["shared0/x"][0]
            amounts = abs(a["matched"]-initial).sum(-1)
            np.testing.assert_allclose(amounts[0],amounts[1],atol=1e-12)
    assert len(audit)==64
    save(ROOT/"transport_verified.csv",audit)
    return len(audit)


def check_witnesses():
    panel = ROOT/"large/large_2.npz"
    rows69 = []
    with np.load(panel) as data:
        h = data["h"][69:70]
        cross = h[0].copy()
        np.fill_diagonal(cross,0)
        for name in ("full","on_0","on_1"):
            pin = read(ROOT/f"witness69_{name}.json")
            assert pin["script"]==digest(Path(__file__).with_name("reach_certificate.py"))
            assert pin["panel"]==digest(panel)
            path = ROOT/f"witness69_{name}.npy"
            p = np.load(path)
            assert p.shape==(16,100) and (p[0]==1.).all() and p.min()>=0.
            assert np.diff(p,axis=0).max()<=0.
            v = abs(np.diff(p,axis=0)).sum(1)
            assert v.max()<=10.+1.e-10
            floor = GAMMA*(1+np.einsum("ij,tj->ti",cross,p[:-1]))/h[0].diagonal()
            assert (np.minimum(p[:-1,:C],floor[:,:C])-p[1:,:C]).max()<=1.e-10
            verified = physical(h,p[None])[0,:,:C]
            assert verified[-1].min()>=TARGET
            assert not ((verified[:-1]>=TARGET-TOL)&(verified[1:]<TARGET-TOL)).any()
            record = dict(name=name,sha=digest(path),min_rate=verified[-1].min(),
                          max_motion=v.max(),first5_error="",model_lock="",model_rate="")
            if name!="full":
                model = data[name][69:70]
                err = abs(v[:5]-abs(np.diff(model[0,:6],axis=0)).sum(1)).max()
                assert err<TOL
                record.update(first5_error=err,model_lock=earliest_lock(h,model)[0],
                              model_rate=physical(h,model)[0,-1,:C].min())
            rows69.append(record)
    save(ROOT/"certificates.csv",rows69)
    return len(rows69)


def main(parent):
    info, records = {}, []
    for folder in ("wireless","large"):
        inspect(ROOT/folder)
    lock = read(ROOT/"wireless/lock.json")
    assert digest(PROTOCOL)==lock["protocol"] and digest(parent/"held/lock.json")==lock["parents"]
    assert digest(LARGE)==read(ROOT/"large/lock.json")["protocol"]
    assert digest(Path(__file__).with_name("measured_stress.py")) == lock["runner"]
    assert digest(Path(__file__).with_name("measured_large.py")) == read(ROOT/"large/lock.json")["script"]
    for seed,key in lock["weights"].items():
        assert digest(parent/f"distributed/credit_{seed}/last.pt")==key
    for name in ("uji","indoor","large"):
        info[name] = wireless(name, ROOT/("large" if name=="large" else "wireless"),records)
    info["transport"] = transport(ROOT/"transport")
    info["certificates"] = check_witnesses()
    with np.load(parent/"held/draws.npz") as a:
        h = a["h"]
        ind = a["stage"]==0
        ys = {}
        for seed in (0,1):
            for label,mode in (("relay","on"),("credit","off")):
                with np.load(parent/f"held/fresh/{label}_{seed}.npz") as refs:
                    ys[f"{mode}_{seed}"] = (physical(h,refs["power"][ind,-1:])[:,0,:C]
                                             >=TARGET-TOL).all(1)
        opportunity("synthetic",1,h,a["feasible"],ys,records)
    save(ROOT/"depth.csv", summary(records))
    keys = ("source","reuse","draw","depth","group","alone","pair","pair_box","on_0","on_1","off_0","off_1")
    save(ROOT/"depth_samples.csv", [{k:r[k] for k in keys} for r in records])
    info["script"] = digest(Path(__file__))
    (ROOT/"verified.json").write_text(json.dumps(info,indent=2))
    print(info)


if __name__=="__main__":
    main(BASE)
