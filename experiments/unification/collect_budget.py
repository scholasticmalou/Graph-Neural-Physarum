"""Match the U11 reference runs to signed local U2/U3/U8/U10 physical archives."""
from functools import lru_cache
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import pandas as pd
from budget_delivery import select, validate_selector

ARCHIVE = Path(__file__).resolve().parents[2]/"archive"
U2,U3,U8,U10,U11 = [ARCHIVE/f"genfp_{k}_20261216" for k in
                     ("execution","common","function","fields","budget")]
OUT = U11/"report"
ARMS = ("parent","separate","shared","signed")
CUTS = (1,3,5,7,10,15)


@lru_cache(None)
def digest(path):
    return sha256(path.read_bytes()).hexdigest()


@lru_cache(None)
def read(path):
    return json.loads(path.read_bytes())


def packet(dr, key, table="complete.json", index="files"):
    p = dr/(key+".json")
    h = read(dr/table)[index][key]
    assert h == digest(p), p
    meta = read(p)
    q = p.with_suffix(".npz")
    assert digest(q) == meta.get("data",meta.get("raw")), q
    return meta, np.load(q)


def neural(kind,name,b,arm,seed,ds):
    old = arm == "parent"
    if kind == "paired":
        key = ("parent" if old else arm+"/early")+str(seed)+name[6:]
        info, a = (packet(U8/"paired", key, "seal.json", "logs") if old else packet(U10/"paired",key))
        with a:
            x = a["x"][int(b)]
            ok = a["violation"][int(b)] <= 1.e-6
            j = -a["gain"][int(b)]
            p = a["power"][int(b),0]
            u = a["potential"][int(b),0]
        bill = [info[k] / info["n"] for k in ("loaded","forward","transpose","reference")] + [0]
    elif kind == "micro":
        key = f"local{seed}_"+name[6:]
        info, a = (packet(U2/"eval",key,"complete.json","jobs") if old else packet(U10/"micro",key))
        z = b+"/" if old else b+"/"+arm+"/"
        with a:
            x = a[z+"x"]
            ok = a[z+"ok"] if old else a[z+"m"] >= 0
            j = a[z+("power" if old else "p")]
        if old:
            stats = info["groups"][b]["ledger"]
            r = stats["response"]
            bill = [stats["ledger"]["equilibria"], r["forward"], r["transpose"], stats.get("extra_rhs",0), 0]
        else:
            stats = info["ledger"][b][arm]
            bill = [stats["physical"]["equilibria"], *stats["responses"], 0]
        bill = np.array(bill) / len(ds["keys"])
    else:
        info,a = packet(U3/"output",name,"sealed.json") if old else packet(U10/"transfer",name)
        tag = ("local" if old else arm)+str(seed)
        z = tag+"/"
        with a:
            x = a[z+"x"]
            j = a[z+"j"]
            ok = a[z+("margin" if old else "m")] >= 0
        row = info["ledger"][tag]
        phys = row["solve" if old else "physical"]
        res = [row["response"][k] for k in ("forward","transpose","reference")] if old else row["responses"]
        bill = np.array([phys["loaded"], *res, phys.get("ref_full",0)])/len(ds["keys"])
    if arm == "shared":
        assert ds[f"equal{seed}"]["reference"] == info.get("data",info.get("raw"))
    np.testing.assert_array_equal(bill[:3], [16,60,30])
    assert bill[4] == ds["steps"]-15
    return x,j,ok,np.array(bill), (p,u) if kind == "paired" else None


def meta(name,kind,b,ds):
    n = ds["n"]
    count = len(ds["keys"])
    base = dict(graph=list(map(str,ds["keys"])),n=n,case=[f"{name}/{b}/{i}" for i in range(count)],
                packet=name,block=b,slot=np.arange(count),label=ds["label"])
    if kind == "paired":
        family = np.repeat(["power","source","mix25","mix50","mix75"],8)
        base.update(label=name[-1],cluster=str(n),family=family, pair=[f"{name}/{b}/{i%8}" for i in range(count)])
    elif kind == "micro":
        side = "M" if b.startswith("M_") else b.split("_")[-1]
        cohort = b[2:-3] if side=="M" else b.rsplit("_",1)[0]
        base.update(label=b,cluster=cohort,family=side,pair=[f"{cohort}/{i}" for i in range(count)])
    else:
        side = ("water_eq" if ds["label"]=="head100" else "water_mix") if kind=="water" else kind
        base.update(cluster=str(n),family=side,pair=base["case"])
    return pd.DataFrame(base)


def cost(raw,pu):
    # A common additive cost coordinate: log power, temperature in K, or native mixed score.
    if pu is None:
        return raw.copy()
    v = raw.copy()
    v[..., :8] += np.log(pu[0][:8])
    v[..., 8:16] = pu[1][8:16] + 10*v[..., 8:16]
    return v


def paths(base, arm, seed, j, ok, take, pu, kind):
    c = cost(j,pu) if kind == "paired" else j if kind == "heat" else np.log(j)
    last, best, first, losses = select(j,ok,take)
    assert np.isfinite(c).all()
    # Independent prefix oracle only checks the causal accumulator, never defines the policy.
    b = np.arange(len(base))
    cuts = CUTS + ((30,) if len(c) == 31 else ())
    tables = []
    for t in cuts:
        li, bi = last[t], best[t]
        valid = bi >= 0
        low = np.where(ok[:t+1],j[:t+1],np.inf)
        np.testing.assert_array_equal(bi, np.where(valid,low.argmin(axis=0),-1))
        if arm == "BT":
            np.testing.assert_array_equal(valid,ok[li,b])
            np.testing.assert_array_equal(j[li[valid],b[valid]],j[bi[valid],b[valid]])
        tables.append(pd.DataFrame(dict(seed=seed,arm=arm,t=t,first=first[t],lost=losses[t],held=(first[t]>=0)&(losses[t]==0),
              i0=ok[0],j0=c[0],last_at=li,last_ok=ok[li,b],last=c[li,b],best_at=bi,best_ok=valid,
              best=np.where(valid,c[bi,b],np.nan),first_cost=np.where(first[t]>=0,c[first[t],b],np.nan),
              rejected=t+1-take[:t+1].sum(0) if take is not None else 0)))
    return pd.concat([pd.concat([base,d],axis=1) for d in tables], ignore_index=True)


def block(name, info, b, ds, a):
    kind = info["family"]
    base = meta(name,kind,b,ds)
    p = b+"/"
    x0, j0, ok0 = [a[p+"MD/"+k][0] for k in ("x","j","ok")]
    scores, checks, ledger = [],[],[]
    for seed in (0,1):
        for arm in ARMS:
            x,j,ok,bill,pu = neural(kind,name,b,arm,seed,ds)
            assert not x[...,x0.shape[-1]:].any()
            np.testing.assert_allclose(x[0,:,:x0.shape[-1]],x0,rtol=0.,atol=1.e-11)
            np.testing.assert_allclose(j[0],j0,atol=1.e-10,rtol=1.e-8)
            np.testing.assert_array_equal(ok[0],ok0)
            scores.append(paths(base,arm,seed,j,ok,None,pu,kind))
            ledger.append([name,b,arm,seed,len(base),*bill,0])
        for arm in ("MD","BT")+(("Unit",) if kind=="micro" else ()):
            h = p+arm+"/"
            j,ok = a[h+"j"],a[h+"ok"]
            take = a[h+"take"] if arm != "Unit" else None
            scores.append(paths(base,arm,seed,j,ok,take,pu,kind))
            if seed == 0:
                assert ds[arm]["loaded"] == j.size
                ledger.append([name,b,arm,-1,len(base),len(j),0,0,0,0,ds[arm]["grad"]/len(base)])
        h = p+"equal"+str(seed)+"/"
        u = base.assign(seed=seed)
        u["ok0"] = ok0
        for k in ("mass","a_tv","b_tv","a_ok","b_ok","a_debt","b_debt"):
            u[k] = a[h+k]
        for col, values in (("j0",j0), ("a",a[h+"a_j"]), ("b",a[h+"b_j"])):
            u[col] = cost(values,pu) if kind == "paired" else values if kind == "heat" else np.log(values)
        checks.append(u)
    return pd.concat(scores),pd.concat(checks),ledger


def main():
    validate_selector()
    OUT.mkdir(exist_ok=True)
    gate = read(U11/"gate.json")
    for k,h in gate["seal"]["input"].items():
        assert digest(U10/k/"complete.json")==h
    assert digest(U11/"raw/complete.json")=="afa1269ae7ba9c93fb725f73715ea4f1457b0ffb56da47608bef40cd78507b2e"
    doc = read(U11/"raw/complete.json")
    assert digest(U11/"gate.json")==doc["code"]["gate"] and len(doc["files"])==216
    for k,h in (gate["seal"]["src"]|{"budget_eval.py":doc["code"]["script"]}).items():
        src = Path(__file__).with_name(k) if k.endswith(".py") else Path(__file__).parents[1]/"protocols"/k
        assert digest(src)==digest(U11/k)==h
    rows, diag, ledger = [],[],[]
    for name in sorted(doc["files"]):
        info, data = packet(U11/"raw",name)
        assert info["code"]==doc["code"]
        with data:
            for b,ds in info["blocks"].items():
                r,s,v = block(name, info, b, ds, data)
                rows.append(r)
                diag.append(s)
                ledger.extend(v)
    tab = pd.concat(rows,ignore_index=True)
    assert not tab.duplicated(["arm","case","seed","t"]).any()
    for k in ("last","best"):
        tol = tab.family.map({"heat":1.e-6,"source":1.e-7}).fillna(1.e-8)
        tab[k+"_win"] = tab[k+"_ok"] & ((tab.j0-tab[k])>tol)
    print(tab[(tab.t==15)&(tab.arm=="shared")].groupby("family").agg(
        count=("case","size"), graphs=("graph","nunique"),initial=("i0","sum"),last=("last_win","sum"),
        delivered=("last_ok","sum"), held=("held","sum"),best=("best_win","sum")))
    tab.to_csv(OUT/"paths.csv.gz",index=False)
    pd.concat(diag).to_csv(OUT/"directions.csv",index=False)
    pd.DataFrame(ledger,columns="packet block arm seed number solves forward transpose references empty gradients".split()
                 ).to_csv(OUT/"ledger.csv",index=False)
    print(len(tab), len(ledger))


if __name__ == "__main__":
    main()
