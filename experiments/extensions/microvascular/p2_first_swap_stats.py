"""X10: verify original controls, measure all outcomes, resample parent graphs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
TREE = HERE.parents[2]
BASE = TREE / "archive/micro_first_swap_20261215"
PREV = TREE / "archive/micro_feedback_20261215"
STEM = "GENFP_MICRO_FIRST_SWAP_2026-12-15"
X9 = "GENFP_MICRO_COORDINATION_2026-12-15"
SYN = ("id_24", "ood_42")
PANELS = ("D", "N", "event")
HORIZON = 15


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def get_hist():
    path = PREV / "report" / (X9 + "_PATHS.csv")
    assert sha(path) == "332fce0700f67a297e8c046aa23dab96ecea60d82213c051412595156debcd3c"
    with path.open(encoding="utf8", newline="") as f:
        return {(r["arm"], r["split"], int(r["seed"]), int(r["index"]), r["side"]):r
                for r in csv.DictReader(f) if r["arm"] in ("err_sq", "old_sq", "rq")}


def terms(m, power):
    # Direct sum for each suffix, independent of training code's reverse cumsum.
    u = m[1:] / .02 - 1.
    g = .5 + .5 * np.tanh(u / 2)
    f = np.array([1 - (1 - g[j + 1:]).sum() / HORIZON for j in range(HORIZON)])
    debit = .02 * np.logaddexp(0., -u)
    credit = g / (1 + power[1:] / power[0])
    return debit + 1 - credit * f, debit, credit, f


def collect():
    doc = read(BASE / "sealed.json")
    assert doc["stamp"]["runner"] == sha(HERE / "p2_first_swap.py")
    assert doc["stamp"]["spec"] == sha(TREE / "experiments/protocols" / (STEM + ".md"))
    assert doc["stamp"]["source"] == sha(PREV / "release/finished.json")
    hist = get_hist()
    steps, traces, audit = [], {}, []
    for key, digest in doc["jobs"].items():
        seed = int(key[-1])
        src = BASE / key
        assert digest == sha(src / "manifest.json")
        meta = read(src / "manifest.json")
        assert meta["stamp"] == doc["stamp"] and meta["compact"] == sha(src / "series.npz")
        ref = PREV / "release" / ("eval_" + key + ".json")
        assert meta["source"] == sha(ref)
        assert read(ref)["compact"] == sha(ref.with_suffix(".npz"))
        with np.load(ref.with_suffix(".npz")) as prev, np.load(src / "series.npz") as packet:
            for name, rec in meta["raw"].items():
                raw = src / (name + ".npz")
                assert sha(raw) == rec["hash"]
                side, part, arm = rec["side"], rec["part"], name.split("_")[0]
                group = side if part in SYN else "event"
                assert rec["swap"] == (arm == "oe") and rec["writes"] == 15
                assert rec["equal"] == 28 and rec["ledger"]["adjoints"] == 0
                n = len(rec["keys"])
                assert rec["ledger"]["all_systems"] == 16*n
                audit.append(dict(key=key, panel=name, n=n, systems=n*16, seconds=rec["seconds"],
                                  residual=rec["residual"], initial_slot=rec["start_slots"],
                                  fixes=len(rec["fixes"]), sha=rec["hash"]))
                get = lambda k:packet[name + "/" + k]
                x, q, lo, target = map(get, ("x", "Q", "qmin", "tgt"))
                margin = np.where(target, (np.abs(q) - lo + 1.e-6) / np.maximum(.1, lo), np.inf).min(2)
                gap = np.maximum(0., np.where(target, lo - np.abs(q), 0.)).max(2)
                power, good, theta, loss = map(get, ("power", "ok", "theta", "loss"))
                np.testing.assert_array_equal(gap <= 1.e-6, good)
                np.testing.assert_allclose(margin, get("margin"), atol=1.e-13, rtol=0)
                np.testing.assert_allclose(x.sum(2), 1., rtol=0, atol=3.e-12)
                assert good.shape == (16, n) and np.all(good[0] == (group != "event"))
                assert np.isfinite(power).all() and power.min() > 0 and not get("error")[0].any()
                with np.load(raw) as full:
                    for field in ("Q", "x", "power", "theta", "margin", "ok", "loss"):
                        np.testing.assert_array_equal(full[field], get(field))
                verify = lambda field:prev[rec["ref"] + "/" + field]
                for k, field in [("power", "power_t"), ("margin", "margin"), ("ok", "ok"), ("theta", "theta")]:
                    end = (1 if k == "theta" else 2) if rec["swap"] else 16
                    np.testing.assert_array_equal(get(k)[:end], verify(field)[:end])
                np.testing.assert_array_equal(x[1] - x[0], verify("initial"))
                weight_err = (np.abs(get("error")) * get("weight")).sum(2)
                for j, graph in enumerate(rec["keys"]):
                    label = (part, seed, j, side)
                    control = hist[("err_sq", *label)]
                    baseline = hist[("rq", *label)]
                    assert graph == control["graph"] == baseline["graph"]
                    p, ok, y, m = power[:, j], good[:, j], x[:, j], margin[:, j]
                    norm = p / p[0]
                    wins = ok & (norm < 1. - 1.e-8)
                    score, debit, credit, disc = terms(m, p)
                    assert abs(loss[j] - score.mean()) < 1.e-10
                    tv = .5 * np.abs(np.diff(y, axis=0)).sum(1)
                    ever = ok.any()
                    first = ok.argmax() if ever else 16
                    stay = np.flatnonzero(~ok)[-1] + 1 if not ok.all() else 0
                    held = ever and first == stay
                    if arm == "e":
                        assert control["states"] == "".join(map(str, ok.astype(int)))
                        assert int(held) == int(control["held"]) and float(control["power"]) == p[-1]
                    row = dict(arm=arm, panel=group, split=part, seed=seed, index=j, graph=graph)
                    for t in range(16):
                        steps.append(dict(**row, t=t, good=int(ok[t]), power=p[t], relative=norm[t],
                             win=int(wins[t]), gap=gap[t,j], margin=m[t], theta=theta[t-1,j] if t else "",
                             move=tv[t-1] if t else 0., prior_error=weight_err[t-1,j] if t else "",
                             shaped=score[t-1] if t else ""))
                    traces[arm, label] = dict(key=row, first=first, stable=stay, ever=int(ever),
                              held=int(held), ok=ok, wins=wins, p=p, rel=norm, m=m, x=y, area=gap[1:,j].sum(),
                              moves=tv.sum(), net=.5*np.abs(y[-1]-y[0]).sum(), theta=theta[:,j],
                              score=score, debit=debit, credit=credit, disc=disc,
                              rq=int(baseline["ok"]), rqpower=float(baseline["power"]))
    assert len(traces) == 636 and len(audit) == 24 and sum(r["systems"] for r in audit) == 10176
    return traces, steps, audit


def contrast(traces):
    rows, combined = [], []
    for arm,k in traces:
        if arm != "e":
            continue
        a,b = traces["e",k], traces["oe",k]
        d = dict(a["key"])
        d.pop("arm")
        d["subset"] = ("miss" if not a["wins"][1] else "win") if d["panel"]=="D" else "other"
        assert a["p"][0] == b["p"][0] and a["m"][0] == b["m"][0]
        for name,r in (("e",a),("oe",b)):
            for field in ("first","stable","ever","held","area","moves","net"):
                d[name+"_"+field] = r[field]
            for t in (1,5,10,15):
                d[name+"_ok"+str(t)] = int(r["ok"][t])
                d[name+"_win"+str(t)] = int(r["wins"][t])
                d[name+"_margin"+str(t)] = r["m"][t]
            d[name+"_power"] = r["p"][-1]
            d[name+"_theta1"] = r["theta"][0]
            d[name+"_theta2"] = r["theta"][1]
            d[name+"_J"] = r["score"].mean()
            d[name+"_rel"] = r["rel"][1:].mean()
            d[name+"_after5"] = int(r["ok"][5:].all())
            d[name+"_failed_steps"] = int((~r["ok"][1:]).sum())
        # Difference in T times J. First use the E discount, then change only this discount.
        direct = b["debit"][0] - a["debit"][0] + (a["credit"][0]-b["credit"][0])*a["disc"][0]
        discount = b["credit"][0]*(a["disc"][0]-b["disc"][0])
        later = (b["score"][1:]-a["score"][1:]).sum()
        assert abs(direct+discount+later-15*(d["oe_J"]-d["e_J"])) < 1.e-11
        diff = 100*(b["rel"]-a["rel"])
        d.update(rq=a["rq"],rqpower=a["rqpower"], direct=direct, discount=discount, later=later,
                 dJ=d["oe_J"]-d["e_J"], first_pp=diff[1], tail_pp=diff[2:].mean(),
                 whole_pp=diff[1:].mean(), end_pp=diff[-1],
                 d1=.5*np.abs(a["x"][1]-b["x"][1]).sum(),
                 d15=.5*np.abs(a["x"][-1]-b["x"][-1]).sum())
        for metric in ("area","first","stable","held","ever","ok15","moves","failed_steps"):
            d["diff_"+metric] = d["oe_"+metric]-d["e_"+metric]
        rows.append(d)
        if d["panel"] != "D":
            continue
        c = {i:d[i] for i in ("graph","seed","split","index","subset")}
        for name in ("e","oe"):
            r,s = traces[name,k],traces[name,(*k[:3],"N")]
            assert r["key"]["graph"] == s["key"]["graph"]
            for t in (1,5,10,15):
                c[name+"_win"+str(t)] = int(r["wins"][t] and s["wins"][t])
            c[name+"_held"] = int(r["held"] and s["held"])
            c[name+"_ok15"] = int(r["ok"][-1] and s["ok"][-1])
        for metric in ("win1","win5","win10","win15","held","ok15"):
            c["diff_"+metric] = c["oe_"+metric]-c["e_"+metric]
        combined.append(c)
    assert len(combined)==80 and sum(r["subset"]=="miss" for r in combined)==37
    return rows,combined


def summarize(rows, combined):
    graphs = sorted({r["graph"] for r in combined})
    assert len(graphs)==40
    w = np.random.default_rng(1214).multinomial(40,[1/40]*40,size=5000)
    w = np.vstack([np.ones(40),w])
    def boot(group, values):
        a = np.zeros((40, 2))
        for r,v in zip(group,values,strict=True):
            a[graphs.index(r["graph"])] += (v,1)
        batch = w@a
        return np.divide(batch[:,0],batch[:,1],out=np.full(len(batch),np.nan),where=batch[:,1]!=0)
    def stats(x):
        lo,hi = np.nanquantile(x[1:],[.025,.975])
        return dict(value=x[0],lo=lo,hi=hi)
    boxes, diffs, power = [], [], []
    for panel in ("pair", *PANELS):
        allrows = combined if panel=="pair" else [r for r in rows if r["panel"]==panel]
        groups = {"all":allrows}
        for seed in (0,1):
            groups["seed"+str(seed)] = [r for r in allrows if r["seed"]==seed]
        for sub in ("id","ood"):
            groups[sub] = [r for r in allrows if sub+"_" in r["split"]]
        if panel in ("pair","D"):
            for sub in ("miss","win"):
                groups[sub] = [r for r in allrows if r["subset"]==sub]
        for sub, group in groups.items():
            header = dict(panel=panel,group=sub,n=len(group))
            cat = ("held","ok15","win1","win5","win10","win15") if panel=="pair" else (
                   "held","ok15","win1","win5","win10","win15","ever","ok1","ok5","ok10")
            if panel == "event":
                cat = tuple(i for i in cat if "win" not in i)
            for metric in cat:
                left = np.array([r["e_"+metric] for r in group])
                right = np.array([r["oe_"+metric] for r in group])
                boxes.append(dict(**header,metric=metric,e=int(left.sum()),oe=int(right.sum()),
                         gain=int((right>left).sum()),lost=int((right<left).sum()),
                         **stats(boot(group,100*(right-left)))))
            if panel=="pair":
                continue
            measures=["first_pp","tail_pp","whole_pp","end_pp","dJ","direct","discount","later",
                      "diff_area","diff_moves","diff_failed_steps","diff_stable","diff_first","d1","d15"]
            for metric in measures:
                x = np.array([r[metric] for r in group])
                diffs.append(dict(**header,metric=metric,negative=int((x < -1.e-12).sum()),
                             positive=int((x>1.e-12).sum()),median=np.median(x),**stats(boot(group,x))))
    for name,ref in (("oe","e"),("e","rq"),("oe","rq")):
        means = []
        for panel in PANELS:
            subset = [r for r in rows if r["panel"]==panel and r[name+"_ok15"] and
                      r["rq" if ref=="rq" else ref+"_ok15"]]
            log = [np.log(r[name+"_power"]/r["rqpower" if ref=="rq" else ref+"_power"]) for r in subset]
            means.append(boot(subset,log))
            power.append(dict(arm=name,ref=ref,panel=panel,n=len(subset),**stats(100*np.expm1(means[-1]))))
        power.append(dict(arm=name,ref=ref,panel="equal_weight",n="",
                          **stats(100*np.expm1(np.mean(means,axis=0)))))
    return boxes,diffs,power


def main(dest):
    data,steps,ledger = collect()
    rows,pairs = contrast(data)
    counts,effects,power = summarize(rows,pairs)
    assert abs(power[7]["value"] - (-3.69118294646737)) < 1.e-10
    for arm in ("e","oe"):
        key = arm+"_win15"
        inter = len({r["graph"] for r in pairs if r[key] and r["seed"]==0}
                    & {r["graph"] for r in pairs if r[key] and r["seed"]==1})
        print(arm, "T15 intersection:", inter)
        print("joint delivery after T5:", sum(r["e_ok5"] and r["oe_ok5"] for r in rows if r["panel"]=="event"),
              "stays", sum(r["e_ok5"] and r["oe_ok5"] and r[arm+"_after5"] for r in rows if r["panel"]=="event"))
    assert sha(BASE / "sealed.json") == "ccd79ce3c145b9db629277b8b06632e9c53079a81a53dd0533ad1b0d1d6ad7ed"
    path = Path(dest)
    path.mkdir(parents=True,exist_ok=False)
    receipts = {}
    for tag,records in (("STEPS",steps),("CASES",rows),("PAIRS",pairs),("BINARY",counts),
                        ("DELTA",effects),("POWER",power),("LEDGER",ledger)):
        target = path/(STEM+"_"+tag+".csv")
        with target.open("x",encoding="utf8",newline="") as fp:
            out = csv.DictWriter(fp,fieldnames=records[0].keys())
            out.writeheader()
            out.writerows(records)
        receipts[target.name] = sha(target)
    audit = dict(source=sha(BASE/"sealed.json"), stats=sha(Path(__file__)), files=receipts,
                 total=sum(r["systems"] for r in ledger), seconds=sum(r["seconds"] for r in ledger),
                 residual=max(r["residual"] for r in ledger), start_slots=max(r["initial_slot"] for r in ledger),
                 corrections=sum(r["fixes"] for r in ledger))
    with (path/(STEM+"_AUDIT.json")).open("x",encoding="utf8") as fp:
        json.dump(audit,fp,indent=2,allow_nan=False)
    print(audit)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dest",type=Path)
    main(parser.parse_args().dest)
