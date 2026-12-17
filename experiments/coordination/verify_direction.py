"""Check C3 closeout against raw trajectory and independent linear-domain calculations."""
import argparse
import json
from pathlib import Path

import numpy as np

from .c3_gate_report import requirements
from .decision_audit import C, TARGET, GAMMA
from .prepare_c3 import digest
from .report_c3 import load, save


def metrics(h, x):
    eye = np.eye(h.shape[-1], dtype=bool)
    g = np.where(eye, 0., h)
    snr = np.diagonal(h, axis1=1, axis2=2)/(1+np.einsum("bij,bj->bi", g, x))
    rate = np.log1p(x*snr)/np.log(2)
    return rate.mean(1), np.maximum(0, TARGET-rate[:, :C]), GAMMA/snr[:, :C]


def audit(root):
    folder, archived = root/"finish", root/"held/fresh"
    pin = json.loads((folder/"pin.json").read_text())
    assert pin["panel"]==digest(root/"held/draws.npz")
    assert pin["script"]==digest(Path(__file__).with_name("direction_gate.py"))
    assert pin["protocol"]==digest(Path("experiments/protocols/GENFP_C3_DIRECTION_GATE_2026-12-17.md"))
    for f, sha in pin["hashes"].items():
        assert digest(folder/f)==sha
    rows = load(folder/"direction.csv")
    with np.load(root/"held/draws.npz") as a:
        ids, stage, bank, possible = a["ids"],a["stage"],a["h"],a["feasible"]
    with np.load(folder/"witnesses.npz") as a:
        stored = dict(a)
    assert set(zip(rows.draw,rows.seed,rows.step)) == {
        (d,s,t) for d in range(len(bank)) for s in (0,1) for t in (1,7,15)}
    assert len(rows)==len(bank)*6
    groups, worst, excess = [], 0., 0.
    for seed in (0,1):
        with np.load(archived/f"relay_{seed}.npz") as a:
            p = a["power"][stage==0]
        for t in (1,7,15):
            pick = (rows.seed==seed)&(rows.step==t)
            np.testing.assert_array_equal(rows.draw[pick], np.arange(len(bank)))
            x,y = p[:,t-1],p[:,t]
            _,_,need = metrics(bank, x)
            value, gap, _ = metrics(bank, y)
            floor = np.zeros_like(x)
            floor[:, :C] = np.minimum(x[:, :C],need)
            for key, col in (("witnesses","witness"),("candidates","available")):
                alt = stored[key][pick]
                assert (alt>=floor-1e-9).all() and (alt<=x+1e-9).all()
                err = abs(abs(alt-x).sum(1)-abs(x-y).sum(1))
                assert err.max()<1.e-8
                worst = max(worst, float(err.max()))
                rate, new, _ = metrics(bank, alt)
                assert (new-gap).max()<=1.e-8
                assert not ((gap<=1.e-8)&(new>1.e-8)).any()
                np.testing.assert_allclose(rate-value,rows[col][pick],atol=1.e-9,rtol=0.)
                excess = max(excess, float((new-gap).max()))
            for label, sel in (("all",pick), ("possible",pick & (rows.possible==1)),
                               ("impossible",pick & (rows.possible==0))):
                q = rows[sel]
                groups.append(dict(seed=seed, step=t, group=label, n=len(q),
                                   available=int((q.available>1.e-8).sum()), alt_gain=q.available.mean(),
                                   improved=int((q.witness>1.e-8).sum()), gain=q.witness.mean(),
                                   small=q.witness.min(), median=np.median(q.witness)))
    gates = {g["reference"]:g for g in requirements(archived) if g["target"]=="relay"}
    assert all(gates[k]["joint"] for k in ["use_post_net","now_scale","stay","ray"])
    score = load(archived/"scores.csv")
    means = {}
    for arm in ["relay","use_post_net","now_scale","stay","half","ray","now_rule",
                "post_rule","slack_now_all","use_now_load","use_post_price","rule"]:
        r = score[score.arm==arm]
        if arm=="rule":
            with np.load(folder/"rule.npz") as a:
                powr = a["power"]
            assert abs(np.diff(powr,axis=1)).sum(2).max()<10+1.e-8
            assert powr.min()>=-1e-10 and powr.max()<=1+1e-10
            raw = [metrics(bank[ids],powr[:, t]) for t in range(16)]
            rate = raw[-1][0]
            gaps = raw[-1][1].mean(1)
            active = np.array([v[1].max(1)<=1e-8 for v in raw])
            kept = active.all(0)
            last = active[-1]
            gain = 100*(rate/raw[0][0]-1)
            av, ok, b, c = stage==0, (stage==0)&possible[ids], stage==1, stage==2
        else:
            av, b, c = (r.stage==k for k in "ABC")
            ok = av & (r.possible==1)
            rate, gaps, kept, last, gain = r.rate,r.loss,r.kept,r["last"],r.gain
        means[arm] = dict(arm=arm, recovery=last[ok].mean(), rate=rate[av].mean(),
                          gap=gaps[av].mean(), B=kept[b].mean(), C=kept[c].mean(),
                          gain_B=gain[b].mean(), gain_C=gain[c].mean())
    r, e = means["relay"], means["use_post_net"]
    assert r["rate"]>e["rate"] and r["gap"]<=e["gap"]
    dominated = [a for a,x in means.items() if a!="relay" and all(
        x[k]>=r[k] if k!="gap" else x[k]<=r[k] for k in r if k!="arm")]
    assert not dominated
    save(folder/"verified.csv",groups)
    save(folder/"controls.csv",list(means.values()))
    print("max L1 error, excess gap",worst,excess,"min gain",rows.witness.min())
    print("primary vs E, now, stay, ray passed; dominating rules", dominated)
    print("rule",means["rule"])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    audit(cli.parse_args().root)
