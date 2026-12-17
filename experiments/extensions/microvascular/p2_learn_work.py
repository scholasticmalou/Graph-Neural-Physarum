"""Audit only. Separate external work from approximate power on sealed intact D/N states."""
from pathlib import Path
import csv
import numpy as np
import torch
from p2_learn import (ROOT, GATE, PREV, nominal, Flow, read, save, sha, POWER, count)
from p2_learn_eval import setup
from p2_x_run import exact_state


def term(side, graph, x, sol, z, trial, true, target):
    em = graph.edge_mask
    g0 = nominal(graph, graph.coordinates(), x)
    gz = nominal(graph, graph.coordinates(), z)
    torch.testing.assert_close(g0,sol["G"],atol=1.e-12,rtol=1.e-10)
    safe = gz.masked_fill(~em,1.)
    q0, d = sol["Q"], sol["dP"]
    p0 = (q0*d).sum(-1)
    def norm(q):
        return (q.square()/safe).sum(-1)
    raw = norm(trial)
    balance = ((trial-q0)*d).sum(-1)
    actual = norm(true)
    torch.testing.assert_close(actual*POWER,target,atol=1.e-10,rtol=1.e-10)
    a, b = (gz*d.square()).sum(-1), norm(q0)
    if side=="N":
        # A q0 = A qz. Only the preview violates the fixed injection.
        work = ((true-q0)*d).sum(-1)
        assert work.abs().max() < 1.e-7
        corrected = raw - 2*balance
        err = ((trial-true)*(true/safe-d)).sum(-1)*2 + norm(trial-true)
        torch.testing.assert_close(corrected-actual,err,atol=1.e-7,rtol=1.e-9)
        upper,lower = b,p0.square()/a
        saved = norm(true-q0)
        # Free-node residual expressed against gauge-fixed potentials.
        injection_residual = Flow(graph).net(trial-q0)
        torch.testing.assert_close(((sol["P"]-sol["P"][:,:1])*injection_residual).sum(-1),
                                   balance,atol=1.e-8,rtol=1.e-8)
    else:
        assert side=="D"
        work = ((true-q0)*d).sum(-1)
        corrected = raw
        upper,lower = a,p0.square()/b
        saved = (gz*(true/safe-d).square()).sum(-1)
    torch.testing.assert_close(upper-actual,saved,atol=1.e-7,rtol=1.e-9)
    assert (lower<=actual+1.e-7).all() and (actual<=upper+1.e-7).all()
    return dict(p0=p0,actual=actual,raw=raw,corrected=corrected,work=work,
                residual=balance,upper=upper,lower=lower,saved=saved)


@torch.no_grad()
def run():
    history = read(ROOT/"forecast.json")
    assert sha(ROOT/"finished.json")==history["source"] and sha(ROOT/"forecast.csv")==history["data"]
    with (ROOT/"forecast.csv").open(encoding="utf8") as fp:
        reference = {(v["split"],int(v["seed"]),v["side"],int(v["t"]),int(v["index"])):v
                     for v in csv.DictReader(fp)}
    original, prev = read(GATE/"synthetic.json"), read(PREV/"finished.json")
    panels,_ = setup()
    rows = []
    with count() as ledger:
        for split in ("id_24","ood_42"):
            graphs, _, keys = panels[split]
            for seed in (0,1):
                name = f"{split}_damage_gated{seed}.npz"
                assert sha(GATE/"scores"/name) == original["files"][name]
                assert sha(PREV/"runs"/name) == prev["files"][name]
                with np.load(GATE/"scores"/name) as z, np.load(PREV/"runs"/name) as v:
                    for b in ("D","N"):
                        graph = graphs[b]
                        cm = Flow(graph)
                        ref = {k:torch.from_numpy(z[b+"_"+k]) for k in ("x","Q","P","G","power")}
                        old = {k:torch.from_numpy(v[b+"_same_"+k])
                               for k in ("s_x","f_x","s_p","f_p","s_q","f_q","r_qf","r_qs")}
                        for t in range(15):
                            obs = exact_state(ref,t,cm)
                            s,f = [term(b, graph, ref["x"][t], obs, old[k+"_x"][t],
                                        old["r_q"+k][t], old[k+"_q"][t], old[k+"_p"][t]) for k in "sf"]
                            diff = {k:(s[k]-f[k])/s["p0"] for k in s if k!="p0"}
                            lower = (s["lower"]-f["upper"])/s["p0"]
                            upper = (s["upper"]-f["lower"])/s["p0"]
                            cert = (lower>1.e-9).long() - (upper< -1.e-9).long()
                            assert ((cert==0)|(cert*diff["actual"]>0)).all()
                            for j, key in enumerate(keys):
                                check = reference[split,seed,b,t,j]
                                for k,v0 in (("actual","truth"),("raw","pred")):
                                    v1 = 2*(s[k][j]-f[k][j])/(s[k][j]+f[k][j])
                                    assert abs(v1.item()-float(check[v0]))<1.e-9
                                rows.append(dict(split=split,side=b,seed=seed,t=t,index=j,graph=key,
                                    certified=int(cert[j]),min_saving=lower[j].item(),max_saving=upper[j].item(),
                                    **{k:r[j].item() for k,r in diff.items()}))
    assert ledger["all_systems"] == 0 and len(rows)==2400
    out = ROOT/"work.csv"
    with out.open("w",encoding="utf8",newline="") as fp:
        w = csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    result = {}
    for b in ("D","N"):
        for part in ("first","all"):
            data = [r for r in rows if r["side"]==b and (part=="all" or not r["t"])]
            fields = ("raw","corrected","actual","upper","residual","work","saved")
            result[b+"/"+part] = dict(n=len(data),certified=sum(abs(r["certified"]) for r in data),
                mean={k:float(np.mean([r[k] for r in data])) for k in fields},
                sign={k:sum(r[k]*r["actual"]>0 for r in data) for k in fields})
    save(ROOT/"work.json",dict(result=result,ledger=ledger,file=sha(out),runner=sha(Path(__file__)),
         forecast=sha(ROOT/"forecast.json")))
    print("WORK",result)


if __name__=="__main__":
    torch.set_num_threads(1)
    run()
