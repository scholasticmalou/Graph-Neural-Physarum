"""Post-seal only. Forecast fidelity and head readouts on existing common F states."""
import csv
from pathlib import Path
import numpy as np
import torch

from p2_learn import (ROOT, GATE, PREV, base, ARMS, SEEDS, SPLITS, frozen, check_ledger,
                      forecast, Flow, objects, targets, tv, sha, read, save, count)
from p2_learn_fit import sealed, check_run
from p2_learn_eval import setup
from p2_x_run import exact_state


def on_path(g, ref, old, heads):
    flow = Flow(g)
    co = g.coordinates()
    previous = None
    seq = []
    for t in range(15):
        x = ref["x"][t]
        s, f = old["s_x"][t], old["f_x"][t]
        obs = exact_state(ref,t,flow)
        qs,qf,_,gain = forecast(flow,g,co,x,obs,s,f)
        for lab, q in (("r_qs",qs),("r_qf",qf)):
            torch.testing.assert_close(q,old[lab][t],atol=1.e-10,rtol=1.e-10)
        _, w, diag = targets(flow,obs["Q"],qs,qf)
        items = objects(flow,obs["Q"],qs,qf,previous)
        b = tv(s,f)
        actual = [((old[k+"_q"][t].abs()-flow.min)/flow.scale).masked_fill(~flow.cap,torch.inf)
                  for k in ("s","f")]
        ss,ff = [((q.abs()-flow.min).masked_fill(~flow.cap,torch.inf).amin(1)>=-base.TOL)
                 for q in (old["s_q"][t],old["f_q"][t])]
        now = ref["cap_deficit"][t].amax(1)<=base.TOL
        ps,pf = old["s_p"][t],old["f_p"][t]
        obsrow = dict(b=b, pred=gain, truth=2*(ps-pf)/(ps+pf), ok=now, good_s=ss, good_f=ff,
                      m0=diag["m0"], ms=diag["ms"], mf=diag["mf"],
                      real_s=actual[0].amin(1), real_f=actual[1].amin(1),
                      risk_trend=(w*items[...,1]).sum(1))
        for tag, net in heads.items():
            # Readout sensitivities, not closed-loop interventions or new policies.
            theta = net(items,w,gain,b)
            no_hist = items.clone()
            no_hist[...,1]=0.
            obsrow.update({tag:theta, tag+"_hist":theta-net(no_hist,w,gain,b),
                           tag+"_gain":theta-net(items,w,torch.zeros_like(gain),b)})
        previous = items[...,0]
        seq.append({k:v.tolist() for k,v in obsrow.items()})
    return seq


@torch.no_grad()
def audit():
    rec = read(ROOT/"finished.json")
    seal = sealed()
    assert seal == read(ROOT/"sealed.json") and rec["lock"]["seal"] == sha(ROOT/"sealed.json")
    original, old = read(GATE/"synthetic.json"), read(PREV/"finished.json")
    panels,_ = setup()
    rows = []
    with count() as systems:
        for seed in SEEDS:
            heads = {a:check_run(seal["stamp"],a,seed)[1] for a in ARMS}
            for split in SPLITS:
                if split=="equal_pressure_24":
                    continue
                graphs,occ,keys = panels[split]
                name = f"{split}_damage_gated{seed}.npz"
                assert sha(GATE/"scores"/name) == original["files"][name]
                assert sha(PREV/"runs"/name) == old["files"][name]
                with np.load(GATE/"scores"/name) as z, np.load(PREV/"runs"/name) as v:
                    for side,g in graphs.items():
                        ref = {k:torch.from_numpy(z[side+"_"+k])
                               for k in ("x","Q","P","G","cap_deficit","power")}
                        prior = {k:torch.from_numpy(v[side+"_same_"+k])
                                 for k in ("s_x","f_x","s_p","f_p","s_q","f_q","r_qf","r_qs")}
                        seq = on_path(g,ref,prior,heads)
                        for t, val in enumerate(seq):
                            for j, graph in enumerate(keys):
                                rows.append(dict(split=split,seed=seed,side=side,index=j,graph=graph,t=t,
                                    **{k:(int(r[j]) if isinstance(r[j],bool) else r[j]) for k,r in val.items()}))
    assert systems["all_systems"]==0 and len(rows)==(40*3+79)*15*2
    out = ROOT/"forecast.csv"
    with out.open("w", encoding="utf8", newline="") as fp:
        wr = csv.DictWriter(fp,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    save(ROOT/"forecast.json",dict(runner=sha(Path(__file__)),data=sha(out),systems=systems,
         source=sha(ROOT/"finished.json"), old=sha(PREV/"finished.json"), rows=len(rows)))
    print("FORECAST",len(rows),dict(systems),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    audit()
