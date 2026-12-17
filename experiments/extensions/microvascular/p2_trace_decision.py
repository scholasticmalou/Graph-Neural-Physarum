"""Reproduce the conditional AUC identity and coverage / error intersections in the X7 report."""
from pathlib import Path
import sys

from p2_trace_probe import np, STEM, JOBS, sha, table, dump
from p2_trace_summary import read_rows, MAIN


def identity(folder):
    s=read_rows(folder,"SCORES")
    weights=[]
    for model in JOBS:
        z=[q for q in s if q["policy"]=="z" and model==q["label"]]
        risk={q["index"]:int(q["actual"]) for q in z if q["target"]=="risk"}
        rows=[q for q in z if q["target"]=="reduce"]
        y=np.array([int(q["actual"]) for q in rows],bool)
        r=np.array([risk[q["index"]] for q in rows],bool)
        assert (r[y]).all()
        p=(~r).sum()/(~y).sum()
        for col in MAIN:
            value=np.array([float(q[col]) for q in rows])
            pairs=.5+.5*np.sign(value[y,None]-value[None,:])
            total=pairs[:,~y].mean()
            gap=pairs[:,~r].mean()
            within=pairs[:,(~y)&r].mean()
            predicted=p*gap+(1-p)*within
            assert abs(total-predicted)<1.e-13
            weights.append(dict(label=model,probe=col,n=len(r),positives=y.sum(),other_at_risk=(r&~y).sum(),
                           stable=(~r).sum(),stable_mix=p,total=total,versus_stable=gap,versus_risk=within,
                           hindsight_risk_only=.5+.5*p))
    return weights


def partition(folder):
    decisions=read_rows(folder,"DECISIONS")
    endpoint=read_rows(folder,"ENDPOINT")
    steps=read_rows(folder,"STEPS")
    out=[]
    for pol in ("z","p"):
        for label in (*JOBS,"all"):
            def match(r):
                return r["policy"]==pol and label in ("all",r["label"])
            frames=[v for v in decisions if match(v)]
            last=[v for v in steps if match(v) and v["trace_lag"]=="1"]
            factual=[v for v in endpoint if match(v) and v["label"]==label and v["scope"]=="all"][0]
            assert len(last)==int(factual["lost"])
            for alt in ("other","s","f"):
                for case in ("avoided","unresolved"):
                    cases=[r for r in last if (r[alt]=="0")== (case=="avoided")]
                    adverse=[r for r in frames if r[alt]!="0" and r["actual"]=="0"]
                    in_set=[v for v in cases if v["trace_in_set"]=="True"]
                    hidden=[v for v in cases if v["hat_s"]==v["hat_f"]=="0"]
                    jointly=[v for v in hidden if v["trace_in_set"]=="True"]
                    out.append(dict(policy=pol,label=label,alternative=alt,loss_group=case,
                        initial_failures=len(last),n=len(cases),safe_before=len(frames)-len(last),
                        lost_from_safe=len(adverse) if case=="avoided" else None,
                        in_set=len(in_set),top_weight=sum(v["trace_top_w"]=="True" for v in cases),
                        w_mean=np.mean([float(v["trace_mass"]) for v in cases]) if cases else None,
                        theta=np.mean([float(v["theta"]) for v in cases]) if cases else None,
                        both_predicted_safe=len(hidden),in_set_no_warning=len(jointly),
                        full_fails_in_set_no_warning=sum(v["f"]!="0" for v in jointly),
                        full_hurts_same_in_set_no_warning=sum(v["f_remain"]!="0" for v in jointly),
                        missed_target=sum(v["hat_s_remain"]==v["hat_f_remain"]=="0" for v in cases)))
    cohort=[v for v in steps if v["policy"]=="p" and v["trace_lag"]=="1" and
            v["trace_in_set"]=="True" and v["hat_s"]==v["hat_f"]==v["other"]=="0"]
    order=lambda v:(int(v["trace_delay"]),v["label"],v["split"],int(v["index"]))
    pick=sorted(cohort,key=order)[(len(cohort)-1)//2]
    sample=[r for r in steps if all(r[q]==pick[q] for q in ("label","policy","split","index"))]
    return out,sample


def main(folder,dest):
    dest.mkdir(exist_ok=False)
    weights=identity(folder)
    cases,sample=partition(folder)
    for name,data in (("IDENTITY",weights),("CROSS",cases),("EXAMPLE",sample)):
        table(dest,name,data)
    names=("SCORES","DECISIONS","ENDPOINT","STEPS")
    doc=dict(source={tag:sha(folder/(STEM+"_"+tag+".csv")) for tag in names},
              script=sha(Path(__file__)),outputs={f.name:sha(f) for f in sorted(dest.glob("*.csv"))})
    dump(dest/(STEM+"_JOIN.json"),doc)
    print("sample",[(k,sample[0][k]) for k in ("label","split","index","tau","exit")])
    print("hindsight control",[r["hindsight_risk_only"] for r in weights if r["probe"]=="lin/current"])


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
