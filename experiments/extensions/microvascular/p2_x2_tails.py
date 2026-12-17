"""Post hoc: follow first-failure identities backwards on archived trajectories only."""
from collections import defaultdict
from pathlib import Path
import json

import numpy as np
from p2_x2_stats import ROOT,DEST,EVENTS,TOL,PREFIX,sha,read,read_rows,manifest,table,pct,med


def main():
    manifest()
    transitions=read_rows(ROOT/"analysis"/"transitions.csv")
    selected=[r for r in transitions if (r["left"],r["right"],r["change"])==("rq","aq","-1")]
    results=[]
    traces=[]
    for split in EVENTS:
        for pol in ("damage_gated","gated"):
            for seed in (0,1):
                path=ROOT/"runs"/f"{split}_{pol}{seed}.npz"
                with np.load(path) as d:
                    z={k:d["D_"+k] for k in ("qmin","aq_tgt","aq_Q","rq_Q","aq_members","aq_weight",
                              "aq_power","rq_power","aq_theta","aq_B","aq_rho","aq_ms","aq_mf")}
                q=z["qmin"]
                ma=(abs(z["aq_Q"])-q)/np.maximum(q,.1)
                mr=(abs(z["rq_Q"])-q)/np.maximum(q,.1)
                for rec in selected:
                    if (rec["policy"],rec["split"],rec["seed"])!=(pol,split,str(seed)):
                        continue
                    j=int(rec["index"])
                    cap=z["aq_tgt"][j]
                    a=rec["right_states"]
                    r=rec["left_states"]
                    # There is no first exit when the dynamic arm never restored service.
                    if "10" not in a:
                        continue
                    onset=a.index("10")+1
                    failed=(q[j]-abs(z["aq_Q"][onset,j])>TOL)&cap
                    assert failed.any()
                    start=max(a.index("1"),r.index("1"))
                    for t in range(start,onset):
                        if r[t]!="1" or a[t]!="1":
                            continue
                        group=dict(policy=pol,seed=seed,split=split,graph=rec["graph"],index=j,onset=onset,
                                   pre=t,lag=onset-t)
                        members=z["aq_members"][t,j]
                        weighted=z["aq_weight"][t,j]
                        least=cap&(ma[t,j]<=ma[t,j,cap].min()+1.e-12)
                        results.append(dict(**group,users=int(failed.sum()),aq_min=ma[t,j,cap].min(),
                           rq_min=mr[t,j,cap].min(),aq_at_risk=ma[t,j,failed].min(),rq_at_risk=mr[t,j,failed].min(),
                           power_ratio=z["aq_power"][t,j]/z["rq_power"][t,j],theta=z["aq_theta"][t,j],
                           rho=z["aq_rho"][t,j],ms=z["aq_ms"][t,j],mf=z["aq_mf"][t,j],
                           worst_in_fail=int((least&failed).any()),B=z["aq_B"][t,j],
                           seen=int((members&failed).sum()),weight=weighted[failed].sum()))
                        for i in np.where(failed)[0]:
                            traces.append(dict(**group,pipe=i,aq=ma[t,j,i],rq=mr[t,j,i],after=ma[t+1,j,i],
                               final=ma[onset,j,i],in_q=int(members[i]),weight=weighted[i],least=int(least[i])))
    table(PREFIX+"_EXIT.csv",results)
    table(PREFIX+"_TARGET.csv",traces)
    summary={}
    for pol in ("damage_gated","gated"):
        rr=[r for r in results if r["policy"]==pol]
        for lag in range(1,7):
            subset=[v for v in rr if v["lag"]==lag]
            if not subset:
                continue
            summary[f"{pol}/{lag}"]=dict(n=len(subset),users=sum(v["users"] for v in subset),
                seen=sum(v["seen"] for v in subset),all_seen=sum(v["users"]==v["seen"] for v in subset),
                any_seen=sum(v["seen"]>0 for v in subset),least=sum(v["worst_in_fail"] for v in subset),
                margin_smaller=sum(int(v["aq_min"]<v["rq_min"]) for v in subset),
                power=pct([v["power_ratio"] for v in subset]),
                **{k:med([v[k] for v in subset]) for k in ("theta","rho","ms","mf","aq_min","rq_min",
                                                         "aq_at_risk","rq_at_risk","weight","B")})
    # Equal-length windows: compare the same objects and the same two trajectories.
    episodes=defaultdict(dict)
    users=defaultdict(dict)
    for v in results:
        if v["policy"]=="damage_gated":
            episodes[v["split"],v["seed"],v["index"]][v["lag"]]=v
    for v in traces:
        if v["policy"]=="damage_gated":
            users[v["split"],v["seed"],v["index"],v["pipe"]][v["lag"]]=v
    assert len(episodes)==38==summary["damage_gated/3"]["n"]
    assert all(1 in q and 2 in q and 3 in q for q in users.values())
    summary["identity"]=dict(n=len(users),falling=sum(int(q[3]["aq"]>q[2]["aq"]>q[1]["aq"]) for q in users.values()),
          lower_than_rq=sum(int(q[1]["aq"]<q[1]["rq"]) for q in users.values()),
          always_queried=sum(all(q[t]["in_q"] for t in (1,2,3)) for q in users.values()),
          once_queried=sum(any(q[t]["in_q"] for t in (1,2,3)) for q in users.values()),
          **{f"lag{t}":med([q[t]["aq"] for q in users.values()]) for t in (1,2,3)})
    summary["signature"]=dict(code=sha(Path(__file__)),inputs=sha(ROOT/"finished.json"),
                    transitions=sha(ROOT/"analysis"/"transitions.csv"))
    print(summary["identity"],summary["damage_gated/1"])
    with (DEST/(PREFIX+"_EXIT.json")).open("x",encoding="utf8") as f:
        json.dump(summary,f,allow_nan=False,indent=1)


if __name__=="__main__":
    main()
