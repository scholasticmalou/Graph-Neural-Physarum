"""Topology-clustered, paired summaries of the acceptance and release indicators."""
import json
from pathlib import Path
from statistics import median
from summarize_competition import read, cluster


def run():
    events=[]
    pooled=[]
    for i in range(80):
        if i%20>=10:
            continue
        data=read(Path(f"eval/{i}.json"))
        tag=("independent","confirm","final","next")[i//20]
        keys=read(Path(tag)/"seal.json")[data["split"]]["keys"]
        out=data["outputs"]
        for s in ("0","1"):
            for j in range(8):
                key=keys[data["j"]+j]
                pooled.append((key,out["wide"]["global"+s][j],out["wide"]["pair"+s][j]))
                if i<60 or data["head"]!=1:
                    continue
                pair=[]
                for arm in ("global","pair"):
                    loose=out["loose"][arm+s][j]
                    base=out["loose"]["w1"+s][j]
                    good=loose["ok"] and loose["obj"]<=base["obj"]*1.02
                    ok=out["wide"][arm+s][j]["ok"]
                    pair.append(dict(ok=ok,loose=good,joint=good and ok))
                events.append((key,*pair))
    joint=dict(gained=sum(x["joint"] and not y["joint"] for _,x,y in events),
               lost=sum(y["joint"] and not x["joint"] for _,x,y in events))
    # Each topology contributes exactly two events in the unequal-head panel.
    by_key={}
    for key,x,y in events:
        by_key.setdefault(key,[]).append((x,y))
    assert len(by_key)==40 and all(len(v)==2 for v in by_key.values())
    joint["by_seed"]={arm:[sum(v[s][ix]["joint"] for v in by_key.values()) for s in (0,1)]
                      for ix,arm in enumerate(("global","pair"))}
    joint.update({k:cluster(events,k) for k in ("ok","loose","joint")})
    wide={k:cluster(pooled,k) for k in ("ok","relost","area")}
    impact={}
    for seed in (0,1):
        records=[r for h in (0,1) for r in read(Path(f"remote/global{seed}_{h}.json")) if r]
        for k in ("impact_m","fixed_mass_m"):
            z=[r[k] for r in records if r[k] is not None]
            impact[f"{seed}/{k}"]=dict(n=len(z),up=sum(x>1e-8 for x in z),down=sum(x< -1e-8 for x in z),
                                         median_m=median(z))
    result=dict(joint=joint,wide=wide,impact=impact)
    print(result)
    Path("contrasts.json").write_text(json.dumps(result,allow_nan=False))


if __name__=="__main__":
    run()
