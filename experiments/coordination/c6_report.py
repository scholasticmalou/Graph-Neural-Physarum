"""Local C6 paired report from sealed dev outputs, with base graph as sampling unit."""
import json
from pathlib import Path
import numpy as np
from .wireless_external import sha,PINS

OUT=Path("archive/genfp_c6_20261218")
PANEL=OUT.parent/"genfp_c3_dist_20261217/held/draws.npz"


def quantities(s,stage,ok):
    assert s.shape==(974,16,3) and np.isfinite(s).all()
    start=s[stage==0]
    safe=start[:,:,2]<=1e-8
    assert not safe[~ok].any()
    best=np.where(safe[ok],start[ok,:,0],-np.inf).max(1)
    result=dict(t7=safe[ok,:8].any(1),final=safe[ok].any(1),q3=best>=3,
                q325=best>=3.25,rate=start[:,-1,0],gap=start[:,-1,1],best=best)
    for i in (1,2):
        r=s[stage==i]
        assert (r[:,:,2]<=1e-8).all()
        result["gain"+str(i)]=r[:,-1,0]/r[:,0,0]-1
    return result


def summarize(q):
    return {k:int(x.sum()) if x.dtype==bool else float(x.mean()) for k,x in q.items() if k!="best"}


def paired(data,left,right,boots):
    records={}
    for key in data[left.format(0)]:
        vals=[]
        for seed in range(2):
            x,y=data[left.format(seed)][key],data[right.format(seed)][key]
            if key=="best":
                matched=np.isfinite(x)&np.isfinite(y)
                vals.extend((x[matched]-y[matched]).tolist())
            else:
                vals.append(x.astype(float)-y)
        if key=="best":
            records[key]=[len(vals),float(np.mean(vals))]
        else:
            delta=np.mean(vals,0)
            sim=boots[len(delta)]@delta
            records[key]=[float(delta.mean()),*np.quantile(sim,[.025,.975]).tolist()]
    return records


def main():
    report=json.loads((OUT/"audit.json").read_text())
    assert report["panel"]==sha(PANEL)==PINS["fresh"]
    assert report["scores"]==sha(OUT/"scores.npz")
    source=Path(__file__).parent
    assert sha(source/"c6_audit.py")==report["code"]
    assert sha(source/"c6_attention.py")==json.loads((OUT/"gate.json").read_text())["code"]
    batch=np.load(PANEL)
    rng=np.random.default_rng(606)
    boots={n:rng.multinomial(n,np.ones(n)/n,10000)/n for n in (231,512)}
    with np.load(OUT/"scores.npz") as s:
        data={name:quantities(s[name],batch["stage"],batch["feasible"]) for name in s}
    rows={k:summarize(v) for k,v in data.items()}
    arms=("frozen","base","scalar","sets","ask","listen","both")
    pairs={}
    for i,left in enumerate(arms):
        for right in arms[:i]:
            pairs[left+"-"+right]=paired(data,left+"_{}",right+"_{}",boots)
        for muted in ("mute","shift","ask","listen","sets"):
            if left+"_0_"+muted in data:
                pairs[left+"-vs-"+muted]=paired(data,left+"_{}",left+"_{}_"+muted,boots)
        for seed in range(2):
            name=f"{left}_{seed}"
            if left!="frozen":
                assert sha(OUT/(name+".pt"))==json.loads((OUT/(name+".json")).read_text())["sha"]
            print(name,*[round(x,6) for x in rows[name].values()])
    (OUT/"summary.json").write_text(json.dumps(dict(rows=rows,pairs=pairs),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
