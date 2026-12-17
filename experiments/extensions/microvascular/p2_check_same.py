"""Cross-check same-state readouts against all 9,540 stored transitions and cluster by topology."""
import csv
import json
import hashlib
from pathlib import Path
from collections import defaultdict
import sys
import numpy as np

root,primary,out=map(Path,sys.argv[1:])
meta=json.loads((root/"same_state.json").read_bytes())
assert meta["files"]==hashlib.sha256((root/"same_state.csv").read_bytes()).hexdigest()
assert meta["source"]==hashlib.sha256((root/"synthetic.json").read_bytes()).hexdigest()
assert meta["script"]==hashlib.sha256(Path(__file__).with_name("p2_same_state.py").read_bytes()).hexdigest()
assert sum(v["systems"] for v in meta["costs"])==19080 and meta["error"]<1.e-10
tol=1.e-6


def key(r,t):
    return r["split"],r["graph"],r["arm"],r["side"],r["seed"],int(r.get("idx",r.get("index"))),t


with (primary/"steps.csv").open(encoding="utf8") as f:
    controls={key(r,int(r["t"])):r for r in csv.DictReader(f) if r["arm"] in ("contrast","damage_cond")}
groups=defaultdict(list)
used=set()
with (root/"same_state.csv").open(encoding="utf8") as f:
    for r in csv.DictReader(f):
        step=int(r["step"])
        assert key(r,step) not in used
        used.add(key(r,step))
        x,y=controls[key(r,step-1)],controls[key(r,step)]
        for a,b in ((r["current"],x["gap"]),(r["full"],y["gap"]),(r["p_full"],y["power"]),
                    (r["movement"],y["move"])):
            assert abs(float(a)-float(b))<1.e-10
        shorter="full" if float(r["movement"])<=float(r["off_movement"]) else "off"
        assert abs(float(r[shorter])-float(r[shorter+"_matched"]))<1e-9
        side="events" if r["split"].startswith("event") else r["side"]
        group=r["arm"]+"/"+side
        groups[group].append(r)
assert len(used)==9540
report={}
for name,group in groups.items():
    prior=meta["stats"][name]
    for status in ("all","good","bad","first","failed"):
        rows=[r for r in group if status=="all" or (status=="first" and r["step"]=="1") or
             (status=="good" and float(r["current"])<=tol) or (status=="bad" and float(r["current"])>tol) or
             (status=="failed" and float(r["current"])<=tol<float(r["full"]))]
        for matched in ("","_matched"):
            buckets=defaultdict(list)
            for r in rows:
                a,b=(int(float(r[t+matched])<=tol) for t in ("full","off"))
                ratio=float(r["p_off"+matched])/float(r["p_full"+matched])
                buckets[r["graph"]].append([1,a,b,a*(1-b),b*(1-a),a*b,a*b*np.log(ratio)])
            mat=np.array([np.sum(buckets[k],0) for k in sorted(buckets)])
            n=len(mat)
            count=np.random.default_rng(1214).multinomial(n,np.full(n,1./n),size=5000)
            x=mat.sum(0)
            rep=count@mat
            dev=(rep[:,2]-rep[:,1])/rep[:,0]
            effect=100*np.expm1(x[6]/x[5]) if x[5] else None
            item=dict(n=int(x[0]),graphs=n,full=int(x[1]),off=int(x[2]),full_only=int(x[3]),off_only=int(x[4]),
                      both=int(x[5]),change=100*(x[2]-x[1])/x[0],ci=(100*np.quantile(dev,[.025,.975])).tolist(),
                      common_power=effect)
            if status=="good" or (status=="bad" and not matched):
                target=prior["good_matched" if matched else "current_"+status]
                assert all(item[k]==v for k,v in target.items())
            report[name+"/"+status+matched]=item
out.mkdir(exist_ok=True)
with (out/"same_check.json").open("x") as f:
    json.dump(dict(verify=meta["files"],audit=report),f,indent=1,allow_nan=False)
for label in ("contrast/D","contrast/N","damage_cond/events"):
    print(label,report[label+"/good_matched"],report[label+"/failed_matched"])
