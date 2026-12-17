"""Summarize the preregistered comparisons and paired recovered-to-failed transitions."""
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np
from summarize_competition import read,digest,verify_row,metric,cluster


ARMS=("margin","balance","both")
METHODS=("w1","replay","path",*ARMS)
PAIRS=(("margin","path"),("balance","path"),("both","balance"),("both","margin"),("both","path"))


def group(rows,all_fields):
    out={m:metric([row[m] for key,row in rows]) for m in METHODS}
    for name in ("path",*ARMS):
        pairs=[(key,r[name],r["w1"]) for key,r in rows]
        out[name]["vs_w1"]={k:cluster(pairs,k,log=True) for k in ("obj","diss")}
        subset=[r[name] for key,r in rows if r["path"]["relost"]]
        out[name]["p_relost"]=dict(n=len(subset),ok=sum(x["ok"] for x in subset),
                              relost=sum(x["relost"] for x in subset),
                              never=sum(x["first_service"] is None for x in subset))
        out[name]["new_relost"]=sum(not r["path"]["relost"] and r[name]["relost"] for _,r in rows)
        out[name]["lost_prior_success"]=sum(r["path"]["ok"] and not r[name]["ok"] for _,r in rows)
    if all_fields:
        for name,ref in PAIRS:
            pairs=[(key,r[name],r[ref]) for key,r in rows]
            out[f"{name}_vs_{ref}"]={k:cluster(pairs,k,log=k in ("obj","diss")) for k in
                ("first","ok","new","clean","relost","area","final_gap","diss","obj")}
    return out


def collect():
    groups=defaultdict(list)
    seen=set()
    files={}
    for ix in range(40):
        file=Path(f"eval/{ix}.json")
        d=read(file)
        files[ix]=digest(file)
        if ix==0:
            hashes=d["hashes"]
        assert d["hashes"]==hashes and d["shard"]==ix and d["confirm"]==(ix>=20)
        prefix="confirm" if d["confirm"] else "prior"
        h=d["head"]
        size=d["split"].split("_")[-1]
        for task,output in d["outputs"].items():
            for seed in (0,1):
                for j in range(8):
                    key=f"{size}_{j+d['j']}"
                    token=(prefix,key,h,task,seed)
                    assert token not in seen
                    seen.add(token)
                    r={m:output[m+str(seed)][j] for m in METHODS}
                    assert len({v["start"] for v in r.values()})==1
                    for v in r.values():
                        verify_row(v)
                    for part in ("all",size,f"seed{seed}",f"head{h}",f"{size}_{h}",f"{size}_{h}_{seed}"):
                        groups[f"{prefix}/{task}/{part}"].append((key,r))
    assert len(seen)==960
    results={k:group(rows,k.endswith("/all")) for k,rows in groups.items()}
    for tag in ("prior","confirm"):
        for task in ("tight","wide","nominal"):
            assert results[f"{tag}/{task}/all"]["path"]["n"]==160
    assert results["prior/wide/all"]["path"]["relost"]==46
    return results,files,hashes


def decision(groups):
    checks={}
    for tag in ("prior","confirm"):
        for method in ARMS:
            nominal={}
            for size in ("id","ood"):
                for h in (0,1):
                    g=groups[f"{tag}/nominal/{size}_{h}"]
                    arm=g[method]
                    nominal[f"{size}_{h}"]=arm["ok"]==arm["n"] and arm["vs_w1"]["obj"]["estimate"]<=2.
            t=groups[f"{tag}/tight/all"]
            w=groups[f"{tag}/wide/all"]
            checks[f"{tag}/{method}"]=dict(nominal=nominal,
                tight=all(t[method][k]>=t["path"][k]-.02*t["path"]["n"] for k in ("ok","clean")),
                wide=w[method]["ok"]>=w["replay"]["ok"] and w[method]["relost"]<w["path"]["relost"]
                     and w[method]["area"]<w["replay"]["area"])
    return checks


def diagnostics():
    def rows(i):
        return read(Path(f"audit/{i}.json"))
    wide=sum([rows(i) for i in range(10)],[])
    assert len(wide)==160
    lost=[v for v in wide if v["relost"]]
    assert len(lost)==46
    out={}
    for field in ("onset","end","delta"):
        z=np.asarray([v[field] for v in lost])
        out[field]=dict(lower=(z<0).sum(0).tolist(),median=np.median(z,0).tolist(),
                        penalty_increase_median=(None if field=="delta" else float(np.median(z[:,1]-z[:,0]))))
    nominal={}
    for group,indices in (("id_0",range(10,13)),("id_1",range(13,16)),("ood_0",range(16,18)),("ood_1",range(18,20))):
        cells=sum([rows(i) for i in indices],[])
        stats={}
        costs=np.asarray([v["methods"]["w1"]["scores"] for v in cells])
        for arm in cells[0]["methods"]:
            results=[v["methods"][arm] for v in cells]
            scores=np.asarray([v["scores"] for v in results])
            stats[arm]=dict(n=len(cells),ok=int((scores[:,-1,0]<=1e-4).sum()),
                       first_tv=float(np.mean([r["first"] for r in results])),alpha=median(r["alpha"] for r in results),
                       cost_path=(100*np.expm1(np.log(scores[:,:,2]/costs[:,:,2]).mean(0))).tolist())
        nominal[group]=stats
    grads={}
    for name in ARMS:
        data=sum([read(Path(f"out/{name}{s}/history.json")) for s in (0,1)],[])
        for h in (0,1):
            for phase in ("early","late"):
                cells=[r for row in data if (row["epoch"]<=3 if phase=="early" else row["epoch"]>=10)
                       for r in row["stats"] if r["head"]==h]
                grads[f"{name}/{h}/{phase}"]=dict(n=len(cells),ratio=median(r["nc"]/r["nn"] for r in cells),
                    cosine=median(r["cos"] for r in cells),nominal_ascent=sum(r["actual_nominal"]>0 for r in cells))
    return dict(wide=out,nominal=nominal,sampled_gradients=[rows(i) for i in range(20,36)],
                full_gradients=[rows(i) for i in range(36,52)],training=grads)


if __name__=="__main__":
    result,files,weights=collect()
    checks=decision(result)
    output=Path("GENFP_PRESSURE_ALIGNMENT_2026-12-12.json")
    output.write_text(json.dumps(dict(groups=result,checks=checks,diagnostics=diagnostics(),
                                      files=files,weights=weights),indent=2,allow_nan=False))
    print(digest(output),checks)
