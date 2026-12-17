"""Local reduction of P2 precheck packets. No neural weights or live solver."""
from collections import Counter, defaultdict
import csv
import json
import hashlib
from pathlib import Path
import sys
import numpy as np

ROOT=Path(sys.argv[1]).resolve()
OUT=Path(sys.argv[2]).resolve()
TOL=1e-6
TAGS=("DD","DN","ND","NN")


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def packets(section):
    manifest=read(ROOT/(section+".json"))
    for name,checksum in manifest["files"].items():
        p=ROOT/section/name
        assert sha(p)==checksum
        if section=="runs":
            with np.load(p) as stream:
                z=dict(stream)
            z["meta"]=json.loads(str(z["meta"]))
            stamp=json.loads(str(z["stamp"]))
        else:
            z=read(p)
            stamp=z["stamp"]
        assert stamp==manifest["stamp"]
        yield z


def table(name,rows):
    with (OUT/name).open("x",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def median(v):
    a=[float(x) for x in v if x is not None]
    return float(np.median(a)) if a else None


def pct(x):
    return float(100*np.expm1(np.log(x).mean())) if len(x) else None


def norm(v):
    return float(np.linalg.norm(v))


def cosine(x,y):
    r=norm(x)*norm(y)
    return float(x@y)/r if r else None


def pairs(z):
    j,k=np.triu_indices(len(z),1)
    return z[j]-z[k]


def visibility(z,j,mask):
    d,n=z["d0"][j],z["anchor0"][j]
    x=z["DD_x"][0,j]
    yd,yn=z["DD_x"][1,j],z["NN_x"][1,j]
    lo,hi=z["lower"][j],z["upper"][j]
    free=mask & (np.minimum(yd,yn)>lo+1e-12)&(np.maximum(yd,yn)<hi-1e-12)
    gap=np.log(yd[free]/yn[free])
    diff=pairs(gap)
    # A difference in denominator alone cannot alter free-edge odds.
    np.testing.assert_allclose(diff,pairs((d-n)[free]),rtol=0,atol=2.e-11)
    m,nm=(yd-x)[mask],(yn-x)[mask]
    p,q=(z["DD_score"][1,j],z["DN_score"][1,j])
    r,s=(z["ND_score"][1,j],z["NN_score"][1,j])
    v=(n-d)[mask]
    return dict(edges=int(mask.sum()),caps=int((mask&z["targets"][j]).sum()),
        l1=int((z["L1"][j,mask]>1e-10).sum()),l2=int((z["L2"][j,mask]>1e-10).sum()),
        hidden=int((z["hidden0"][j,mask]>1e-10).sum()),scores=int((abs(v)>1e-10).sum()),
        max_score=float(np.abs(v).max(initial=0)),changed=int((abs(m-nm)>1e-12).sum()),
        sign_flips=int(((m*nm<0)&(abs(m)>1e-12)&(abs(nm)>1e-12)).sum()),
        free=int(free.sum()),pairs=len(diff),ratio_changes=int((abs(diff)>1e-9).sum()),
        max_odds=float(np.abs(diff).max(initial=0)),
        field_D=int((abs(p-q)[mask]>1e-10).sum()),field_N=int((abs(r-s)[mask]>1e-10).sum()),
        mask_D_at_D=int((abs(p-z["DD_toggle"][j])[mask]>1e-10).sum()),
        mask_N_at_N=int((abs(s-z["NN_toggle"][j])[mask]>1e-10).sum()),
        physical_D_rms=float(np.linalg.norm((p-q)[mask])/(max(1,mask.sum())**.5)),
        physical_N_rms=float(np.linalg.norm((r-s)[mask])/(max(1,mask.sum())**.5)))


def path(z,j,t):
    power=z[t+"_power"][:,j]
    gap=z[t+"_deficit"][:,j].max(1)
    ok=gap<=TOL
    ratio=power/power[0]
    better=ratio<1.-1e-8
    success=ok & better
    assert ok[0] and (power>0).all()
    best=int(np.argmin(np.where(ok,power,np.inf)))
    return dict(ok1=int(ok[1]),ok15=int(ok[15]),held=int(ok.all()),lower1=int(better[1]),
        lower15=int(better[-1]),win1=int(success[1]),win15=int(success[-1]),
        nW0=float(power[0]),nW1=float(power[1]),nW15=float(power[-1]),
        p1=float(ratio[1]),p15=float(ratio[15]),post=float(power[-1]/power[1]),
        deficits=float(gap[1:].sum()),end_gap=float(gap[-1]),ever_win=int(success.any()),
        best_t=best,best_p=float(ratio[best]),best_after_start=int(success[2:].any()),
        active1=int(z[t+"_active"][1,j]>0),
        status="".join(map(str,ok.astype(int))),
        saving="".join(map(str,success.astype(int))))


def reduce_paths():
    edges,paths,first=[],[],[]
    counts=Counter()
    states={}
    diagnostics=defaultdict(list)
    for z in packets("runs"):
        meta=z["meta"]
        seed=meta["seed"]
        assert states.setdefault(seed,meta["state"])==meta["state"]
        for label,r in dict(init=meta["init"],anchor=meta["anchor_cost"],**meta["path_cost"]).items():
            counts[label]+=r["systems"]
            diagnostics["mass"].append(r["mass_max"])
        for rec in meta["anchors"]:
            for k,v in rec["errors"].items():
                diagnostics["anchor_"+k].append(v)
            diagnostics["action_error"].append(rec["action_error"])
            diagnostics["hidden_error"].append(rec["hidden_error"])
            diagnostics["chi"].extend(rec["chi"])
        for k in ("D","N"):
            err=z[k+"_cross"]
            diagnostics["cross"].append(float(np.abs(err[:,:2]).max()))
            diagnostics["product_slack"].extend(err[:,2].tolist())
            np.testing.assert_array_equal(z[k+"D_x"][:2],z[k+"N_x"][:2])
            np.testing.assert_array_equal(z[k+"D_hidden"][0],z[k+"N_hidden"][0])
        for t in TAGS:
            np.testing.assert_allclose(z[t+"_x"].sum(-1),1.,rtol=0,atol=1.e-12)
            assert (z[t+"_x"]>=z["lower"]-1e-10).all() and (z[t+"_x"]<=z["upper"]+1e-10).all()
            assert not z[t+"_active"][0].any()
        for j,ix in enumerate(z["ids"]):
            index=dict(seed=seed,graph=int(ix))
            em=z["valid"][j]
            for label,dist in (("R",z["dR"][j]),("changed",z["dchange"][j])):
                for tag,group in (("near0",dist==0),("near1",dist==1),("far2",dist>=2),("far3",dist>2)):
                    r=visibility(z,j,em&group)
                    if tag.startswith("far"):
                        assert r["scores"]==r["hidden"]==r["ratio_changes"]==0
                    edges.append(dict(**index,source=label,zone=tag,**r))
            x=z["DD_x"][0,j]
            yd,yn=z["DD_x"][1,j],z["NN_x"][1,j]
            yd0=yd-x
            yn0=yn-x
            anchors=np.stack([z[f"share{i}"][j] for i in range(4)])
            signals=np.stack([z[f"anchor{i}"][j] for i in range(4)])
            row=dict(**index,tv=float(abs(yd-yn).sum()/2),cos=cosine(yd0,yn0),
                tv_d=float(abs(yd0).sum()/2),tv_n=float(abs(yn0).sum()/2),
                anchor_tv=float(np.abs(anchors[:,None]-anchors).sum(2).max()/2),
                anchor_diff=float(np.ptp(signals,0).max()),
                min_margin=float(z["initial_margin"][j,z["targets"][j]].min()))
            for t in TAGS:
                v=path(z,j,t)
                paths.append(dict(**index,tag=t,**v))
                for k in ("win1","win15","ok1","ok15","p1","p15"):
                    row[t+"_"+k]=v[k]
            assert not row["DD_win1"]*row["DN_win1"] and not row["ND_win1"]*row["NN_win1"]
            first.append(row)
    assert len(first)==len({(r["seed"],r["graph"]) for r in first})==128
    assert counts==dict(init=128,anchor=512,DD=1920,DN=1920,ND=1920,NN=1920)
    table("paths.csv",paths)
    table("zones.csv",edges)
    table("pairs.csv",first)
    out=dict(states=states,systems=dict(counts),checks={k:[min(v),max(v)] for k,v in diagnostics.items()})
    zones={}
    for (source,zone) in sorted({(r["source"],r["zone"]) for r in edges}):
        sub=[r for r in edges if r["source"]==source and r["zone"]==zone]
        z={k:sum(r[k] for r in sub) for k in sub[0] if k not in
           ("graph","source","zone","seed","max_odds","max_score","physical_D_rms","physical_N_rms")}
        z["nonempty"]=sum(r["edges"]>0 for r in sub)
        for field in ("max_odds","max_score"):
            z[field]=max(r[field] for r in sub)
        for field in ("physical_D_rms","physical_N_rms"):
            z[field]=median([r[field] for r in sub if r["edges"]])
        zones[source+"/"+zone]=z
    out["zones"]=zones
    for seed in ("all",0,1):
        sub=[r for r in first if seed=="all" or r["seed"]==seed]
        a=dict(n=len(sub),median={k:median([r[k] for r in sub]) for k in ("cos","tv","tv_d","tv_n","anchor_tv")},
               opposite=sum(r["cos"]<0 for r in sub if r["cos"] is not None),
               anchor_effect=sum(r["anchor_diff"]>1e-10 for r in sub),min_margin=min(r["min_margin"] for r in sub))
        for t in TAGS:
            v=[r for r in paths if r["tag"]==t and (seed=="all" or r["seed"]==seed)]
            d={k:sum(r[k] for r in v) for k in ("ok1","ok15","held","lower1","lower15","win1","win15","ever_win","active1")}
            d.update({k:pct([r[k] for r in v]) for k in ("p1","p15","post")})
            up=[r for r in v if r["p1"]>1+1e-8]
            d.update(initial_up=len(up),later_win=sum(r["best_after_start"] for r in up),
                corrected=sum(r["win15"] for r in up),power_ok=pct([r["p15"] for r in v if r["ok15"]]),
                lower_after1=sum(r["post"]<1-1e-8 for r in v),gap=median([r["end_gap"] for r in v]))
            a[t]=d
        for t in (1,15):
            for k in ("ok","win"):
                a[f"both_{k}{t}"]=sum(r[f"DD_{k}{t}"]*r[f"NN_{k}{t}"] for r in sub)
            for w in ("D","N"):
                real=w+w
                swapped=("D" if w=="N" else "N")+w
                a[f"{w}_matched{t}"]=dict(real_only=sum(r[f"{real}_win{t}"]*(1-r[f"{swapped}_win{t}"]) for r in sub),
                   swapped_only=sum((1-r[f"{real}_win{t}"])*r[f"{swapped}_win{t}"] for r in sub),
                   power=pct([r[f"{real}_p{t}"]/r[f"{swapped}_p{t}"] for r in sub]),
                   common_ok=sum(r[f"{real}_ok{t}"]*r[f"{swapped}_ok{t}"] for r in sub))
        out[str(seed)]=a
    return out


def gradients(states):
    rows=[]
    records=[]
    for g in packets("grad"):
        ep=str(g["checkpoint"])
        if ep=="sealed":
            assert g["state"]==states[g["seed"]]
        records.append(g)
        for case in ("D","N","average"):
            r=g[case]
            rows.append(dict(seed=g["seed"],batch=g["batch"],epoch=ep,side=case,
              **{k:r.get(k) for k in ("p","e","old","joint","pe","po","eo","hurts_e","hurts_p","active","last","active_graphs")},
              **{"dn_"+k:v for k,v in g["dn"].items()}))
    assert len(records)==80
    table("grad.csv",rows)
    def rms(z):
        return float(np.mean(np.square(z))**.5)
    result=dict(systems=sum(g["solves"]["systems"] for g in records))
    for ep in ("init","1","4","12","sealed"):
        items=[r for r in rows if r["epoch"]==ep]
        out={}
        for tag in ("D","N","average"):
            sub=[r for r in items if r["side"]==tag]
            assert len(sub)==16
            p,e=[rms([r[k] for r in sub]) for k in ("p","e")]
            out[tag]=dict(p=p,e=e,ratio=p/e if e else None,pe=median([r["pe"] for r in sub]),
                **{k:(sum(r[k] for r in sub) if sub[0][k] is not None else None) for k in ("active","active_graphs","last","hurts_e","hurts_p")},
                batches=sum(r["p"]>0 for r in sub))
        for name in ("p","e","joint","old"):
            val=[r["dn_"+name] for r in items if r["side"]=="D"]
            scale=rms([r[name] for r in items if r["side"]!="average"])
            left=rms([r[name] for r in items if r["side"]=="average"])
            out["dn_"+name]=dict(cos=median(val),n=sum(v is not None for v in val),
                    opposing=sum(v is not None and v<0 for v in val),remaining=left/scale if scale else None)
        result[ep]=out
    return result


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    a=reduce_paths()
    a["gradients"]=gradients(a["states"])
    a["sources"]={f.name:sha(f) for f in (ROOT/"runs.json",ROOT/"grad.json",Path(__file__))}
    with (OUT/"summary.json").open("x",encoding="utf8") as f:
        json.dump(a,f,allow_nan=False,indent=1)
    print(a["zones"]["R/far3"])
    print(a["all"])
    for ep in ("init","1","4","12","sealed"):
        print(ep,a["gradients"][ep]["dn_e"])
