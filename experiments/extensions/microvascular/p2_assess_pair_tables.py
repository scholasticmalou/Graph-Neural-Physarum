"""Audit and aggregate frozen X8 candidate evaluations. Requires only NumPy and the sealed packets."""
import os
for var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[var]="1"

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
BASE=ROOT/"archive/micro_assess_20261215"
OLD=ROOT/"archive/micro_trace_20261215"
OLDNAME="GENFP_MICRO_TRACE_2026-12-15"
NAME="GENFP_MICRO_ASSESS_2026-12-15"
RECEIPT=BASE/"truth.json"
MODELS=("h0","h1","sq0","sq1")
PUBLIC=("A","B","Power","State","Direct","Chord","Pair","Floor")
OFFLINE=("TrueService","TruePower","Exact","ServicePower")
FILES=("p2_assess_pair_run.py","p2_assess_pair_core.py","p2_assess_pair_audit.py",
       "p2_trace_endpoint.py","p2_trace_endpoint_restore.py")
TIE=1.e-12
TOL=1.e-6
RESERVE=.02


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def dump(p,record):
    with p.open("x",encoding="utf8") as out:
        json.dump(record,out,ensure_ascii=False,indent=1,allow_nan=False,default=lambda v:v.item())


def table(dest,tag,rows):
    with (dest/(NAME+"_"+tag+".csv")).open("x",newline="",encoding="utf8") as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def check():
    assert sha(RECEIPT)=="4756d20485b3445ac94c8e401c0dbac0bc13d6b3f4cf4c331de0859fee2f7203"
    seal=read(RECEIPT)
    frozen=read(BASE/"choices.json")
    assert sha(BASE/"choices.json")==seal["selection"]
    assert sha(BASE/"gate.json")==frozen["guard"]
    sig=frozen["stamp"]
    assert sig==read(BASE/"gate.json")["stamp"]
    assert sha(ROOT/"experiments/protocols"/(NAME+".md"))==sig["protocol"]
    assert sha(OLD/"done.json")==sig["source"]
    assert sha(OLD/"extract/verified.json")==sig["verified"]
    assert sha(OLD/"extract/endpoint.json")==seal["origin"]
    manifest=BASE/"endpoint_x7/manifest.json"
    assert sha(manifest)==seal["recovery"]
    recovery=read(manifest)
    assert recovery["source"]==seal["origin"] and recovery["choice"]==seal["selection"]
    for name,v in zip(FILES,(sig["controller"],sig["evaluator"],seal["code"],recovery["endpoint"],
                             recovery["code"]),strict=True):
        assert sha(HERE/name)==sha(BASE/name)==v
    assert sum(v["restored_solves"] for v in recovery["items"])==seal["archive_solves"]==9348
    assert seal["additional_solves"]==0 and len(frozen["runs"])==16
    original=read(OLD/"extract/endpoint.json")
    assert len({r["file"] for r in recovery["items"]})==16
    for src,now in zip(original["ledger"],recovery["items"],strict=True):
        k=Path(now["file"]).stem
        assert sha(BASE/"endpoint_x7"/now["file"])==now["sha256"]==src["digest"]
        assert seal["complete"][k]["truth"]==src["digest"]
        assert sha(BASE/(k+"_choice.npz"))==frozen["runs"][k]["choice"]
        assert sha(BASE/(k+"_audit.npz"))==seal["complete"][k]["file"]
    assert sha(ROOT/"results"/(OLDNAME+"_DECISIONS.csv"))=="8e1aa968bd15b5c2d695f8f094a27d075aed89a75688e4054dc406c3c7839370"
    return frozen,seal,recovery


def reference(kind):
    with (ROOT/"results"/(OLDNAME+"_"+kind+".csv")).open(encoding="utf8",newline="") as f:
        return {(r["label"],r["split"],r["policy"],int(r["index"]),int(r["t"])):r for r in csv.DictReader(f)}


def choose(deficit,reserve,price):
    """NumPy reference, independently using masks from highest to lowest priority."""
    result=np.zeros(len(price),bool)
    undecided=np.ones(len(price),bool)
    for x in (deficit,reserve,price):
        delta=x[:,1]-x[:,0]
        result[undecided&(delta<-TIE)]=True
        undecided=undecided&(abs(delta)<=TIE)
    return result


def terms(m,held):
    return np.maximum(0,-m.min(-1)),np.maximum(0,(held-m).max(-1))


def reconstruct(d):
    """Check local propagation with an explicit incidence tensor rather than graph scatter."""
    n,k=d["q"].shape
    a=np.zeros((n,k,d["free"].shape[1]))
    for sign,side in ((1,"u"),(-1,"v")):
        a[np.arange(n)[:,None],np.arange(k)[None,:],d[side]]+=sign*d["edge"]
    a*=d["free"][:,None,:]
    C=d["G"]
    diag=(C[:,None,:]@abs(a))[:,0]
    diag=np.where(d["free"],diag,1.)
    K=a.swapaxes(1,2)@(a*C[:,:,None])
    pulse=(d["gx"]-C[:,None])*d["drop"][:,None]
    corr=(pulse@a)/diag[:,None]
    v=corr-.25*(corr@K)/diag[:,None]
    q=d["q"][:,None]+pulse-(v@a.swapaxes(1,2))*C[:,None]
    np.testing.assert_allclose(q,d["q_pair"],rtol=1.e-10,atol=1.e-10)
    theta=d["alpha"][:,:,None]
    chord=(1-theta)*d["q_s"][:,None]+theta*d["q_f"][:,None]
    np.testing.assert_allclose(chord,d["q_chord"],atol=1.e-12,rtol=0.)
    np.testing.assert_allclose(d["q_direct"],d["gx"]*d["drop"][:,None],atol=1.e-12,rtol=0.)
    np.testing.assert_allclose(d["y"].sum(-1),1.,rtol=0.,atol=3.e-12)
    return float(np.abs(q-d["q_pair"]).max())


def section(slot,entry,known,trace):
    with np.load(BASE/(slot+"_choice.npz")) as a,np.load(BASE/(slot+"_audit.npz")) as other:
        d={k:a[k] for k in a.files}
        y={k:other[k] for k in other.files}
    label,part,policy=entry["label"],entry["split"],entry["policy"]
    check_local=reconstruct(d)
    np.testing.assert_array_equal(d["index"],y["indices"])
    np.testing.assert_array_equal(d["t"],y["t"])
    np.testing.assert_allclose(d["y"],y["y"],atol=1.e-10,rtol=0.)
    cap=d["cap"][:,None]
    floor=d["floor"][:,None]
    scale=np.maximum(.1,floor)
    margin=lambda q:np.where(cap,(abs(q)-floor+TOL)/scale,0.)
    initial=margin(d["q"][:,None])
    stored=initial.clip(0.,RESERVE)
    np.testing.assert_allclose(initial[:,0],d["m0"],atol=1.e-12,rtol=0.)
    low=np.where(cap,initial,np.inf).min((1,2))
    assert (low>=-TIE).all()
    mass=.5*abs(d["y"]-d["x"][:,None]).sum(-1)
    u=(d["gx"]*d["drop"][:,None]**2).sum(-1)/d["px"][:,None]
    np.testing.assert_allclose(u,d["cost"],atol=1.e-12,rtol=1.e-12)
    power=y["actual"]/d["px"][:,None]
    assert (power>0).all()
    target_values=margin(y["flow"])
    gi,bi=terms(target_values,stored)
    gap=(floor-abs(y["flow"])).clip(0)*cap
    abs_gap=gap.max(-1)
    success=abs_gap<=TOL
    np.testing.assert_array_equal(success,gi==0)
    np.testing.assert_array_equal(~success,y["loss"].any(-1))
    zero=np.zeros_like(u)
    estimates={k:margin(d["q_"+k.lower()]) for k in ("Direct","Chord","Pair")}
    actions={k:d["use_"+k] for k in PUBLIC}
    assert not actions["A"].any() and actions["B"].all()
    np.testing.assert_array_equal(actions["State"],low<=RESERVE)
    np.testing.assert_array_equal(actions["Power"],choose(zero,zero,u))
    for rule,m in estimates.items():
        violation,erode=terms(m,stored)
        np.testing.assert_allclose(np.stack((violation,erode,u),-1),d["key_"+rule],rtol=1.e-11,atol=1.e-11)
        np.testing.assert_array_equal(choose(violation,erode,u),actions[rule])
    dp,rp=terms(estimates["Pair"],stored)
    np.testing.assert_array_equal(choose(dp,zero,u),actions["Floor"])
    actions.update(TrueService=choose(gi,bi,u),TruePower=choose(dp,rp,power),
                   Exact=choose(gi,bi,power),ServicePower=choose(gi,zero,power))
    assert not ((success[:,0]!=success[:,1])&(actions["Exact"]!=success[:,1])).any()
    assert not ((success[:,0]!=success[:,1])&(actions["ServicePower"]!=success[:,1])).any()
    windows=[]
    for origin,src,prefix in (("nominal",d,"cert_"),("actual",y,"known_")):
        get=lambda k:src[prefix+k]
        for ix,side in enumerate(("A","B")):
            w=(get("lower")[:,ix]-y["actual"][:,ix]).clip(0.)+(y["actual"][:,ix]-get("upper")[:,ix]).clip(0.)
            qerr=(abs(y["flow"][:,ix]-get("center")[:,ix])-get("radius")[:,ix]).clip(0.)
            code=get("status")[:,ix]
            unsafe=get("good")[:,ix]&y["loss"][:,ix]
            false=get("bad")[:,ix]&~y["loss"][:,ix]
            ordered=get("order")
            sure=ordered!=0
            wrong=sure&((ordered>0)!=actions["ServicePower"])
            record=dict(label=label,policy=policy,split=part,type=origin,candidate=side,n=len(code),
                edges=int(cap.sum()),target_safe=get("good")[:,ix].sum(),target_fail=get("bad")[:,ix].sum(),
                target_error=(unsafe|false).sum(),all_good=(code==1).sum(),must_fail=(code==-1).sum(),
                undecided=(code==0).sum(),unsafe_ok=((code==1)&~success[:,ix]).sum(),
                safe_bad=((code==-1)&success[:,ix]).sum(),gap_violation=(qerr>1.e-8).sum(),
                power_error=(w>1.e-7).sum(),power_bound_err=w.max(),flow_bound_err=qerr.max(),
                power_orders=((get("upper")[:,0]<get("lower")[:,1]-TIE*d["px"])|
                              (get("upper")[:,1]<get("lower")[:,0]-TIE*d["px"])).sum(),
                orders=sure.sum(),wrong_orders=wrong.sum())
            if origin=="actual":
                assert sum(record[k] for k in ("power_error","unsafe_ok","safe_bad","target_error",
                                              "gap_violation","wrong_orders"))==0
            windows.append(record)
    rows=[];targets=[]
    for j,num in enumerate(d["index"]):
        k=(label,part,policy,num,d["t"][j])
        item=known[k]
        first=policy=="p"
        ia=0 if first else 1
        assert abs(d["alpha"][j,0]-float(item["theta"]))<1.e-11 and d["alpha"][j,1]==.5
        assert y["loss"][j,ia].sum()==int(item["actual"])
        assert y["loss"][j,1-ia].sum()==int(item["other"])
        tp=trace.get(k)
        eligible=tp is not None and tp["trace_lag"]=="1"
        assert eligible==(not success[j,ia])
        in70=(first and eligible and tp["trace_in_set"]=="True" and
              tp["hat_s"]==tp["hat_f"]==tp["other"]=="0")
        ref=dict(label=label,policy=policy,split=part,idx=num,t=d["t"][j],graph=item["graph"],
                 edge=int(item["edge"]),first=item["first"]=="True")
        row=dict(**ref,theta=d["alpha"][j,0],min_now=low[j],cohort70=in70,px=d["px"][j]*y["power_unit"],
                 proxy_order=d["cert_order"][j],exact_order=y["known_order"][j])
        for i,suffix in enumerate(("A","B")):
            for name,val in (("ok",success),("power",power),("gap",abs_gap),("move",mass),("U",u),
                             ("g",gi),("b",bi),("power_abs",y["actual"]*y["power_unit"]),
                             ("status",d["cert_status"]),("known",y["known_status"])):
                row[name+suffix]=val[j,i]
            for rule in estimates:
                row[rule+"_g"+suffix]=d["key_"+rule][j,i,0]
                row[rule+"_b"+suffix]=d["key_"+rule][j,i,1]
        for name,w in actions.items():
            row[name]=int(w[j])
        rows.append(row)
        for i in np.where(cap[j,0])[0]:
            entry_target=dict(**ref,target=i,cohort70=in70,minimum=floor[j,0,i],initial=initial[j,0,i],
                              reserve=stored[j,0,i])
            for name,v in dict(**estimates,actual=target_values).items():
                entry_target[name+"_A"]=v[j,0,i]
                entry_target[name+"_B"]=v[j,1,i]
                entry_target[name+"_delta"]=v[j,1,i]-v[j,0,i]
            targets.append(entry_target)
    return rows,targets,windows,check_local


def collect():
    ch,truth,recovery=check()
    old=reference("DECISIONS")
    visits=reference("STEPS")
    details=[];targets=[];bounds=[];checks=[]
    for slot,entry in ch["runs"].items():
        pairs,items,windows,error=section(slot,entry,old,visits)
        details+=pairs
        targets+=items
        bounds+=windows
        checks.append(error)
    assert len(details)==len(old)==4072 and sum(t["cohort70"] for t in details)==70
    assert {tuple(t[f] for f in ("label","split","policy","idx","t")) for t in details}==old.keys()
    assert len(set(r["graph"] for r in details))<=40
    return details,targets,bounds,dict(max_prop_error=max(checks),stamp=ch["stamp"],recovery=recovery,
                                      model_audit=truth,bench={k:r["bench"] for k,r in ch["runs"].items()})


def main(folder):
    detail,targets,bound,cost=collect()
    folder.mkdir(exist_ok=False)
    table(folder,"CASES",detail)
    table(folder,"TARGETS",targets)
    table(folder,"BOUNDS",bound)
    report=dict(source=sha(RECEIPT),archive=sha(OLD/"extract/endpoint.json"),
                previous={k:sha(ROOT/"results"/(OLDNAME+"_"+k+".csv")) for k in ("STEPS","DECISIONS")},
                records=len(detail),objects=len(targets),code=sha(Path(__file__)),**cost,
                files={p.name:sha(p) for p in folder.glob("*.csv")})
    dump(folder/(NAME+"_AUDIT.json"),report)
    print("Reconstructed",len(detail),len(targets),report["max_prop_error"])


if __name__=="__main__":
    main(Path(sys.argv[1]))
