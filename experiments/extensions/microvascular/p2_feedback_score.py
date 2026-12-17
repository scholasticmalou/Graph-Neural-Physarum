"""Read-only X9a, reconstruct the causal signal and score sealed X8 choices on the same cases."""
from p2_assess_pair_tables import BASE as X8, ROOT, HERE, TOL, RESERVE, sha, read, choose, terms
from pathlib import Path
import csv
import json
import sys
import numpy as np

OUT=ROOT/"archive/micro_feedback_20261215"
STEM="GENFP_MICRO_FEEDBACK_2026-12-15"
RULES=("pair","err","mean","roll","flip")
LABELS=("h0","h1","sq0","sq1")


def save(p,record):
    with p.open("x",encoding="utf8") as f:
        json.dump(record,f,allow_nan=False,indent=1,default=lambda v:v.item())


def table(folder,tag,rows):
    with (folder/(STEM+"_"+tag+".csv")).open("x",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def signature():
    receipt=read(OUT/"past.json")
    assert receipt["source"]==sha(X8/"choices.json")=="42a74e42867ce752f7381d95517ac8441a8c163930281ba86af2346a0c97cfaa"
    assert sha(X8/"truth.json")=="4756d20485b3445ac94c8e401c0dbac0bc13d6b3f4cf4c331de0859fee2f7203"
    assert receipt["code"]==sha(HERE/"p2_feedback_frozen.py")
    assert receipt["plan"]==sha(ROOT/"experiments/protocols"/(STEM+".md"))
    inputs=read(X8/"choices.json")["runs"]
    audits=read(X8/"truth.json")["complete"]
    for key,part in receipt["items"].items():
        assert part["sha"]==sha(OUT/(key+"_past.npz"))
        assert part["choice"]==inputs[key]["choice"]==sha(X8/(key+"_choice.npz"))
        assert part["source"]==audits[key]["source"]
        assert audits[key]["file"]==sha(X8/(key+"_audit.npz"))
    return receipt,inputs


def fields(slot,meta,ref):
    old,history,truth=[np.load(f) for f in (X8/(slot+"_choice.npz"),OUT/(slot+"_past.npz"),
                                           X8/(slot+"_audit.npz"))]
    cap=old["cap"]
    i,t=old["index"],old["t"]
    np.testing.assert_array_equal(i,history["index"])
    np.testing.assert_array_equal(t,history["time"])
    n=len(t)
    tr=truth["flow"]
    prior=history["prior"]
    floor=old["floor"]
    norm=np.maximum(.1,floor)
    u=lambda q:np.where(cap[:,None],(np.abs(q)-floor[:,None]+TOL)/norm[:,None],0.)
    actual=u(tr)
    est=u(old["q_pair"])
    true_c=actual.mean(1)
    reserve=np.clip(old["m0"][:,None],0.,RESERVE)
    safe=actual.min(-1)>=0.
    p=truth["actual"]
    e=np.where(cap,(abs(old["q"])-abs(prior))/norm,0.)
    np.testing.assert_allclose(e,history["correction_err"],atol=1.e-13)
    join=np.flatnonzero(~history["first"])
    j=int(meta["policy"]=="z")
    np.testing.assert_allclose(prior[join],old["q_pair"][join-1,j],atol=1.e-9,rtol=0)
    np.testing.assert_allclose(old["q"][join],tr[join-1,j],atol=1.e-9,rtol=0)
    effect={}
    true_w=np.argmin(np.where(cap,actual[:,0],np.inf),axis=1)
    take=lambda arr:arr[np.arange(n),true_w]
    for name in RULES:
        err=history["correction_"+name]
        w=est+err[:,None]
        g,b=terms(w,reserve)
        select=choose(g,b,old["cost"])
        np.testing.assert_array_equal(select,history["take_"+name])
        if name=="pair":
            np.testing.assert_array_equal(select,old["use_Pair"])
        residual=w.mean(1)-true_c
        effect[name]=select.astype(int)
        effect[name+"_c"]=take(residual)
        effect[name+"_sum"]=abs(residual).sum(1)
        effect[name+"_delta"]=take(err)
        effect[name+"_tie"]=(b.max(-1)<=1.e-12)
    obs=[];cert=[]
    for r in range(n):
        case=ref[meta["label"],meta["policy"],meta["split"],int(i[r]),int(t[r])]
        okA,okB=safe[r]
        assert okA==(case["okA"]=="True") and okB==(case["okB"]=="True")
        assert int(case["Pair"])==effect["pair"][r]
        row=dict(label=meta["label"],policy=meta["policy"],split=meta["split"],idx=i[r],t=t[r],
                 graph=case["graph"],edge=case["edge"],first=history["first"][r],okA=okA,okB=okB,
                 price=np.log(p[r,1]/p[r,0]),n_target=int(cap[r].sum()),worst=int(true_w[r]),
                 actual_c=take(true_c)[r],old70=case["cohort70"]=="True",
                 **{k:v[r] for k,v in effect.items()})
        row["zero_miss"]=bool(okB and not okA and row["pair_tie"] and not row["pair"])
        obs.append(row)

    if not j:
        bad=(~safe)
        for tag,src in (("original",old),("residual",history)):
            state=src["cert_status" if tag=="original" else "cert_state"]
            good=src["cert_good" if tag=="original" else "cert_sure"]
            fail=src["cert_bad"]
            all_safe=(state==1)
            all_fail=(state==-1)
            feasible=((all_safe[:,0]&all_fail[:,1])|(all_safe[:,1]&all_fail[:,0])|(all_safe.all(1)))
            assert (old["cert_upper"][:,0]<old["cert_lower"][:,1]).all()
            choose_a=(all_safe[:,0]&all_fail[:,1])|all_safe.all(1)
            incorrect=feasible&np.where(choose_a,~safe[:,0]&safe[:,1],safe[:,0])
            cert.append(dict(label=meta["label"],split=meta["split"],kind=tag,n=n,
                 targets=2*cap.sum(),target_safe=good.sum(),target_fail=fail.sum(),
                 target_errors=((good&(actual<0))|(fail&(actual>=0))).sum(),
                 candidate_safe=all_safe.sum(),candidate_fail=all_fail.sum(),
                 invalid=((all_safe&bad)|(all_fail&safe)).sum(),ordered=feasible.sum(),
                 errors=incorrect.sum(),radii=np.where(cap[:,None],src["cert_radius"]/norm[:,None],0).sum()))
    old.close();history.close();truth.close()
    return obs,cert


def analyze(obs):
    summary=[]
    interval=[]
    setup=read(ROOT/"archive/micro_learn_20261215/finished.json")["setup"]
    graphs=sorted(set(setup["id_24"]["keys"]+setup["ood_42"]["keys"]))
    W=np.random.default_rng(1214).multinomial(40,np.full(40,1./40),size=5000)
    for pol in ("p","z"):
        for lab in ("all","h","sq",*LABELS):
            rows=[v for v in obs if v["policy"]==pol and lab in ("all",v["label"][:-1],v["label"])]
            col=lambda k:np.array([x[k] for x in rows])
            a,b=col("okA"),col("okB")
            only=b&~a
            harm=a&~b
            ok=a&b
            zero=col("zero_miss")
            idx=np.array([graphs.index(g) for g in col("graph")])
            cluster=lambda x:W@np.bincount(idx,weights=x,minlength=40)
            for tag in RULES:
                use=col(tag)
                c=col(tag+"_c")
                for sub,select in (("all",np.ones(len(a),bool)),("id",col("split")=="event_id_24"),
                                   ("ood",col("split")=="event_ood_42"),("first",col("first")),("later",~col("first"))):
                    def m(x,mask):
                        pick=x[select&mask]
                        return pick.mean() if len(pick) else None
                    rescued=int(use[select&only].sum())
                    new=int(use[select&harm].sum())
                    gap=col("price")
                    summary.append(dict(policy=pol,group=lab,part=sub,rule=tag,n=select.sum(),
                        switched=use[select].sum(),only_B=only[select].sum(),only_A=harm[select].sum(),
                        avoid=rescued,new=new,net=rescued-new,fail=(~a[select]).sum()-rescued+new,
                        zeros=zero[select].sum(),save_zero=use[select&zero].sum(),
                        zeros_left=col(tag+"_tie")[select&zero].sum(),both=ok[select].sum(),
                        mae_zero=m(abs(c),zero),mae_only=m(abs(c),only),
                        bias_zero=m(c,zero),mae_all=col(tag+"_sum")[select].sum()/col("n_target")[select].sum(),
                        pctA=100*np.expm1(m(gap*use,ok)),pctB=100*np.expm1(m(gap*(use-1),ok))))
            def ci(name,measure,stat,mask):
                vals=cluster(stat*mask);n=cluster(mask)
                dif=vals[n>0]/n[n>0]
                interval.append(dict(policy=pol,group=lab,reference=name,metric=measure,
                           value=stat[mask].mean(),lo=np.quantile(dif,.025),hi=np.quantile(dif,.975),
                           valid=len(dif)))
            for ref in ("pair","mean","roll","flip"):
                delta=col("err")-col(ref)
                ci(ref,"net_pp",100*delta*(only.astype(float)-harm),np.ones(len(a),bool))
                ci(ref,"zero_mae",abs(col("err_c"))-abs(col(ref+"_c")),zero)
                ci(ref,"price_log_pp",100*delta*col("price"),ok)
    return summary,interval


def main(dest):
    receipt,inputs=signature()
    assert sha(OUT/"past.json")=="66ffaa9414aa8a0289ab0b8a281d3f951df2c4561260d3c4f8b4878caf77f5dd"
    src=X8/"final_tables/GENFP_MICRO_ASSESS_2026-12-15_CASES.csv"
    assert sha(src)==read(X8/"final_tables/GENFP_MICRO_ASSESS_2026-12-15_AUDIT.json")["files"][src.name]
    with src.open(encoding="utf8",newline="") as fp:
        ref={(r["label"],r["policy"],r["split"],int(r["idx"]),int(r["t"])):r for r in csv.DictReader(fp)}
    obs=[];cert=[]
    for k,meta in inputs.items():
        ab,b=fields(k,meta,ref)
        obs+=ab
        cert+=b
    assert len(obs)==len(ref)==4072
    summary,ci=analyze(obs)
    select=lambda p,tag:next(q for q in summary if (q["group"],q["part"],q["policy"],q["rule"])==
                            ("all","all",p,tag))
    base,current=select("p","pair"),select("p","err")
    assert base["net"]==38 and base["zeros"]==75 and select("z","pair")["net"]==27
    checks=dict(primary=current["net"]>38,transfer=select("z","err")["net"]>=27,
                rescued=current["save_zero"]>0,level=current["mae_zero"]<base["mae_zero"])
    dest.mkdir(exist_ok=False)
    for name,ls in (("CASES",obs),("METRICS",summary),("CI",ci),("RESIDUAL",cert)):
        table(dest,name,ls)
    gate=dict(allowed=all(checks.values()),checks=checks,code=sha(Path(__file__)),
            plan=receipt["plan"],past=sha(OUT/"past.json"),total=len(obs),solves=0,
            files={p.name:sha(p) for p in sorted(dest.glob("*.csv"))})
    save(dest/(STEM+"_GATE.json"),gate)
    for p in ("p","z"):
        for k in RULES:
            r=select(p,k)
            print(p,k,*(round(float(r[u]),5) for u in "switched avoid new net save_zero mae_zero mae_only mae_all pctA".split()))
    print("GATE",checks,gate["allowed"],sha(dest/(STEM+"_GATE.json")))


if __name__=="__main__":
    main(Path(sys.argv[1]))
