"""Post-seal comparisons of observed choices. No new evaluation, update or equilibrium."""
from p2_coordination_verify import (BASE, DEST, REPORT, STEM, entries, read, write, sha,
                                    SYN, np, Path, json)


def opportunity():
    items=[]
    for rule in ("h","sq"):
        for seed in (0,1):
            tag=rule+str(seed)
            name=BASE/"release"/("eval_"+tag+".npz")
            assert sha(name)==read(name.with_suffix(".json"))["compact"]
            with np.load(name) as a:
                for part in SYN:
                    for side in ("D","N"):
                        get=lambda v,k:a[v+"_"+part+"_"+side+"/"+k]
                        for mode in ("loss","err","gru"):
                            for field in ("x0","initial_s","initial_f"):
                                assert np.array_equal(get("old",field),get(mode,field))
                            shares=lambda key:get(key,"power_t")[1]/get(key,"power_t")[0]-1.
                            p,q=shares("old"),shares(mode)
                            low=get("old","margin")[1]
                            own=get(mode,"margin")[1]
                            assert np.array_equal(get(mode,"err_abs")[0],np.zeros_like(q))
                            np.testing.assert_allclose(get(mode,"theta")[0],get(mode,"clear_e")[0],
                                                       rtol=0,atol=1.e-12)
                            end=get(mode,"ok")[-1]&(get(mode,"power_t")[-1]<get(mode,"power_t")[0]*(1-1.e-8))
                            for j in range(len(q)):
                                items.append(dict(arm=mode+"_"+rule,seed=seed,side=side,part=part,index=j,
                                      old_dose=get("old","theta")[0,j],theta=get(mode,"theta")[0,j],
                                      no_h=get(mode,"clear_h")[0,j],old_pct=100*p[j],pct=100*q[j],
                                      old_slack=low[j],slack=own[j],later=int(end[j])))
    out=[]
    for key in sorted(set(v["arm"] for v in items)):
        for side in ("D","N"):
            for seed in (0,1,"all"):
                rr=[v for v in items if v["arm"]==key and v["side"]==side and seed in ("all",v["seed"])]
                a=lambda f:np.array([v[f] for v in rr])
                fail=(a("pct")>=-1.e-6)|(a("slack")<0)
                out.append(dict(arm=key,side=side,seed=seed,n=len(rr),
                         critical=(a("slack")<0).sum(),fail=fail.sum(),later=a("later")[fail].sum(),
                         old_strictly_lower=(a("old_pct")<a("pct")).sum(),old_min_slack=a("old_slack").min(),
                         min_slack=a("slack").min(),avg_theta=a("theta").mean(),avg_old=a("old_dose").mean(),
                         suppressed=(a("theta")<a("no_h")-1.e-12).sum(),med_pct=np.median(a("pct")),
                         max_pct=a("pct").max(),mean_diff=(a("pct")-a("old_pct")).mean()))
    return out,items


def branch():
    results=[]
    for pol in ("p","z"):
        allp=[r for r in entries("COMMON") if r["policy"]==pol]
        for arm in ("err_h","err_sq","gru_h","gru_sq"):
            for s in ("0","1","all"):
                current=[r for r in allp if r["arm"]==arm and s in (r["seed"],"all")]
                for group in ("all","safe","protect","opposite","neither","zero"):
                    target=[r for r in current if group in ("all",r["group"]) or (group=="zero" and r["zero"]=="1")]
                    if not target:
                        continue
                    record=dict(arm=arm,policy=pol,seed=s,group=group,n=len(target))
                    q=lambda name:np.array([float(r[name]) for r in target])
                    logit=lambda v:np.log(v)-np.log1p(-v)
                    for key in ("e","h"):
                        signal=logit(q("dose"))-logit(q("clear_"+key))
                        rms=np.mean(signal**2)
                        record.update({key+"_abs":np.mean(abs(signal)),key+"_neg":int(sum(signal<-1.e-10)),
                            key+"_share":signal.mean()**2/rms if rms>1.e-18 else None,
                            key+"_avg":signal.mean(),key+"_sd":signal.std()})
                    results.append(record)
    return results


if __name__=="__main__":
    receipt=read(REPORT/(STEM+"_AUDIT.json"))
    assert all(sha(REPORT/q)==v for q,v in receipt["files"].items())
    DEST.mkdir(exist_ok=False)
    summary,detail=opportunity()
    write("FIRST",summary)
    write("FIRST_CASES",detail)
    write("LOGITS",branch())
    with (DEST/(STEM+"_MECHANISM.json")).open("x",encoding="utf8") as f:
        json.dump(dict(script=sha(Path(__file__)),audit=sha(REPORT/(STEM+"_AUDIT.json")),
                   files={q.name:sha(q) for q in DEST.glob("*.csv")}),f,indent=1)
    print("CONFIRMED",len(detail))
