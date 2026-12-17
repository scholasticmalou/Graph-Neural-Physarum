"""Join X22 with sealed X20 rows and retain the same clustered estimands."""
from pathlib import Path
import csv
import numpy as np
import p2_x20_stats as parent
from p2_x20_stats import read, sha, T, ROOT, HERE, SIDES, PANELS

STEM="GENFP_MICRO_JOINT_READOUT_2026-12-16"
RUN=ROOT/"archive/micro_joint_20261216"
PRIOR=parent.RUN


def verify_training():
    gate=read(RUN/"gate.json")
    seal=read(RUN/"fit/sealed.json")
    checks=gate["lock"]
    assert checks["parent"]==sha(PRIOR/"release/complete.json")
    assert checks["spec"]==sha(RUN/(STEM+".md"))==sha(ROOT/"experiments/protocols"/(STEM+".md"))
    assert seal["lock"]["gate"]==sha(RUN/"gate.json") and seal["lock"]["model"]==checks
    for tag,h in (("model",checks["code"]),("gate",checks["gate"]),("fit",seal["lock"]["code"])):
        assert sha(HERE/f"p2_x22_{tag}.py")==sha(RUN/f"p2_x22_{tag}.py")==h
    for seed in ("0","1"):
        folder=RUN/"fit"/("joint"+seed)
        orig=PRIOR/"fit"/("direct"+seed)
        doc,base=read(folder/"done.json"),read(orig/"done.json")
        assert sha(folder/"done.json")==seal["jobs"][folder.name] and doc["stamp"]==seal["lock"]
        assert doc["model"]==sha(folder/"e24.pt") and doc["history"]==sha(folder/"history.json")
        assert doc["quota0"]==base["init"]!=doc["head"] and doc["execution"]!=doc["step0"]
        log,ref=[read(f/"history.json") for f in (folder,orig)]
        assert len(log)==192
        for a,b in zip(log,ref,strict=True):
            assert all(a[k]==b[k] for k in ("ids","event","damaged","step","lr"))
            assert a["cost"]["all_systems"]==a["cost"]["equilibria"]==128
            np.testing.assert_allclose(a["move"],np.asarray(a["alpha"])*a["planned"],atol=2e-12,rtol=0)
        for field in ("losses","slopes","theta","move","alpha","pressure"):
            np.testing.assert_allclose(log[0][field],ref[0][field],rtol=1e-7,atol=1.e-8)
        for epoch in range(24):
            batch=log[epoch*8:(epoch+1)*8]
            g=[a["gradients"] for a in batch]
            T["JOINT_TRAIN"].append(dict(seed=seed, epoch=epoch+1,
                seconds=sum(r["seconds"] for r in batch), fixes=sum(r["fixes"] for r in batch),
                loss=np.mean([r["losses"] for r in batch]), theta=np.mean([r["theta"] for r in batch]),
                alpha=np.mean([r["alpha"] for r in batch]), move=100*np.mean([r["move"] for r in batch]),
                quota_clips=sum(r["quota"]["clips"] for r in g), step_clips=sum(r["step"]["clips"] for r in g),
                alt_weight=sum(r["reweighted"] for r in g), min_cos=min(r["gradient_cos"] for r in g),
                reversed=sum(r["gradient_cos"]<0 for r in g), max_diff=max(r["gradient_diff"] for r in g),
                quota_norm=np.mean([r["quota"]["norm"] for r in g]), step_norm=np.mean([r["step"]["norm"] for r in g])))
    return seal


def joint():
    verify_training()
    proof=read(RUN/"release/complete.json")
    assert sha(RUN/"fit/sealed.json")==proof["lock"]["seal"] and len(proof["jobs"])==8
    assert sha(HERE/"p2_x22_eval.py")==sha(RUN/"p2_x22_eval.py")==proof["lock"]["code"]
    index={(r["seed"],r["batch"],r["side"],r["j"]):r for r in T["PATHS"] if r["arm"]=="direct"}
    ratio={(r["seed"],r["batch"],r["side"],r["j"]):r for r in T["PATHS"] if r["arm"]=="ratio10"}
    for seed in ("0","1"):
        doc=read(RUN/"fit"/("joint"+seed)/"done.json")
        for part in ("small","D","N","event"):
            name="joint"+seed+"_"+part
            file=RUN/"release"/(name+".json")
            assert sha(file)==proof["jobs"][name]
            info=read(file)
            assert info["head"]==doc["head"] and info["frozen"]==doc["fixed_at_eval"]
            assert info["hash"]==sha(file.with_suffix(".npz")) and info["lock"]==proof["lock"]
            prev=PRIOR/"release"/(name.replace("joint","direct")+".npz")
            with np.load(prev) as original, np.load(file.with_suffix(".npz")) as data:
                for block,item in info["fields"].items():
                    a={k.split("/")[1]:data[k] for k in data if k.startswith(block+"/")}
                    for k in ("x0","initial_s","initial_f"):
                        np.testing.assert_allclose(a[k],original[block+"/"+k],rtol=0,atol=2.e-12)
                    batch,side=block.rsplit("_",1)
                    n=item["n"]
                    o=a["ok"]
                    assert np.isfinite(a["power_t"]).all() and not item["calls"]["adjoints"]
                    u=(a["margin"][1:]-.02)/.02
                    debit=.02*np.logaddexp(0.,-u)
                    reward=1/(1+np.exp(-u))
                    later=1-reward
                    scale=1-(later[::-1].cumsum(0)[::-1]-later)/15
                    loss=(debit+1-reward*scale/(1+a["power_t"][1:]/a["power_t"][:1])).mean(0)
                    np.testing.assert_allclose(a["loss"],loss,rtol=1e-11,atol=1e-11)
                    for i in range(n):
                        prior=index[seed,batch,side,i]
                        assert (o[0,i]==bool(int(prior["states"][0])))
                    parent.record("joint",seed,block,item,a,ratio)
    assert len(T["COST"])==60 and len(T["PATHS"])==8493+894


def post_recovery():
    for panel in (*PANELS,"all"):
        for arm in ("ratio10","anchor","direct","joint"):
            for seed in ("all","0","1"):
                for side in SIDES:
                    group=[r for r in T["PATHS"] if r["arm"]==arm and r["side"]==side and
                          panel in (r["panel"],"all") and seed in ("all",r["seed"])]
                    n=len(group)
                    calc=lambda k: sum(int(r[k]) for r in group)
                    first=[int(r["first"]) for r in group if r["ever"]]
                    t15=first.count(15)
                    risk=[r for r in group if r["first"]<15]
                    through=[r for r in group if r["first"]<=10]
                    T["STAY"].append(dict(panel=panel,arm=arm,seed=seed,side=side,n=n,ever=calc("ever"),
                        end=calc("ok"),held=calc("held"),relapse=calc("ever")-calc("held"),
                        t15_first=t15,observed=len(risk),stay_observed=calc("held")-t15,
                        one_step_held=sum(int(r["states"][int(r["first"])+1]) for r in risk),
                        five_eligible=len(through),
                        five_held=sum("0" not in r["states"][int(r["first"])+1:int(r["first"])+6] for r in through),
                        total=np.mean([r["total"] for r in group]),net=np.mean([r["net"] for r in group]),
                        failed=calc("failed"),end_unmet=calc("unmet"),first_step=calc("ok1")))



def pair_followup():
    # Paired maintenance in a common risk window, conditional on both reaching it.
    paths={(r["arm"], r["seed"],r["batch"],r["j"]):r for r in T["PATHS"] if r["side"]=="event"}
    for panel in (*PANELS,"all"):
        for ref in ("direct","anchor","ratio10"):
            a=[r for r in paths.values() if r["arm"]=="joint" and panel in ("all",r["panel"])]
            b=[paths[ref,r["seed"],r["batch"],r["j"]] for r in a]
            for h in (1,5):
                pairs=[(u,v) for u,v in zip(a,b,strict=True) if max(u["first"],v["first"])<=15-h]
                def stable(r):
                    i=r["first"]+1
                    return "0" not in r["states"][i:i+h]
                assert all(u["graph"]==v["graph"] and int(u["occluded"])==int(v["occluded"])
                           for u,v in zip(a,b,strict=True))
                T["WINDOW"].append(dict(panel=panel,ref=ref,window=h,n=len(pairs),
                    joint=sum(stable(u) for u,v in pairs),base=sum(stable(v) for u,v in pairs),
                    gain=sum(stable(u) and not stable(v) for u,v in pairs),
                    loss=sum(not stable(u) and stable(v) for u,v in pairs)))


def cross():
    source=RUN/"cross"
    proof=read(source/"complete.json")
    assert proof["lock"]["evaluation"]==sha(RUN/"release/complete.json")
    assert proof["lock"]["code"]==sha(HERE/"p2_x22_cross.py")==sha(RUN/"p2_x22_cross.py")
    assert proof["lock"]["witnesses"]==sha(ROOT/"archive/micro_action_witness_20261215/replay/complete.json")
    cases={}
    for name,h in proof["jobs"].items():
        meta=source/(name+".json")
        data=meta.with_suffix(".csv")
        assert sha(meta)==h and read(meta)["csv"]==sha(data) and read(meta)["lock"]==proof["lock"]
        assert read(meta)["cost"]["equilibria"]==read(meta)["states"]*4
        with data.open(encoding="utf8",newline="") as fp:
            for row in csv.DictReader(fp):
                for k in ("theta","alpha","move","margin","gain","target","change"):
                    row[k]=float(row[k])
                for k in ("served","half"):
                    row[k]=int(row[k])
                assert row["served"]==(row["margin"]>=0)
                code=row["arm"]
                key=row["pair"],row["group"]
                assert code not in cases.setdefault(key,{})
                cases[key][code]=row
                T["REPLAY"].append(row)
    assert len(cases)==360 and len(T["REPLAY"])==1440
    with (ROOT/"results/GENFP_MICRO_ACTION_WITNESS_2026-12-15_STATES.csv").open(encoding="utf8",newline="") as fp:
        orig={(r["pair"],r["group"]):r for r in csv.DictReader(fp)}
    assert cases.keys()==orig.keys()
    for key,group in cases.items():
        ref=orig[key]
        for tag,r in group.items():
            assert all(r[k]==ref[k] for k in ("seed","j","t","batch","side","occluded","graph"))
            assert abs(r["theta"]-group[tag[0]+"0"]["theta"])<1e-12
            assert r["half"]==(r["served"] and r["gain"]>1e-8 and r["gain"]>=.5*max(group["00"]["gain"],0))
        for a,b in [("theta","quota"),("alpha","rate"),("move","tv"),("margin","margin"),("gain","gain")]:
            assert abs(group["00"][a]-float(ref[b]))<1e-8
    for side in ("event","N"):
        for group in ("first","stable"):
            for seed in ("all","0","1"):
                rows=[v for v in cases.values() if v["00"]["side"]==side and
                      v["00"]["group"]==group and seed in ("all",v["00"]["seed"])]
                for arm in ("00","10","01","11"):
                    old=[v["00"] for v in rows]
                    new=[v[arm] for v in rows]
                    paired=[(u,v) for u,v in zip(old,new) if u["gain"]>1e-8 and v["served"]]
                    T["SWAP"].append(dict(side=side,group=group,seed=seed,arm=arm,n=len(rows),
                        ok=sum(r["served"] for r in new),
                        benefit=sum(r["served"] and r["gain"]>1e-8 for r in new),
                        half=sum(r["half"] for r in new),positive_ok=len(paired),
                        retention=np.median([v["gain"]/u["gain"] for u,v in paired]) if paired else None,
                        theta=np.mean([r["theta"] for r in new]),alpha=np.mean([r["alpha"] for r in new]),
                        move=100*np.mean([r["move"] for r in new]),
                        less=sum(v["move"]<u["move"]-1e-12 for u,v in zip(old,new)),
                        up_less=sum(v["theta"]>u["theta"]+1.e-12 and v["move"]<u["move"]-1.e-12
                                    for u,v in zip(old,new))))
                for k in ("served","half"):
                    good=lambda v,c:v[c][k]
                    T["INTERACTION"].append(dict(side=side,group=group,seed=seed,metric=k,n=len(rows),
                        change=sum(good(r,"11")-good(r,"00") for r in rows),
                        only_joint=sum(good(r,"11") and not any(good(r,c) for c in ("00","01","10")) for r in rows),
                        both_fail=sum(not good(r,"11") and any(good(r,c) for c in ("01","10")) for r in rows),
                        interaction=sum(good(r,"11")-good(r,"01")-good(r,"10")+good(r,"00") for r in rows)))


def summary():
    for a in ("ratio10","anchor","direct","joint"):
        for s in ("all","0","1"):
            rows=[r for r in T["VERDICT"] if r["arm"]==a and r["seed"]==s]
            assert len(rows)==4
            fields=("n","T1","T15","D","N","events","rescue1","rescue5","ever","end","held","win")
            row={k:sum(v[k] for v in rows) for k in fields}
            assert row["n"]==(224 if s=="all" else 112)
            if a=="direct" and s=="all":
                assert [row[k] for k in ("T1","T15","end","held")]==[213,184,338,257]
            T["SUMMARY"].append(dict(arm=a,seed=s,**row,relapse=row["ever"]-row["held"]))
    for row in T["SUMMARY"]:
        if row["seed"]=="all":
            print(row)
    print(T["GATES"])


if __name__=="__main__":
    parent.collect()
    for key in ("TRAIN","SIGNAL"):
        for r in T[key]:
            r["arm"]="direct"
    joint()
    parent.NEW=("direct","joint")
    parent.ARMS=(*parent.ARMS,"joint")
    parent.STEM=STEM
    parent.analyze()
    parent.verify()
    post_recovery()
    pair_followup()
    if (RUN / "cross/complete.json").exists():
        cross()
    summary()
    parent.export(RUN/"report")
