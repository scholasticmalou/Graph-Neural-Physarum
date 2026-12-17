"""Retrospective crossed substitution of common margin and between-action contrast."""
from p2_assess_pair_report import (np, sys, Path, value, vec, data, table, dump, sha, read,
                                   NAME, ROOT, TIE, identity, MODELS, defaultdict)


PLAN=ROOT/"experiments/protocols"/(NAME.replace("ASSESS","ASSESS_SPLIT")+".md")
TAGS=("approx","level","contrast","both")


def select(c,d,hold,a,b):
    # Evaluate the exact same lexicographic key by hand, before graph aggregation.
    x,y=c-d,c+d
    for left,right in ((max(-x.min(),0),max(-y.min(),0)),
                       (max(0,(hold-x).max()),max(0,(hold-y).max())),(a,b)):
        if abs(left-right)>TIE:
            return int(right<left)
    return 0


def diagnose(rows,targets):
    out=[]
    for v in rows:
        k=identity(v)
        objs=targets[k]
        goal=vec(objs,"reserve")
        true=vec(objs,"actual_A"),vec(objs,"actual_B")
        approx=vec(objs,"Pair_A"),vec(objs,"Pair_B")
        tc,ac=[(a+b)*.5 for a,b in (true,approx)]
        td,ad=[(b-a)*.5 for a,b in (true,approx)]
        crossed=[select(a,b,goal,float(v["UA"]),float(v["UB"])) for a,b in
                 ((ac,ad),(tc,ad),(ac,td),(tc,td))]
        assert crossed[0]==int(v["Pair"]) and crossed[3]==int(v["TrueService"])
        w=true[0]<=min(true[0])+TIE
        name=["label","policy","split","idx","t","graph","edge","class","zero_tie",
              "powerA","powerB","power_absA","power_absB","okA","okB","gapA","gapB","cohort70"]
        out.append(dict(**{q:v[q] for q in name},**dict(zip(TAGS,crossed)),
                   c_est=ac[w].mean(),d_est=ad[w].mean(),c_true=tc[w].mean(),d_true=td[w].mean(),
                   c_error=abs(ac[w]-tc[w]).mean(),d_error=abs(ad[w]-td[w]).mean()))
    return out


def counts(rows):
    out=[]
    for pol in ("z","p"):
        for rule in ("all","h","sq",*MODELS):
            use=[r for r in rows if r["policy"]==pol and rule in ("all",r["label"],r["label"][:-1])]
            both=np.array([r["class"]=="both" for r in use])
            save=np.array([r["class"]=="Bonly" for r in use])
            harm=np.array([r["class"]=="Aonly" for r in use])
            zero=vec(use,"zero_tie").astype(bool)&save
            price=np.log(vec(use,"powerB")/vec(use,"powerA"))
            for name in TAGS:
                b=vec(use,name).astype(bool)
                choose0=vec(use,"approx").astype(bool)
                count=lambda mask:int(mask.sum())
                out.append(dict(policy=pol,group=rule,mode=name,n=len(use),
                     b_only=count(save),a_only=count(harm),safe_both=count(both),
                     avoid=count(b&save),new=count(b&harm),net=count(b&save)-count(b&harm),
                     newly_right=count(save&~choose0&b),lost_right=count(save&choose0&~b),
                     zero=count(zero),catch_zero=count(zero&b),choose_when_safe=count(b&both),
                     pctA=100*np.expm1((price*b)[both].mean()),
                     truth_case=count(b&vec(use,"cohort70").astype(bool))))
    return out


def overlap(rows):
    comp=[]
    for policy in ("z","p"):
        for rule in ("all",*MODELS):
            subset=[v for v in rows if v["policy"]==policy and rule in (v["label"],"all")]
            for scope in ("miss","zero","b_only","safe"):
                yes=lambda v:v["class"]=="Bonly"
                if scope=="zero":
                    sub=[r for r in subset if yes(r) and value(r,"zero_tie")]
                elif scope=="miss":
                    sub=[r for r in subset if yes(r) and not r["approx"]]
                elif scope=="b_only":
                    sub=[r for r in subset if yes(r)]
                else:
                    sub=[r for r in subset if r["class"]=="both"]
                a,b=vec(sub,"level")>0,vec(sub,"contrast")>0
                record=dict(policy=policy,group=rule,scope=scope,n=len(sub),
                        level_only=sum(a&~b),contrast_only=sum(~a&b),both_individually=sum(a&b),neither=sum(~a&~b),
                        c_mae=vec(sub,"c_error").mean(),d_mae=vec(sub,"d_error").mean(),
                        **{q:np.median(vec(sub,q)) for q in ("c_est","c_true","d_est","d_true")})
                comp.append(record)
    return comp


def uncertainty(rows):
    setup=read(ROOT/"archive/micro_learn_20261215/finished.json")["setup"]
    ids=sorted(set(setup["id_24"]["keys"]+setup["ood_42"]["keys"]))
    assert len(ids)==40
    weights=np.random.default_rng(1214).multinomial(40,np.ones(40)/40,size=5000)
    weights=np.vstack([np.ones(40),weights])
    out=[]
    for p in ("z","p"):
        sets=[r for r in rows if r["policy"]==p]
        link=np.array([ids.index(v["graph"]) for v in sets])
        total=lambda v:weights@np.bincount(link,weights=v,minlength=40)
        benef=vec(sets,"okB")-vec(sets,"okA")
        can=benef>0
        n=total(np.ones_like(benef))
        nc=total(can)
        val={t:vec(sets,t)*benef for t in TAGS}
        changes=dict(level=val["level"]-val["approx"],contrast=val["contrast"]-val["approx"],
                interaction=val["both"]-val["level"]-val["contrast"]+val["approx"],
                level_minus_contrast=val["level"]-val["contrast"])
        for tag,x in changes.items():
            for term,q in (("net_pp",total(x)/n),("b_only_pp",total(x*can)/nc)):
                lo,hi=np.quantile(100*q[1:],[.025,.975])
                out.append(dict(policy=p,contrast=tag,metric=term,value=100*q[0],lo=lo,hi=hi))
    return out


if __name__=="__main__":
    source,report,dest=map(Path,sys.argv[1:])
    check=report/(NAME+"_CHECK.json")
    audit=source/(NAME+"_AUDIT.json")
    assert sha(audit)==read(check)["source"]
    for grp,k,stamp in ((source,"TARGETS",audit),(report,"MATCHED",check)):
        fname=NAME+"_"+k+".csv"
        assert sha(grp/fname)==read(stamp)["files"][fname]
    targets=defaultdict(list)
    for row in data(source,"TARGETS"):
        targets[identity(row)].append(row)
    items=diagnose(data(report,"MATCHED"),targets)
    assert len(items)==len(targets)==4072
    dest.mkdir(exist_ok=False)
    for tag,ls in (("SPLIT_CASES",items),("SPLIT",counts(items)),("OVERLAP",overlap(items)),
                   ("SPLIT_CI",uncertainty(items))):
        table(dest,tag,ls)
    dump(dest/(NAME+"_SPLIT_CHECK.json"),dict(code=sha(Path(__file__)),plan=sha(PLAN),data=sha(check),
         files={p.name:sha(p) for p in sorted(dest.glob("*.csv"))}))
    print("SPLIT",len(items))
