"""Paired decision accounting for X8. Evaluation only; no fitted parameters."""
from p2_assess_pair_tables import (np, Path, sys, csv, sha, read, dump, table, NAME, MODELS,
                                   HERE, ROOT, RECEIPT, PUBLIC, OFFLINE, RESERVE, TIE)
from collections import defaultdict


MATCH=("Random","StateRank","ChordRank","PairRank")
ALL=PUBLIC+OFFLINE+MATCH
ORDER=ROOT/"experiments/protocols"/(NAME.replace("ASSESS","ASSESS_ORDER")+".md")


def data(root,tag):
    with (root/(NAME+"_"+tag+".csv")).open(encoding="utf8",newline="") as f:
        yield from csv.DictReader(f)


def identity(r):
    return (r["label"],r["policy"],r["split"],r["idx"],r["t"])


def value(r,k):
    u=r[k]
    if u in ("True","False"):
        return float(u=="True")
    return float(u)


def vec(rows,key):
    return np.array([value(r,key) for r in rows])


def divide(a,b):
    return a/b if b else None


def ranks(a,count):
    if count==0:
        return np.zeros_like(a)
    cut=np.sort(a)[-count]
    tied=abs(a-cut)<=TIE
    front=(a>cut+TIE)
    z=front+tied*((count-front.sum())/tied.sum())
    assert abs(z.sum()-count)<1.e-9 and (z>=0.).all() and (z<=1.).all()
    return z


def same_target(folder,rows):
    cells=defaultdict(list)
    for r in data(folder,"TARGETS"):
        cells[identity(r)].append(r)
    items=[]
    for row in rows:
        r=cells[identity(row)]
        assert len({x["target"] for x in r})==len(r)
        weak=lambda v:v<=v.min()+TIE
        initial=vec(r,"initial")
        assert abs(initial.min()-float(row["min_now"]))<1.e-10
        x=vec(r,"actual_A")
        y=vec(r,"actual_B")
        if not value(row,"okA") and value(row,"okB"):
            status="Bonly"
            ref=weak(x)
        elif value(row,"okA") and not value(row,"okB"):
            status="Aonly"
            ref=weak(y)
        elif value(row,"okA") and value(row,"okB"):
            status="both"
            ref=weak(x)
        else:
            status="neither"
            ref=weak(x)
        row["zero_tie"]=all(abs(value(row,"Pair_"+q))<=TIE for q in ("bA","bB","gA","gB"))
        row["class"]=status
        row["StateRank_score"]=-float(initial.min())
        for mode in ("Direct","Chord","Pair"):
            a=vec(r,mode+"_A")
            b=vec(r,mode+"_B")
            gap=b-a
            score=np.mean(np.logaddexp(0.,-a/RESERVE)-np.logaddexp(0.,-b/RESERVE))
            row[mode+"Rank_score"]=score
            if mode=="Pair":
                row["pair_emergency"]=float(a.min())
            for source,subset in (("diagnostic",ref),("current",weak(initial)),("account_a",weak(a))):
                v=identity(row)
                actual=(y-x)[subset].mean()
                estimate=gap[subset].mean()
                pulse=lambda w:int(w>TIE)-int(w<-TIE)
                items.append(dict(label=v[0],policy=v[1],split=v[2],idx=v[3],t=v[4],graph=row["graph"],
                         task=status,mode=mode,source=source,tie=row["zero_tie"],choice=int(row[mode]),
                         ids=";".join(t["target"] for t,z in zip(r,subset) if z),
                         hit=(subset&ref).any(),actual=actual,estimate=estimate,
                         true_sign=pulse(actual),est_sign=pulse(estimate),mA=a[subset].mean(),mB=b[subset].mean(),
                         actual_A=x[subset].mean(),actual_B=y[subset].mean()))
    assert len(rows)==len(cells)==4072
    parts=defaultdict(list)
    for r in rows:
        parts[identity(r)[:3]].append(r)
    assert len(parts)==16
    for part in parts.values():
        k=int(vec(part,"Pair").sum())
        for key in MATCH:
            score=(np.full(len(part),k/len(part)) if key=="Random" else ranks(vec(part,key+"_score"),k))
            for r,s in zip(part,score,strict=True):
                r[key]=s
    return items


def directional(probes):
    groups=defaultdict(list)
    for r in probes:
        for band in (r["task"],"zero_miss" if r["task"]=="Bonly" and r["tie"] else None):
            if band:
                for group in ("all",r["label"]):
                    groups[r["policy"],group,band,r["mode"],r["source"]].append(r)
    result=[]
    for (policy,label,band,kind,region),arr in groups.items():
        pred=vec(arr,"est_sign")
        truth=vec(arr,"true_sign")
        result.append(dict(policy=policy,label=label,band=band,kind=kind,region=region,n=len(arr),
              hit=vec(arr,"hit").sum(),positive=(pred>0).sum(),negative=(pred<0).sum(),
              zero=(pred==0).sum(),correct=((pred==truth)&(truth!=0)).sum(),
              truth_positive=(truth>0).sum(),truth_negative=(truth<0).sum(),
              est_median=np.median(vec(arr,"estimate")),actual_median=np.median(vec(arr,"actual")),
              mae=np.abs(vec(arr,"estimate")-vec(arr,"actual")).mean()))
    return result


def population(rows):
    a,b=[vec(rows,"ok"+s).astype(bool) for s in ("A","B")]
    pa,pb=[vec(rows,"power"+s) for s in ("A","B")]
    ma,mb=[vec(rows,"move"+s) for s in ("A","B")]
    ga,gb=[vec(rows,"gap"+s) for s in ("A","B")]
    assert (pb>pa).all()
    assert (vec(rows,"UA")<vec(rows,"UB")).all()
    assert not any(vec(rows,"Power"))
    assert np.array_equal(vec(rows,"Pair"),vec(rows,"TruePower"))
    assert np.array_equal(vec(rows,"Exact"),vec(rows,"TrueService"))
    both=a&b
    neither=~a&~b
    possible=~a&b
    harm=a&~b
    change=np.log(pb/pa)
    risks=vec(rows,"cohort70").astype(bool)
    prices=np.array([vec(rows,"power_abs"+i) for i in ("A","B")])
    extra=prices[1]-prices[0]
    cuts=vec(rows,"min_now")<=RESERVE
    out={}
    for tag in ALL:
        choose=vec(rows,tag)
        out[tag]=dict(n=np.ones(len(a)),select=choose,A_loss=~a,B_loss=~b,only_B=possible,
             only_A=harm,both=both,neither=neither,avoided=possible*choose,
             new=harm*choose,net=(possible*choose-harm*choose),error=possible*(1-choose)+harm*choose,
             failure=neither+possible*(1-choose)+harm*choose,matched=both*choose,
             thin=possible*cuts*choose,outside=possible*(~cuts)*choose,known70=choose*risks,
             zero_miss=vec(rows,"zero_tie")*possible*(1-choose),missed=possible*(1-choose),
             dose=ma+(mb-ma)*choose,both_fail_gap=(ga+(gb-ga)*choose)*neither,
             gap=ga+(gb-ga)*choose,power_over_A=change*choose*both,
             power_over_B=-change*(1-choose)*both,available=extra*both,
             saved=(1-choose)*extra*both,objective=(prices[0]+choose*extra)*both,
             spent=(pa+(pb-pa)*choose)*both,cost_reversal=(pb>1)*both*choose*(pa<=1))
    return out


def summarize(pop,k,sub):
    a={name:float(col[sub].sum()) for name,col in pop[k].items()}
    a["pctA"]=100*np.expm1(a["power_over_A"]/a["both"]) if a["both"] else None
    a["pctB"]=100*np.expm1(a["power_over_B"]/a["both"]) if a["both"] else None
    a["retained"]=divide(a["saved"],a["available"])
    a["gap_neither"]=divide(a["both_fail_gap"],a["neither"])
    a["mean_power_nw"]=divide(a["objective"],a["both"])
    a["mean_gap"]=a["gap"]/a["n"]
    a["move_pct"]=100*a["dose"]/a["n"]
    return a


def stratify(rows,pop):
    result=[]
    side=np.array([r["split"] for r in rows])
    rule=np.array([r["label"] for r in rows])
    pol=np.array([r["policy"] for r in rows])
    first=vec(rows,"first").astype(bool)
    for p in ("z","p"):
        for model in ("all","h","sq",*MODELS):
            for scope in ("all","id","ood","first","later"):
                agree=np.array([j==model or j[:-1]==model or model=="all" for j in rule])
                live={"all":True,"id":side=="event_id_24","ood":side=="event_ood_42",
                      "first":first,"later":~first}[scope]
                ix=(p==pol)&agree&live
                for tag in ALL:
                    r=summarize(pop,tag,ix)
                    assert abs(r["failure"]+r["net"]-r["A_loss"])<1.e-9
                    assert abs(r["error"]+r["neither"]-r["failure"])<1.e-9
                    result.append(dict(policy=p,group=model,scope=scope,rule=tag,**r))
    return result


def bootstrap(rows,pop):
    source=ROOT/"archive/micro_learn_20261215/finished.json"
    assert sha(source)=="32d05957a55d65ef6afdec3ecdc13cb4a459730ed75fe47b0994653dfe7adb3f"
    panels=read(source)["setup"]
    graphs=sorted(set(panels["id_24"]["keys"]+panels["ood_42"]["keys"]))
    assert len(graphs)==40
    draws=np.random.default_rng(1214).multinomial(40,[1/40]*40,size=5000)
    weights=np.vstack((np.ones(40),draws))
    output=[]
    for pol in ("p","z"):
        for group in ("all","h","sq"):
            mask=np.array([r["policy"]==pol and group in ("all",r["label"][:-1]) for r in rows])
            cluster=np.array([graphs.index(r["graph"]) for r in rows])
            aggregate=lambda u:weights@np.bincount(cluster,weights=mask*u,minlength=40)
            n=aggregate(pop["A"]["n"])
            common=aggregate(pop["A"]["both"])
            for first,second in (("Pair","A"),("Pair","B"),("Pair","State"),("Pair","Chord"),
                               ("Pair","Direct"),("Pair","Floor"),("Pair","Random"),
                               ("Chord","A"),("Chord","B"),("State","A"),("Exact","A"),
                               ("PairRank","Pair"),("PairRank","StateRank"),("PairRank","ChordRank"),
                               ("StateRank","Pair"),("PairRank","Random"),("ChordRank","Pair")):
                left,right=pop[first],pop[second]
                effect=lambda k:aggregate(left[k]-right[k])
                metrics=dict(safer_pp=100*effect("net")/n,power_pct=100*np.expm1(effect("power_over_A")/common),
                    gap=effect("gap")/n,turnover_pp=100*effect("dose")/n)
                for field,values in metrics.items():
                    assert np.isfinite(values).all()
                    output.append(dict(policy=pol,group=group,a=first,b=second,metric=field,
                                    value=values[0],lo=np.quantile(values[1:],.025),hi=np.quantile(values[1:],.975)))
    return output


def main(source,dest):
    audit=source/(NAME+"_AUDIT.json")
    receipt=read(audit)
    assert sha(RECEIPT)==receipt["source"] and sha(HERE/"p2_assess_pair_tables.py")==receipt["code"]
    assert all(sha(source/p)==v for p,v in receipt["files"].items())
    rows=list(data(source,"CASES"))
    shots=same_target(source,rows)
    series=population(rows)
    details=stratify(rows,series)
    out=dict(RESULTS=details,INTERVALS=bootstrap(rows,series),OBJECTS=directional(shots),MATCHED=rows,POSITIONS=shots)
    dest.mkdir(exist_ok=False)
    for k,v in out.items():
        table(dest,k,v)
    verified=dict(source=sha(audit),code=sha(Path(__file__)),supplement=sha(ORDER),
                files={p.name:sha(p) for p in sorted(dest.glob("*.csv"))})
    dump(dest/(NAME+"_CHECK.json"),verified)
    for r in details:
        if r["group"]=="all" and r["scope"]=="all":
            print(r["policy"],r["rule"],*(round(r[k],4) for k in ("select","avoided","new","failure","pctA","pctB")))


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
