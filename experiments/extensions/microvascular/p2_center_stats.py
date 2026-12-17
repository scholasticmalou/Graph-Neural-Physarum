"""X6 frozen contrasts. Run on the downloaded receipts and compact arrays only."""
from collections import defaultdict
from pathlib import Path
import csv
import sys

import numpy as np

from p2_center_lock import (OUT, STEM, JOBS, X5, X3, ROOT, HERE, TAGS, RULES, MODES,
                            frozen, prepare_design, sha, save, read)

TEST=("id_24","ood_42")
EVENTS=("event_id_24","event_ood_42")
START=1.e-12


def table(dest,k,items):
    with (dest/(STEM+"_"+k+".csv")).open("x",encoding="utf8",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)


def sigmoid(v):
    return np.exp(-np.logaddexp(-v,0.))


def status(ok):
    first=np.where(ok.any(-1),ok.argmax(-1),16)
    stay=np.where(ok.all(-1),0,16-(~ok)[...,::-1].argmax(-1))
    return first,stay,(first==stay)&(first<=15)


def effect(x,h):
    a=x[h]
    b=x[~h]
    assert a.size and b.size
    return dict(stable=len(a),fragile=len(b),up=int((a>START).sum()),down=int((b < -START).sum()),
        plus=a.mean(),minus=b.mean(),separation=a.mean()-b.mean(),rms=np.sqrt((x*x).mean()),
        opposed=bool(a.mean()>0>b.mean() and (a>START).mean()>.5 and (b< -START).mean()>.5))


def train_check(key,settings):
    rows,x,idx,earlier,vectors=prepare_design(key)
    pop=x[idx.flatten()]
    occ=rows[idx.flatten(),0]
    # Rebuild from per-trajectory basis and scores, not the saved coefficients.
    for fold,arm in settings["full"].items():
        R,G=arm["ref"],arm["train"]
        assert set(R).isdisjoint(G) and sorted(R+G)==list(range(64))
        which=RULES.index(fold.split("/")[1])
        base=pop[np.isin(occ,R)].mean((0,1))
        train=idx.flatten()[np.isin(occ,G)]
        raw=-vectors[train,which].sum(0)
        v=raw*.04/np.sqrt(np.mean((x[train]@raw)**2))
        np.testing.assert_allclose(base,arm["mu"],atol=1.e-13,rtol=0.)
        np.testing.assert_allclose(v,arm["v"][2],atol=1.e-11,rtol=0.)
        np.testing.assert_allclose([base@v],arm["v"][0][-1],atol=1.e-11,rtol=0.)
        np.testing.assert_allclose(x[train]@np.asarray(arm["v"][1]),(x[train]-base)@v,atol=1.e-11)
    with np.load(X5/f"census_{key}.npz") as inp:
        ok=inp["clean_ok"]
    first,stay,held=status(ok)
    eligible=(first<15)&(rows[:,1]>=0)
    values=[]
    for rule in RULES:
        seen=np.zeros(len(ok),int)
        for sub in settings["internal"]:
            f,r=sub["group"].split("/")
            if r!=rule:
                continue
            ids=sub["held"]
            assert not set(ids)&set(sub["ref"]+sub["train"])
            assert len(sub["ref"])==32 and len(sub["train"])==28
            take=eligible&np.isin(rows[:,0],ids)
            seen[take]+=1
            d=sigmoid(x[take,first[take]]@np.asarray(sub["v"]).T)-.5
            for j,i in enumerate(np.where(take)[0]):
                values.append(dict(arm=key[:-1],seed=int(key[-1]),rule=rule,fold=f,graph=rows[i,0],
                    edge=rows[i,1],side="DN"[rows[i,2]],time=first[i],held=int(held[i]),
                    C=d[j,0],D=d[j,1],S=d[j,2],D_eq=d[j,3]))
        assert np.array_equal(seen,eligible)
    return values


def fixed_prior(key,settings,feature,h):
    out=[]
    # Project all archived single-batch directions onto the identical, external landmark states.
    for i,old in enumerate(settings["prior"]):
        assert not set(old["ref"])&set(old["used"])
        for k,r in enumerate(RULES):
            v=np.asarray(old["v"])[k]
            centered=(feature-np.array(old["mu"])[:16])@v[:16]
            point=sigmoid(centered)-.5
            out.append(dict(arm=key[:-1],seed=int(key[-1]),rule=r,batch=i,
                        C=float(sigmoid(np.array(old["mu"])@v)-.5),**effect(point,h)))
    return out


def capture(key,settings,setup,receipt):
    meta=OUT/(key+"_eval.json")
    assert sha(meta)==receipt["summaries"][key]
    proof=read(meta)
    assert proof["lock"]==receipt["lock"] and proof["data"]==sha(OUT/(key+"_eval.npz"))
    assert len(proof["reports"])==13 and proof["systems"]==95200
    charts=[]
    hist=[]
    lamp=[]
    taps=[]
    firsts=[]
    with np.load(OUT/(key+"_eval.npz")) as p:
        for group in proof["reports"]:
            split,side,part=group.rsplit("_",2)
            get=lambda k:p[group+"/"+k]
            ok=get("ok").transpose(0,2,1)
            power=get("power").transpose(0,2,1)
            first,stay,held=status(ok)
            base=setup[split]["keys"]
            assert len(base)==ok.shape[1] and ok.shape[2]==16
            m=key[:-1]
            seed=int(key[-1])
            theta=get("theta").transpose(0,2,1)
            amp=get("amp").transpose(0,2,1)
            delta=get("shift").transpose(0,2,1)
            mass=get("movement").sum(1)
            net=get("net")
            rho=get("gap")[:,1:].sum(1)
            win=ok&(power/power[:,:,:1]<1-1.e-8)
            for branch,tag in enumerate(TAGS):
                for j,graph in enumerate(base):
                    v=ok[branch,j]
                    row=dict(arm=m,seed=seed,tag=tag,split=split,side=side,part=part,graph=graph,index=j,
                      t1=int(win[branch,j,1]),t15=int(win[branch,j,-1]),first=first[branch,j],
                      stay=stay[branch,j],held=int(held[branch,j]),ok=int(v[-1]),ever=int(v.any()),
                      state="".join(v.astype(int).astype(str)),p0=power[branch,j,0],power=power[branch,j,-1],
                      travel=mass[branch,j],net=net[branch,j],area=rho[branch,j],
                      mean_dose=theta[branch,j].mean(),rms=np.sqrt(((theta[branch,j]-.5)**2).mean()))
                    charts.append(row)
            # Evaluate all readouts on the very same pre-decision record.
            feature=get("design").transpose(1,0,2)
            for k,info in settings["full"].items():
                scores=feature@np.array(info["v"])[:,:16].T+np.array(info["v"])[:,-1]
                np.testing.assert_allclose(scores[...,0]+scores[...,1],scores[...,2],rtol=0,atol=1.e-12)
                pred=sigmoid(scores)-.5
                indexes=[TAGS.index(k+"/"+v) for v in MODES]
                common={"arm":m,"seed":seed,"group":k,"split":split,"side":side}
                if part=="full":
                    for tag,ix in zip(MODES,indexes):
                        actual=theta[ix]-.5
                        hist.append(dict(**common,mode=tag,mean=actual.mean(),
                            rms=np.sqrt((actual**2).mean()),low=actual.min(),high=actual.max(),
                            fixed_mean=pred[:,:,MODES.index(tag)].mean(),gain=info["boost"]))
                else:
                    for j,when in enumerate(first[0]):
                        if when>=15:
                            continue
                        if k=="A/gradient":
                            taps.append(feature[j,when])
                            firsts.append(held[0,j])
                        shift=theta[indexes, j, when]-.5
                        np.testing.assert_allclose(shift,pred[j,when],rtol=0,atol=1.e-10)
                        moved=delta[indexes,j,when]
                        np.testing.assert_allclose(moved,abs(shift)*amp[0,j,when],rtol=0,atol=1.e-10)
                        info0=dict(**common,graph=base[j],index=j,when=when,held=int(held[0,j]),B=amp[0,j,when])
                        for r,name in enumerate(MODES):
                            info0[name]=shift[r]
                            info0[name+"_move"]=moved[r]
                            info0[name+"_held"]=int(held[indexes[r],j])
                        lamp.append(info0)
    prior=fixed_prior(key,settings,np.array(taps),np.array(firsts))
    return charts,hist,lamp,prior

def groups(records, keys):
    d=defaultdict(list)
    for row in records:
        d[tuple(row[k] for k in keys)].append(row)
    return d


def contrasts(rows,index,options):
    selected=groups(rows, index)
    out=[]
    for ids,block in selected.items():
        for seed in ("both",0,1):
            sub=[r for r in block if seed=="both" or r["seed"]==seed]
            if not sub:
                continue
            h=np.array([v["held"] for v in sub],bool)
            if not h.any() or h.all():
                continue
            for cur,ref in options:
                values=np.array([r[cur]-(r[ref] if ref else 0.) for r in sub])
                stats=effect(values,h)
                tag=dict(zip(index,ids))
                more={}
                if "B" in sub[0]:
                    mm=np.array([r["B"]*v for v,r in zip(values,sub)])
                    more=dict(stable_move=mm[h].mean(),fragile_move=mm[~h].mean(),
                        stable_loss=sum(r["held"] and not r[cur+"_held"] for r in sub),
                        fragile_saved=sum(not r["held"] and r[cur+"_held"] for r in sub))
                out.append(dict(**tag,seed=seed,contrast=cur+"-"+(ref or "E0"),**stats,**more))
    return out


def deliveries(charts):
    lookup=groups(charts,("arm","seed","tag","split","index","part"))
    joined=[]
    for (arm,seed,tag,part,j,kind),row in lookup.items():
        d={v["side"]:v for v in row}
        key=dict(arm=arm,seed=seed,tag=tag,split=part,index=j,part=kind,graph=d["D"]["graph"])
        if part not in EVENTS:
            assert len(d)==3
            joined.append(dict(**key,win1=d["D"]["t1"]*d["N"]["t1"],
                win15=d["D"]["t15"]*d["N"]["t15"],both=d["D"]["ok"]*d["N"]["ok"],
                d=d["D"]["t15"],n=d["N"]["t15"],M=d["M"]["ok"],M_win=d["M"]["t15"]))
    lookup=groups(charts,("arm","tag"))
    wins=groups(joined,("arm","tag"))
    out=[]
    for (arm,tag),group in sorted(lookup.items()):
        for seed in ("both",0,1):
            sel=lambda d: seed=="both" or d["seed"]==seed
            for split,pairs,events in (("main",TEST,EVENTS),("id",TEST[:1],EVENTS[:1]),
                    ("ood",TEST[1:],EVENTS[1:]),("equal",("equal_pressure_24",),())):
                pp=[v for v in wins[arm,tag] if sel(v) and v["split"] in pairs]
                occ=[v for v in group if sel(v) and v["split"] in events and v["part"]=="full"]
                end=[v for v in group if sel(v) and v["split"] in events and v["part"]=="landmark"]
                assert len(end)==len(occ)
                g=dict(arm=arm,seed=seed,tag=tag,split=split,pairs=len(pp),events=len(occ))
                g.update({k:sum(v[k] for v in pp) for k in ("win1","win15","both","d","n","M","M_win")})
                g["intersection"]=None
                if seed=="both":
                    g["intersection"]=len(set.intersection(*[{p["graph"] for p in pp if p["win15"] and
                                  p["seed"]==s} for s in (0,1)]))
                for label,rr in (("",occ),("matched_",end)):
                    g.update({label+k:sum(v[k] for v in rr) if rr else None for k in ("ever","ok","held")})
                    g.update({label+k:np.mean([v[k] for v in rr]) if rr else None for k in
                        ("first","stay","area","travel","net","mean_dose","rms")})
                    g[label+"returned"]=sum(v["ok"]-v["held"] for v in rr) if rr else None
                    g[label+"last_first"]=sum(v["first"]==15 for v in rr) if rr else None
                    g[label+"relapsed"]=sum(v["ever"]-v["held"] for v in rr) if rr else None
                out.append(g)
    return joined,out


def paired(charts,pairs):
    graph=sorted(set(v["graph"] for v in pairs if v["split"] in TEST))
    assert len(graph)==40
    W=np.random.default_rng(1214).multinomial(40,[1/40]*40,size=5000)
    weights=np.vstack((np.ones(40),W))
    def summarize(items):
        values=np.zeros((40,2))
        for which,x in items:
            values[graph.index(which)]+=(x,1.)
        content=weights@values
        assert content[0,1]>0
        return np.divide(content[:,0],content[:,1],out=np.full(5001,np.nan),where=content[:,1]>0)
    def report(metric,values):
        lo,hi=np.nanquantile(values[1:],[.025,.975])
        return {metric:values[0],metric+"_lo":lo,metric+"_hi":hi}
    def key(p):
        return p["seed"],p["split"],p["index"],p.get("part",""),p.get("side","")
    def collect(rr):
        return {lab:{key(p):p for p in block if p["split"]!="equal_pressure_24"}
                   for lab,block in groups(rr,("arm","tag")).items()}
    cases=collect(charts); complete=collect(pairs)
    tags=[("E0",k) for k in TAGS[1:]]+[(k[:-1]+"C",k) for k in TAGS[1:] if k.endswith("/S")]
    out=[]
    for arm in ("h","sq"):
        for base,target in tags:
            row=dict(arm=arm,control=base,target=target)
            pair0=complete[arm,base]
            pair1=complete[arm,target]
            assert pair0.keys()==pair1.keys() and len(pair0)==80
            xy=[(r,pair1[i]) for i,r in pair0.items()]
            def benefit(rr,k,prefix):
                row[prefix+"_gain"]=sum(not x[k] and y[k] for x,y in rr)
                row[prefix+"_loss"]=sum(x[k] and not y[k] for x,y in rr)
                row.update(report(prefix+"_pp",100*summarize((x["graph"],y[k]-x[k]) for x,y in rr)))
            for k in ("win1","win15"):
                benefit(xy,k,k)
            left=cases[arm,base]
            right=cases[arm,target]
            assert left.keys()==right.keys()
            assert all(x["graph"]==right[i]["graph"] for i,x in left.items())
            for kind in ("full","landmark"):
                rr=[(x,right[i]) for i,x in left.items() if x["split"] in EVENTS and x["part"]==kind]
                assert len(rr)==158
                for k in ("ok","held","ever"):
                    benefit(rr,k,kind+"_"+k)
                row.update(report(kind+"_stay",summarize((x["graph"],y["stay"]-x["stay"]) for x,y in rr)))
                subset=[(x,y) for x,y in rr if x["state"][5]==y["state"][5]=="1"]
                row[kind+"_t5n"]=len(subset)
                for col,name in enumerate(("before","after")):
                    row[kind+"_t5_"+name]=sum("0" not in a[col]["state"][5:] for a in subset)
                added=[(x,y) for x,y in rr if y["held"] and not x["held"]]
                row[kind+"_delayed"]=sum(y["first"]>x["first"] for x,y in added)
            energy=[]
            for z in ("D","N","event","M"):
                matched=[]
                for i,x in left.items():
                    y=right[i]
                    segment="event" if x["split"] in EVENTS else x["side"]
                    if x["part"]=="full" and segment==z and x["ok"] and y["ok"]:
                        matched.append((x["graph"],np.log(y["power"]/x["power"])))
                ratios=summarize(matched)
                row["n_"+z]=len(matched)
                row.update(report("power_"+z,100*np.expm1(ratios)))
                if z!="M":
                    energy.append(ratios)
            row.update(report("power",100*np.expm1(np.mean(energy,axis=0))))
            out.append(row)
    return out


def original(charts):
    file=X3/"analysis/paths.csv"
    assert sha(file)=="84934712dfffaa2f64815c3fc6eb9a222214f5bae5673afd8145f6fe76ee08f1"
    with file.open(newline="",encoding="utf8") as f:
        data={("h" if v["arm"]=="h" else "sq",int(v["seed"]),v["split"],v["side"],int(v["index"])):v
              for v in csv.DictReader(f) if v["arm"] in ("h","sq0")}
    changes=0
    differences=[]
    for r in charts:
        if r["part"]!="full" or r["tag"]!="E0":
            continue
        b=data.pop((r["arm"],r["seed"],r["split"],r["side"],r["index"]))
        assert r["graph"]==b["graph"]
        changes+=int(r["state"]!=b["states"])
        differences.append(abs(r["power"]/float(b["power"])-1))
    assert not data
    return dict(n=len(differences),changed=changes,energy=max(differences),source=sha(file))

def summarize(dest):
    config=frozen()["config"]
    verified=read(OUT/"verified.json")
    assert verified["lock"]["done"]==sha(OUT/"done.json")
    assert verified["lock"]["code"]==sha(HERE/"p2_center_verify.py")
    assert read(OUT/"done.json")["seal"]==dict(gate=sha(OUT/"gate.json"),runner=sha(HERE/"p2_center_run.py"))
    assert read(OUT/"gate.json")["lock"]["engine"]==sha(HERE/"p2_center_replay.py")
    setup=read(X3/"finished.json")["setup"]
    charts=[];hists=[];lamps=[];prior=[];fit=[];calib=[];cost={}
    for key,settings in config.items():
        fit.extend(train_check(key,settings))
        paths,overall,assess,probe=capture(key,settings,setup,verified)
        charts+=paths
        hists+=overall
        lamps+=assess
        prior+=probe
        cost[key]=read(OUT/(key+"_eval.json"))
        for tag,x in settings["full"].items():
            calib.append(dict(label=key,group=tag,constant=x["v"][0][-1],boost=x["boost"],
                        origin=x["norm"],**{k:y for k,y in zip(MODES,x["rms"])}))
    assert len(charts)==4*17*350 and len(fit)==1109*2 and len(prior)==4*192*2
    controls=[("D",None),("C",None),("S",None),("S","C"),("D_eq",None)]
    for r in lamps:
        r["side"]="D"
    active=contrasts(lamps,("arm","group"),controls)
    slopes=contrasts(fit,("arm","rule"),controls)+contrasts(fit,("arm","rule","side"),controls)
    for q in slopes:
        q.setdefault("side","pooled")
    joined,whole=deliveries(charts)
    pe=paired(charts,joined)
    same=original(charts)
    print("E0",same)
    print("opposed",[(v["arm"],v["group"],v["seed"]) for v in active if v["opposed"] and v["contrast"]=="D-E0"])
    print("estimated",len(lamps),len(prior),len(whole),len(pe))
    dest.mkdir(exist_ok=False)
    for k,rr in (("PATHS",charts),("READOUT",hists),("MATCHED",lamps),("LANDMARK",active),
            ("PRIOR",prior),("OOF",fit),("INTERNAL",slopes),("PAIRS",joined),
            ("SCORES",whole),("DELTA",pe),("SCALE",calib)):
        table(dest,k,rr)
    dump0=dict(summary=verified,gate=read(OUT/"gate.json"),run=read(OUT/"done.json"),cost=cost,
            original=same,verified=sha(OUT/"verified.json"),directions=sha(OUT/"directions.json"),
            source=sha(Path(__file__)),raw={p.name:sha(p) for p in dest.glob("*.csv")})
    save(dest/(STEM+".json"),dump0)


if __name__=="__main__":
    summarize(Path(sys.argv[1]))
