"""NumPy post-seal analysis. Reuse the P2 history, scoring, pair and energy definitions."""
from collections import defaultdict
from pathlib import Path
import csv
import json
import numpy as np

from p2_results import ROOT, DEST, sha, read, row
from p2_factors_stats import aggregate_rows, paired_changes, joint, cast, TEST, EVENTS, INTACT


CODE=Path(__file__).resolve().parent
TREE=CODE.parents[2]
STEM="GENFP_MICRO_COORDINATION_2026-12-15"
X3=TREE/"archive/micro_learn_20261215"
X4=TREE/"archive/micro_factors_20261215"
EVAL=ROOT/"release"
MODES=("old","loss","err","gru")
JOBS=("h0","h1","sq0","sq1")
BASE=("r","rq","h","sq0","p_h","p_sq")
NEW=[k+"_"+a for k in MODES for a in ("h","sq")]


def rows(path):
    with path.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def collect_old():
    meta=X4/"analysis/report.json"
    assert sha(meta)=="9048a2939416a99aa7d6682c0ede5feff503b9a3f4841cbd29a04b0415bb292f"
    assert sha(X3/"analysis/summary.json")=="2fd46aeda286ba1eaf29253381944383b423675b52e90525ffde5e702d7125cb"
    def get(filename):
        path=meta.parent/filename
        assert sha(path)==read(meta)["files"][filename]
        ret=[cast(q) for q in rows(path) if q["arm"] in BASE]
        for name in ("h",):
            candidate=rows(X3/"analysis"/filename)
            assert sha(X3/"analysis"/filename)==read(X3/"analysis/summary.json")["files"][filename]
            assert not any(v["arm"]==name for v in ret)
            ret.extend(cast(q) for q in candidate if q["arm"]==name)
        return ret
    return get("paths.csv"),get("pairs.csv")


def check():
    sealed=read(ROOT/"sealed.json")
    stamp=sealed["lock"]
    assert stamp["e0"]==sha(ROOT/"admit/receipt.json")=="386260718509ed3a018e829e08b5c2ffd9c571f4f003fb7db985f9af50a7d464"
    assert stamp["fit"]==sha(CODE/"p2_coordination_fit.py")
    test=read(EVAL/"finished.json")
    assert test["lock"]==dict(seal=sha(ROOT/"sealed.json"),runner=sha(CODE/"p2_coordination_eval.py"),fit=stamp)
    assert stamp["code"]["structure"]==sha(ROOT/"structure.json")
    assert stamp["code"]["program"]==sha(CODE/"p2_coordination_admit.py")
    gate=read(ROOT/"structure.json")["stamp"]
    assert gate["inputs"]["scope"]==sha(TREE/"experiments/protocols"/(STEM+".md"))
    assert gate["inputs"]["code"]==sha(CODE/"p2_coordination.py")
    assert gate["admit"]==sha(CODE/"p2_coordination_gate.py")
    return sealed,test



def diagnostics(sealed):
    adm=read(ROOT/"admit/receipt.json")
    train=[];init=[]
    for tag,proof in sealed["experiments"].items():
        key,mode=proof["key"],proof["mode"]
        assert tag==mode+"_"+key
        seed=int(key[-1])
        arm=tag[:-1]
        sub=ROOT/tag
        assert read(sub/"done.json")==proof and proof["lock"]==sealed["lock"]
        assert proof["model"]==sha(sub/"e24.pt") and proof["history"]==sha(sub/"history.json")
        entry=adm["inputs"][tag]
        a=ROOT/"admit"/(tag+".json")
        assert sha(a)==entry["log"] and read(a)["digest"]==sha(a.with_suffix(".npz"))
        assert proof["initial"]==read(a)["initial"] and proof["backbone"]==read(a)["backbone"]
        report=entry["report"]
        for side in ("D","N"):
            q=report["by_side"][side]
            init.append(dict(arm=arm,seed=seed,side=side,top1=report["active"]["top"],uncut=report["raw"]["peak"],
                clipped=report["used"]["peak"],n_clipped=report["clip"],slope=report["slope"],
                up=q["first"]["up"],first=q["first"]["n"],pre=q["pre_cases"],fall_down=q["fall"]["down"],
                fall=q["fall"]["n"],project_up=q["first"]["share_up"],project_down=q["fall"]["share_down"],
                proj_safe=q["entry_safe"]["projection"],proj_loss=q["entry_lost"]["projection"],
                admitted=report["accepted"]))
        log=read(sub/"history.json")
        baseline=read(X3/key/"history.json")
        assert len(log)==len(baseline)==192
        assert sum(r["event_count"] for r in log)==768
        for r,s in zip(log,baseline,strict=True):
            assert all(r[k]==s[k] for k in ("step","ids","event","damaged","lr"))
            assert r["ledger"]["all_systems"]==128 and r["ledger"]["adjoints"]==0
            assert r["mass"]<3.e-12
        for epoch in range(24):
            batch=log[8*epoch:8*(epoch+1)]
            av=lambda name:np.mean([r[name] for r in batch if r[name] is not None])
            train.append(dict(arm=arm,seed=seed,epoch=epoch+1,ok=sum(r["ok"] for r in batch),
                clips=sum(r["clips"] for r in batch),
                **{n:av(n) for n in ("lr","loss","rho","power","theta","start","injured","last","gradient",
                 "raw","clipped","err_norm","gru_norm")}))
    return train,init


def records(k,attrs,a,paths,pairs,steps,actions):
    seed=int(k[-1])
    block=defaultdict(dict)
    exposure=0
    for tag,info in attrs["items"].items():
        n,mode,part,side=[info[x] for x in ("n","mode","part","side")]
        arm=mode+"_"+k[:-1]
        assert info["ledger"]["all_systems"]==n*16 and info["ledger"]["adjoints"]==0
        assert n==len(info["graphs"])
        exposure+=n
        get=lambda f:a[tag+"/"+f]
        fields={f:get(f) for f in ("targets","moves","power_t","obj_t","gap_t","unmet_t","new_t","net",
                "ok","theta","B","margin","initial","err_abs","clear_e","clear_h","correction","memory")}
        assert np.array_equal(fields["ok"],fields["gap_t"]<=1.e-6)
        assert np.array_equal(fields["ok"],fields["margin"]>=0)
        assert get("mass").max()<3.e-12
        for j,g in enumerate(info["graphs"]):
            ident=dict(policy="damage_gated",arm=arm,seed=seed,split=part,index=j,graph=g)
            raw={f:(fields[f][j] if f in ("targets","net") else fields[f][:,j])
                 for f in ("targets","moves","power_t","obj_t","gap_t","unmet_t","new_t","net")}
            raw["ok"]=fields["ok"][-1,j]
            course=row(dict(**ident,side=side),raw,steps)
            paths.append(course)
            block[arm,part,j][side]=(course,fields["initial"][j])
            first=course["first"]
            for t in range(15):
                now=fields["ok"][t,j]
                nxt=fields["ok"][t+1,j]
                zone=("before" if first<0 or t<first else "entry" if t==first else "safe" if now else "lost") if part in EVENTS else (
                    "first" if t==0 else "loose" if fields["margin"][t,j]>=.1 else "near" if now else "lost")
                actions.append(dict(**ident,side=side,t=t,phase=zone,now=int(now),next_ok=int(nxt),
                   **{f:fields[f][t,j] for f in ("theta","clear_e","clear_h","B","margin","moves","err_abs",
                                                "correction","memory")}))
    assert exposure==1084
    for (arm,part,j),item in block.items():
        if part in EVENTS:
            assert set(item)=={"D"}
            continue
        assert set(item)=={"D","N","M"}
        d,x=item["D"]
        n,y=item["N"]
        assert d["graph"]==n["graph"]
        pairs.append(dict(policy="damage_gated",arm=arm,seed=seed,split=part,index=j,graph=d["graph"],
                reverse=int(x@y<0),own1=d["win1"]*n["win1"],own15=d["win"]*n["win"],
                both1=d["t1"]*n["t1"],both15=d["ok"]*n["ok"],bothheld=d["held"]*n["held"],p0=d["p0"]))



def shared(key,file,history):
    result=[]
    with np.load(file) as a:
        for part in EVENTS:
            for pol in ("p","z"):
                base=part+"_"+pol+"/"
                for j,(i,t) in enumerate(zip(a[base+"ids"],a[base+"t"],strict=True)):
                    ref=history[key,part,pol,i,t]
                    sa,sb=(ref[k]=="True" for k in ("okA","okB"))
                    category="safe" if sa and sb else "protect" if sb else "opposite" if sa else "neither"
                    for k in MODES:
                        values={mode:a[base+k+suffix][j] for mode,suffix in
                                (("dose",""),("clear_e","_no_e"),("clear_h","_no_h"))}
                        result.append(dict(key=key,arm=k+"_"+key[:-1],seed=int(key[-1]),graph=ref["graph"],
                               split=part,index=i,t=t,policy=pol,group=category,
                               zero=int(ref["zero_tie"]=="True" and category=="protect"),
                               past=float(ref["theta"]),**values))
    return result


def common_signal(shared):
    blocks=defaultdict(list)
    for r in shared:
        for seed in ("all",r["seed"]):
            groups=[r["group"],"all"]+(["zero"] if r["zero"] else [])
            for group in groups:
                blocks[r["arm"],r["policy"],seed,group].append(r)
    results=[]
    for (arm,pol,s,group),v in blocks.items():
        col=lambda k:np.array([a[k] for a in v])
        dose=col("dose")
        rec=dict(arm=arm,policy=pol,seed=s,group=group,n=len(v),dose=dose.mean(),under=(dose<.5).sum(),
                 past=col("past").mean())
        for flag in ("e","h"):
            delta=dose-col("clear_"+flag)
            rec[flag+"_signed"]=delta.mean()
            rec[flag+"_abs"]=abs(delta).mean()
            rec[flag+"_less"]=(delta<-1.e-10).sum()
        results.append(rec)
    return results


def outcome(paths,pairs):
    tables=[]
    blocks={}
    for scope,parts in (("intact",TEST),("injured",EVENTS),*((v,(v,)) for v in (*INTACT,*EVENTS))):
        for side in ("pair","D","N","M"):
            samples=[q for q in (pairs if side=="pair" else paths) if q["split"] in parts and
                     (side=="pair" or q["side"]==side)]
            if not samples:
                continue
            for arm in (*BASE,*NEW):
                group=[q for q in samples if q["arm"]==arm]
                if scope in ("intact","injured"):
                    blocks.setdefault(side if scope=="intact" else "event",{})[arm]=group
                for s in ("all",0,1):
                    vs=[q for q in group if s=="all" or q["seed"]==s]
                    line=dict(arm=arm,scope=scope,side=side,seed=s,**aggregate_rows(vs,side=="pair"))
                    tables.append(line)
    scores=[];ti=[];paired=[]
    for name in (*BASE,*NEW):
        paired_set=blocks["pair"][name]
        pairs0=aggregate_rows(paired_set,True)
        small=[aggregate_rows([r for r in paired_set if r["seed"]==i],True) for i in (0,1)]
        events=aggregate_rows(blocks["event"][name],False)
        part=aggregate_rows(blocks["M"][name],False)
        bill=joint(blocks,"rq",name)
        tests=dict(fast=pairs0["own1"]>=75,final=pairs0["own15"]>=75,
                   seeds=min(s["own15"] for s in small)>=36 and pairs0["stable_own15"]>=35,
                   recovery=events["ok"]>=108,hold_pass=events["held"]>=68,
                   power=bill["mean"]<=-2. and bill["ci"][1]<0)
        r=dict(arm=name,T1=pairs0["own1"],T15=pairs0["own15"],T15_s0=small[0]["own15"],
            T15_s1=small[1]["own15"],joint=pairs0["stable_own15"],ever=events["ever"],end=events["ok"],
            hold=events["held"],reexit=events["ever"]-events["held"],last_first=events["last_first"],
            M=part["ok"],M_win=part["win"],pct=bill["mean"],lo=bill["ci"][0],hi=bill["ci"][1],
            **tests,passed=all(tests.values()))
        scores.append(r)
        for ref in dict.fromkeys(["rq"]+([("h" if name.endswith("_h") else "sq0"),
                  "old_"+name.split("_")[1],"loss_"+name.split("_")[1],"err_"+name.split("_")[1]]
                  if name in NEW else [])):
            power=joint(blocks,ref,name)
            ti.append(dict(ref=ref,arm=name,pct=power["mean"],lo=power["ci"][0],hi=power["ci"][1],
                       **{k+"_"+s:power[k][s] for k in ("D","N","event") for s in ("n","mean")}))
            gain=paired_changes(blocks["event"][ref],blocks["event"][name])
            paired.append(dict(ref=ref,arm=name,**{k+"_"+s:w for k,d in gain.items() for s,w in d.items()}))
    return tables,scores,ti,paired,blocks



def to_csv(tag,items):
    keys=list(dict.fromkeys(k for v in items for k in v))
    dest=DEST/(STEM+"_"+tag+".csv")
    with dest.open("x",encoding="utf8",newline="") as fp:
        writer=csv.DictWriter(fp,fieldnames=keys)
        writer.writeheader()
        writer.writerows(items)


def main():
    assert not (DEST/(STEM+"_AUDIT.json")).exists()
    sealed,manifest=check()
    paths,pairs=collect_old()
    train,gate=diagnostics(sealed)
    steps=[];actions=[];common=[]
    src=TREE/"results/GENFP_MICRO_ASSESS_2026-12-15_MATCHED.csv"
    assert sha(src)=="fcc08d7f8bb7e26919985ac273b42b11d5a8e68787a6aba46669d04a520b4afd"
    lookup={(r["label"],r["split"],r["policy"],int(r["idx"]),int(r["t"])):r for r in rows(src)}
    evaltime=[]
    for k in JOBS:
        path=EVAL/("eval_"+k+".json")
        pair=EVAL/("shared_"+k+".npz")
        assert sha(path)==manifest["jobs"][k]
        attrs=read(path)
        assert attrs["lock"]==manifest["lock"] and attrs["program"]==k
        assert sha(path.with_suffix(".npz"))==attrs["compact"] and sha(pair)==attrs["shared"]
        for tag,entry in attrs["items"].items():
            evaltime.append(dict(name=tag,job=k,systems=entry["ledger"]["equilibria"],
                              seconds=entry["seconds"],fixes=len(entry["fixes"]),max_mass=entry["residual"]))
        with np.load(path.with_suffix(".npz")) as a:
            records(k,attrs,a,paths,pairs,steps,actions)
        common.extend(shared(k,pair,lookup))
    assert len(paths)==(len(NEW)+len(BASE))*542 and len(pairs)==(len(NEW)+len(BASE))*128
    assert len(common)==4072*4 and len(actions)==4336*15
    tables,scores,power,change,blocks=outcome(paths,pairs)
    for r in scores:
        print(r["arm"],*(r[k] for k in ("T1","T15","T15_s0","T15_s1","joint","end","hold","M","M_win")),
                 round(r["pct"],2),r["passed"],flush=True)
    for label,values in (("TRAIN",train),("GRAD",gate),("EVAL",evaltime),("PATHS",paths),("PAIRS",pairs),
                        ("STEPS",steps),("ACTIONS",actions),("COMMON",common),("SIGNAL",common_signal(common)),
                        ("PANELS",tables),("VERDICT",scores),("POWER",power),("CHANGES",change)):
        to_csv(label,values)
    receipt=dict(seal=sha(ROOT/"sealed.json"),gate=sha(ROOT/"admit/receipt.json"),test=sha(EVAL/"finished.json"),
            code=sha(Path(__file__)),histories={ref:sha(CODE/ref) for ref in ("p2_factors_stats.py","p2_results.py")},
            counts=dict(paths=len(paths),complete=len(pairs),eval=sum(r["systems"] for r in evaltime),
                 train=sum(v["solves"] for v in sealed["experiments"].values())),
            files={p.name:sha(p) for p in sorted(DEST.glob(STEM+"*.csv"))})
    with (DEST/(STEM+"_AUDIT.json")).open("x",encoding="utf8") as fp:
        json.dump(receipt,fp,indent=1,allow_nan=False)


if __name__=="__main__":
    main()
