"""Read the two-host frozen X5a replay; no Torch and no physical forward calls."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).parent
ROOT = HERE.parents[2]
STEM = "GENFP_MICRO_PASSIVE_2026-12-15"
ARCH = ROOT/"archive/micro_passive_20261215"
JOBS = ("h0","h1","sq0","sq1")


def read(p):
    return json.loads(p.read_bytes())


def sha(path):
    with path.open("rb") as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(2**20),b""):
            h.update(b)
    return h.hexdigest()


def dump(p, data):
    with p.open("x",encoding="utf8") as fp:
        json.dump(data,fp,allow_nan=False,indent=1,default=lambda x:x.item())


def table(dest,name,rows):
    with (dest/(STEM+"_"+name+".csv")).open("x",newline="",encoding="utf8") as fp:
        w=csv.DictWriter(fp,list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def host(path):
    a=read(path/"a_done.json")
    gate=read(path/"gate.json")
    assert a["stamp"]["gate"]==sha(path/"gate.json") and gate["passed"]
    assert a["stamp"]["code"]==sha(HERE/"p2_passive_replay.py")
    assert gate["lock"]["plan"]==sha(ROOT/"experiments/protocols"/(STEM+".md"))
    allowed={a["stamp"]["code"],sha(ARCH/"original_replay.py")}
    assert all(x in allowed for x in a["versions"].values())
    data={}
    for k,h in a["jobs"].items():
        assert sha(path/k)==h
        job=read(path/k)
        assert job["stamp"]["gate"]==a["stamp"]["gate"] and job["stamp"]["code"]==a["versions"][k]
        assert all(sha(path/f)==s for f,s in job["files"].items())
        data[job["arm"]+str(job["seed"])]=job
    assert set(data)==set(JOBS)
    return gate,data


def history(ok):
    good=np.asarray(ok,dtype=bool)
    first=np.where(good.any(-1),good.argmax(-1),16)
    stay=np.where(good.all(-1),0,16-(~good)[...,::-1].argmax(-1))
    return first,stay,(first==stay)&(stay<=15)


def cross(dest):
    dest.mkdir(exist_ok=False)
    lab=ARCH/"lab"
    hosts=[host(p) for p in (ARCH,lab)]
    assert hosts[0][0]["lock"]==hosts[1][0]["lock"]
    rec=[]; panels=[]; service=[]; impact=[]
    diags={}; before={}
    for label in JOBS:
        a,b=[x[1][label] for x in hosts]
        assert a["backbone"]==b["backbone"]
        assert a["census"]["counts"]==b["census"]["counts"]
        left,right=[np.load(p/("census_"+label+".npz")) for p in (ARCH,lab)]
        assert np.array_equal(left["key"],right["key"])
        assert np.array_equal(left["blocked"],right["blocked"])
        prior=read(ROOT/"archive/micro_learn_20261215"/("e0_"+label+".json"))["records"]
        old=np.array([q["complete"] for q in prior])
        assert old.shape==(504,15)
        dx=np.max(abs(right["raw_old_action"]-old)/(1+abs(old)),axis=1)
        before[label]=dict(lab_vs_archived_max=dx.max(),above=int((dx>1.e-4).sum()))
        for name,q in zip(("local","lab"),(a,b)):
            for route,fields in q["census"]["summary"].items():
                for loss in ("old","time"):
                    r=fields[loss]
                    diags[f"{name}/{label}/{route}/{loss}"]=dict(
                        deficit=r["positive"]["top1pct"],peak=r["head"]["top1"],
                        first=[r[v]["first"]["up"] for v in ("D","N")])
        for route in ("raw","clean"):
            lo,hi=[z[route+"_ok"] for z in (left,right)]
            cmp={}
            for kind in ("old","time"):
                j=route+"_"+kind+"_action"
                cmp[kind]=(abs(left[j]-right[j])/(1+abs(right[j]))).max(1)
            for i,(graph,edge,is_n) in enumerate(left["key"]):
                rec.append(dict(label=label,mode=route,graph=graph,edge=edge,side="N" if is_n else "D",
                    passive=left["blocked"][i],old_error=cmp["old"][i],time_error=cmp["time"][i],
                    old_bad=int(cmp["old"][i]>1.e-4),time_bad=int(cmp["time"][i]>1.e-4),
                    step_changed=int((lo[i]!=hi[i]).sum()),final_changed=int(lo[i,-1]!=hi[i,-1]),
                    local="".join(map(str,lo[i].astype(int))),lab="".join(map(str,hi[i].astype(int)))))
        left.close();right.close()
        with np.load(ARCH/("panels_"+label+".npz")) as win,np.load(lab/("panels_"+label+".npz")) as lin:
            for group,v in a["panels"]["panels"].items():
                other=b["panels"]["panels"][group]
                assert v["keys"]==other["keys"] and v["weight"]==other["weight"] and v["mask"]==other["mask"]
                stage,split,side=group.split("/")
                cert=np.array([bool(item) for item in v["mask"]["ids"]])
                values={(sys0,kind):{k:p[group+"/"+kind+"/"+k] for k in ("x","power","ok","gap","dose")}
                        for sys0,p in (("local",win),("lab",lin)) for kind in ("raw","clean")}
                for system,field in values.items():
                    machine,route=system
                    ps=field["power"]/field["power"][:1]
                    ok=field["ok"]
                    first,stay,held=history(ok.T)
                    for j,key in enumerate(v["keys"]):
                        panels.append(dict(label=label,stage=stage,split=split,side=side,index=j,graph=key,
                                          masked=int(cert[j]),host=machine,mode=route,
                                          first=first[j],stay=stay[j],held=int(held[j]),
                                          final=int(ok[-1,j]),dual1=int(ok[1,j] and ps[1,j]<1-1.e-8),
                                          dual15=int(ok[-1,j] and ps[-1,j]<1-1.e-8),power=ps[-1,j],
                                          state="".join(map(str,ok[:,j].astype(int)))))
                for name,x,y in (("local",("local","raw"),("local","clean")),
                                 ("lab",("lab","raw"),("lab","clean")),
                                 ("raw",("local","raw"),("lab","raw")),
                                 ("clean",("local","clean"),("lab","clean"))):
                    i,j=values[x],values[y]
                    diff=(abs(i["x"]-j["x"]).sum(-1)*.5).max(0)
                    act=abs(i["dose"]-j["dose"]).max(0)
                    gap=(i["ok"]!=j["ok"])
                    if name in ("lab","local"):
                        assert not diff[~cert].any() and not act[~cert].any()
                    impact.append(dict(label=label,group=group,comparison=name,n=len(diff),
                                       passive=int(cert.sum()),change=int((diff>1.e-10).sum()),
                                       changed_state=int(gap.any(0).sum()),final=int(gap[-1].sum()),
                                       move=diff.max(),dose=act.max(),dp=abs(i["power"]/j["power"]-1).max()))
    assert len(rec)==4032 and len(panels)==13008
    for name in ("local","lab"):
        for label in JOBS:
            for stage in ("hist","o","p"):
                for kind in ("raw","clean"):
                    sub=[v for v in panels if (v["host"],v["label"],v["stage"],v["mode"])==(name,label,stage,kind)]
                    ev=[v for v in sub if v["split"].startswith("event_")]
                    d={(v["graph"],v["side"]):v for v in sub if v["split"] in ("id_24","ood_42")}
                    graphs=sorted({k for k,s in d})
                    assert len(ev)==79 and len(graphs)==40
                    dual=lambda t:sum(d[k,"D"][t]*d[k,"N"][t] for k in graphs)
                    service.append(dict(host=name,label=label,stage=stage,mode=kind,
                              both1=dual("dual1"),both15=dual("dual15"),
                              ok=sum(v["final"] for v in ev),held=sum(v["held"] for v in ev),
                              mixed=sum(d[k,"M"]["final"] for k in graphs),
                              mixed_win=sum(d[k,"M"]["dual15"] for k in graphs)))
    summary={"initial":before,"concentration":diags,
        "jobs":[{k:v["census"].get("rounding",[]) for k,v in d.items()} for _,d in hosts],
        "gate":[g for g,d in hosts],"script":sha(Path(__file__)),
        "archives":[sha(p/"a_done.json") for p in (ARCH,lab)]}
    for mode in ("raw","clean"):
        sub=[r for r in rec if r["mode"]==mode]
        summary[mode]=dict(n=len(sub),**{k:sum(r[k] for r in sub)
                       for k in ("old_bad","time_bad","step_changed","final_changed")},
                       peak_old=max(r["old_error"] for r in sub),peak_time=max(r["time_error"] for r in sub))
        print(mode,summary[mode])
    for mode in ("raw","clean","lab","local"):
        sub=[r for r in impact if r["comparison"]==mode]
        out=dict(**{k:sum(r[k] for r in sub) for k in ("n","passive","change","changed_state","final")},
                 **{k:max(r[k] for r in sub) for k in ("move","dose","dp")})
        summary["rollout_"+mode]=out
        print("rollout",mode,out)
    for k,table0 in (("TRAIN",rec),("TRANSFER",service),("VARIATION",impact),("STATES",panels)):
        table(dest,k,table0)
    dump(dest/(STEM+"_CROSS.json"),summary)


if __name__=="__main__":
    cross(Path(sys.argv[1]))
