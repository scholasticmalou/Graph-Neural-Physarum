"""Independent checks on sealed rollout packets, E0 gradients and paired X9b scores."""
from pathlib import Path
import csv
import sys
import json
import hashlib
import numpy as np

BASE=Path(sys.argv[1])
DEST=Path(sys.argv[2])
CODE=Path(__file__).resolve().parent
TREE=CODE.parents[2]
REPORT=Path(sys.argv[3])
STEM="GENFP_MICRO_COORDINATION_2026-12-15"
SYN=("id_24","ood_42")
EVENT=("event_id_24","event_ood_42")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def entries(label):
    f=REPORT/(STEM+"_"+label+".csv")
    with f.open(encoding="utf8",newline="") as fp:
        return list(csv.DictReader(fp))


def write(label,rr):
    with (DEST/(STEM+"_"+label+".csv")).open("x",encoding="utf8",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=list(rr[0]))
        w.writeheader()
        w.writerows(rr)


def check_e0():
    receipt=read(BASE/"admit/receipt.json")
    errs=[]
    for tag,report in receipt["inputs"].items():
        x=BASE/"admit"/(tag+".npz")
        assert sha(x)==read(x.with_suffix(".json"))["digest"]
        keys=report["report"]
        with np.load(x) as a:
            assert not (a["theta"]!=.5).any()
            manual=(a["act"][:,:,None]*.25*a["design"]).sum(1)
            np.testing.assert_allclose(manual,a["contribution"],rtol=1.e-8,atol=1.e-8)
            grad=a["contribution"]
            norm=np.linalg.norm(grad,axis=1)
            np.testing.assert_allclose(grad/np.maximum(norm[:,None],1.),a["clipped"],atol=1.e-10,rtol=1.e-10)
            assert abs(norm.max()/norm.sum()-keys["raw"]["peak"])<1.e-10
            if tag.startswith("old_"):
                continue
            m=a["slack"]
            energy=a["energy"]
            g=1./(1.+np.exp(np.clip(1-m/.02,-700,700)))
            reward=1./(1.+np.exp(energy))
            for t in range(15):
                future=1.-(1-g[:,t+1:]).sum(1)/15
                previous=(g[:,:t]*reward[:,:t]).sum(1)/15
                derivative=-((1-g[:,t])+g[:,t]*(1-g[:,t])*(reward[:,t]*future+previous)/.02)/15
                pgrad=g[:,t]*reward[:,t]*(1-reward[:,t])*future/15
                errs.extend([float(abs(a["m_grad"][:,t]-derivative).max()),
                             float(abs(a["price_grad"][:,t]-pgrad).max())])
    assert max(errs)<1.e-9
    return max(errs)


def counts(data):
    out=[];paths={};events={};keys={}
    for tag,rec in data["jobs"].items():
        path=BASE/"release"/("eval_"+tag+".json")
        assert sha(path)==rec
        meta=read(path)
        with np.load(path.with_suffix(".npz")) as x:
            for key,block in meta["items"].items():
                side,split=block["side"],block["part"]
                name=block["mode"]+"_"+tag[:-1]
                if split not in (*SYN,*EVENT):
                    continue
                power=x[key+"/power_t"]
                ok=x[key+"/gap_t"]<=1.e-6
                assert len(power)==16 and np.array_equal(x[key+"/ok"],ok)
                for j,graph in enumerate(block["graphs"]):
                    ident=(split,tag[-1],j)
                    k=(name,ident)
                    cur=ok[:,j]
                    service=cur.astype(int)
                    entry=int(cur.argmax()) if cur.any() else -1
                    held=int(cur.any() and np.all(np.diff(service)>=0))
                    keys[k]=graph
                    if split in EVENT:
                        events[k]=np.array([int(cur[-1]),held,entry,
                                (np.diff(service)<0).sum(),int(entry==15)])
                    flow=power[:,j]
                    paths[name,ident,side]=(cur,flow)
    for name in sorted(set(k[0] for k in keys)):
        for group in ("id","ood","total"):
            group_keys=[k for a,k in keys if a==name and (group=="total" or
                                    (k[0] in (SYN[0],EVENT[0]))==(group=="id"))]
            complete=[k for k in group_keys if k[0] in SYN]
            damaged=[k for k in group_keys if k[0] in EVENT]
            wins=[]
            for k in complete:
                s=np.ones(16,dtype=bool)
                for side in ("D","N"):
                    ok,p=paths[name,k,side]
                    s&=ok&(p<p[0]*(1-1.e-8))
                wins.append(s)
            win=np.stack(wins).sum(0)
            event=np.stack([events[name,k] for k in damaged])
            safe=event[:,1]
            for t in (1,5,10,15):
                ev=np.stack([paths[name,k,"D"][0] for k in damaged])
                out.append(dict(arm=name,split=group,t=t,n=len(complete),both_win=int(win[t]),
                         m=len(damaged),recovered=ev[:,t].sum(),early=(ev[:,:t+1].any(1)).sum(),
                         held_now=((ev[:,:t+1].any(1))&(~(np.diff(ev[:,:t+1].astype(int),axis=1)<0).any(1))).sum(),
                         stable_suffix=ev[:,t:].all(1).sum(),
                         final_held=int(safe.sum()),first_T15=int(event[:,4].sum())))
    score={r["arm"]:r for r in entries("VERDICT")}
    for v in out:
        info=score[v["arm"]]
        if v["split"]=="total" and v["t"] in (1,15):
            assert v["both_win"]==int(info["T"+str(v["t"])])
            if v["t"]==15:
                assert v["recovered"]==int(info["end"])
                assert v["final_held"]==v["held_now"]==int(info["hold"])
                assert v["first_T15"]==int(info["last_first"])
    return out,score,events,paths,keys


def paired(score,events,paths,keys):
    graphs=sorted({g for (arm,k),g in keys.items() if k[0] in SYN})
    assert len(graphs)==40
    weights=np.vstack((np.ones(40),np.random.default_rng(1214).multinomial(40,np.ones(40)/40,size=5000)))
    tall=[]
    for delivery in ("h","sq"):
        methods=["old_"+delivery,"loss_"+delivery,"err_"+delivery,"gru_"+delivery]
        for a,b in ((methods[1],methods[0]),(methods[2],methods[1]),(methods[3],methods[2]),
                    (methods[3],methods[1]),(methods[3],methods[0])):
            for what in ("total","id","ood"):
                agg=np.zeros((40,12))
                for name,k in keys:
                    if name!=a or (what!="total" and (k[0] in (SYN[0],EVENT[0]))!=(what=="id")):
                        continue
                    graph=keys[a,k]
                    assert graph==keys[b,k]
                    entry=agg[graphs.index(graph)]
                    if k[0] in SYN:
                        def wins(arm):
                            y=np.ones(16,dtype=bool)
                            for side in ("D","N"):
                                ok,p=paths[arm,k,side]
                                y&=ok&(p<p[0]*(1.-1.e-8))
                            return y.astype(float)
                        entry[0]+=1
                        entry[1:3]+=(wins(a)-wins(b))[[1,15]]
                    else:
                        va,vb=events[a,k],events[b,k]
                        entry[3]+=1
                        entry[4:6]+=va[:2]-vb[:2]
                        entry[6]+=int(va[2]>=0)-int(vb[2]>=0)
                        entry[7]+=int(va[1] and not vb[1])
                        entry[8]+=int(vb[1] and not va[1])
                        xa=paths[a,k,"D"][0]
                        xb=paths[b,k,"D"][0]
                        if xa[5] and xb[5]:
                            entry[9]+=1
                            entry[10]+=int(xa[5:].all())
                            entry[11]+=int(xb[5:].all())
                summary=weights@agg
                for name,num,den in (("T1",1,0),("T15",2,0),("end",4,3),("held",5,3),("ever",6,3)):
                    valid=summary[:,den]>0
                    u=100*summary[valid,num]/summary[valid,den]
                    l,h=np.quantile(u[1:],[.025,.975])
                    tall.append(dict(arm=a,reference=b,part=what,metric=name,n=int(summary[0,den]),
                         diff=int(summary[0,num]),pp=u[0],low=l,high=h,gained_hold=int(summary[0,7]),
                         lost_hold=int(summary[0,8]),joint5=int(summary[0,9]),stable5=int(summary[0,10]),
                         ref5=int(summary[0,11])))
    return tall


def feedback():
    scope=BASE/"score"
    results=read(scope/"GENFP_MICRO_FEEDBACK_2026-12-15_GATE.json")
    for f,ss in results["files"].items():
        assert sha(scope/f)==ss
    drift=[]
    for tag in read(BASE/"past.json")["items"]:
        with np.load(BASE/(tag+"_past.npz")) as past,np.load(TREE/"archive/micro_assess_20261215"/(tag+"_choice.npz")) as q:
            u=past["correction_err"]
            y=q["q_pair"]
            f=q["floor"][:,None]
            cap=q["cap"][:,None]
            w0=np.where(cap,(np.abs(y)-f+1.e-6)/np.maximum(f,.1),0.)
            w=w0+u[:,None]
            drift.append(float(abs(np.diff(w-w0,axis=1)).max()))
            def arg(vals):
                level=np.maximum(0,np.max(-vals,axis=2))
                reserve=np.maximum(0,np.max(np.clip(q["m0"][:,None],0.,.02)-vals,axis=2))
                z=level[:,0]-level[:,1]
                r=reserve[:,0]-reserve[:,1]
                d=q["cost"][:,0]-q["cost"][:,1]
                return (z>1.e-12)|((abs(z)<=1.e-12)&((r>1.e-12)|((abs(r)<=1.e-12)&(d>1.e-12))))
            assert np.array_equal(arg(w),past["take_err"])
            assert np.array_equal(arg(w0),past["take_pair"])
    assert max(drift)<1.e-11
    return max(drift)


if __name__=="__main__":
    DEST.mkdir(exist_ok=False)
    src=REPORT/(STEM+"_AUDIT.json")
    doc=read(src)
    assert doc["code"]==sha(CODE/"p2_coordination_report.py")
    assert all(sha(REPORT/file)==digest for file,digest in doc["files"].items())
    e0=check_e0()
    aligned=feedback()
    data=read(BASE/"release/finished.json")
    curves,score,events,paths,keys=counts(data)
    deltas=paired(score,events,paths,keys)
    write("CURVES",curves)
    write("BOOT",deltas)
    with (DEST/(STEM+"_CHECK.json")).open("x",encoding="utf8") as fp:
        json.dump(dict(original=sha(src),code=sha(Path(__file__)),gradient_error=e0,shift_asymmetry=aligned,
                       events=len(events),traces=len(paths),signed={f.name:sha(f) for f in DEST.glob("*.csv")}),
                  fp,allow_nan=False,indent=1)
    print("CHECKED",e0,aligned,len(events),len(paths))
