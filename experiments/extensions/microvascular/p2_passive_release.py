"""X5 supplementary timing analysis of the archived, unmodified E0 trajectories."""
from pathlib import Path
import sys

import numpy as np

from p2_passive_cross import JOBS, ARCH, HERE, ROOT, STEM, history, read, sha, dump, table

LAB=ARCH/"lab"


def records(p):
    with p.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def reference(key):
    folder=LAB/("b_"+key)
    sig=read(LAB/"verified.json")["results"][key]
    for n in ("head","one"):
        assert sha(folder/(n+".json"))==sig[n]["sha"]
        assert sha(folder/(n+".npz"))==read(folder/(n+".json"))["data"]
    archive=LAB/("census_"+key+".npz")
    assert sha(archive)==read(LAB/("a_"+key+".json"))["files"][archive.name]
    with np.load(archive) as q, np.load(folder/"head.npz") as h, np.load(folder/"one.npz") as one:
        k=q["key"]
        v=one["time"]
        status=one["ok"]
        doses=h["dose"][:,0,:,0].transpose(0,2,3,1)
        ids=h["ids"][:,0]
    clean=status[:,0]
    initial,stable,held=history(clean)
    t=np.arange(15)[None,:]
    rank=np.argmin(np.stack((np.broadcast_to(v[:,:1],(504,15)),v[:,1:16],v[:,16:]),axis=-1),axis=-1)
    sign=np.array([0,-1,1])[rank]
    sign[(np.minimum(v[:,1:16],v[:,16:])>=v[:,:1]-1.e-12) |
         (abs(v[:,1:16]-v[:,16:])<=2.e-14)]=0
    late=stable[:,None]>t
    fresh=clean[:,:-1]&~np.c_[np.ones(504,bool),clean[:,:-2]]
    first=(initial[:,None]==t)&(k[:,1,None]>=0)
    assert np.all(~first|fresh)
    cohort={"all":np.ones_like(sign,bool),"now_good":clean[:,:-1],"now_bad":~clean[:,:-1],
            "safe_suffix":~late,"at_risk":late&clean[:,:-1],"entry":fresh,"entry_safe":fresh&~late,
            "entry_unstable":fresh&late,"first":first,"first_safe":first&~late,
            "first_unstable":first&late}
    rows=[]
    for n,mask in cohort.items():
        for part in ("all","D","N"):
            filt=mask if part=="all" else mask&(k[:,2,None]==int(part=="N"))
            y=sign[filt]
            sample=filt[ids]
            if not len(y):
                continue
            row=dict(label=key,group=n,side=part,n=len(y),up=(y>0).sum(),down=(y<0).sum(),tie=(y==0).sum(),
                     replay=int(sample.sum()))
            for j,name in enumerate(("gradient","unit","secant","secant_unit")):
                run=doses[...,j][sample]-.5
                row[name]=float(run.mean())
                row[name+"_up"]=int((run>0).sum())
            rows.append(row)
    paired={tuple(q0[:2]):i for i,q0 in enumerate(k) if q0[2]==1}
    left=np.where(k[:,2]==0)[0]
    right=[paired[tuple(k[i,:2])] for i in left]
    both=sign[left]*sign[right]
    affected=(sign.min(1)<0)&(sign.max(1)>0)
    mix=dict(label=key,n=len(k),trajectory_mixed=affected.sum(),dn_opposite=(both<0).sum(),
             dn_directional=(both!=0).sum(),dn_total=both.size)
    return rows,mix


def release(dest):
    assert not dest.exists()
    dest.mkdir()
    files={}
    for folder,names in (("compare",("CROSS.json","TRANSFER.csv","VARIATION.csv","TRAIN.csv")),
                         ("measure",("DETAIL.json","ACTIONS.csv","BATCH.csv","BATCH_DETAIL.csv","EVENTS.csv")),
                         ("inspect",("VERIFY.json","READOUT.csv","KERNEL.csv","CHOICE.csv","RANK.csv","SPAN.csv"))):
        for f in names:
            p=ARCH/folder/(STEM+"_"+f)
            files[p.name]=sha(p)
            (dest/p.name).write_bytes(p.read_bytes())
    r=[]; counts=[]
    for label in JOBS:
        u,v=reference(label)
        counts.append(v)
        r.extend(u)
    for group,side in sorted({(line["group"],line["side"]) for line in r}):
        block=[v for v in r if v["group"]==group and v["side"]==side]
        item=dict(label="pooled",group=group,side=side)
        for k in list(block[0])[3:]:
            if k in ("gradient","unit","secant","secant_unit"):
                item[k]=np.average([v[k] for v in block],weights=[v["replay"] for v in block])
            else:
                item[k]=sum(v[k] for v in block)
        assert item["up"]+item["down"]+item["tie"]==item["n"]
        r.append(item)
        if side=="all" and group.startswith("first"):
            print(item)
    table(dest,"PHASE",r)
    table(dest,"CONFLICT",counts)
    for f in ("PHASE","CONFLICT"):
        k=STEM+"_"+f+".csv"
        files[k]=sha(dest/k)
    extra={str(p.relative_to(ARCH)):sha(p) for f in ("compare","measure","inspect") for p in (ARCH/f).glob(STEM+"*")
           if p.name not in files}
    code={p.name:sha(p) for p in HERE.glob("*passive*.py")}
    dest0=dest/(STEM+".json")
    dump(dest0,dict(files=files,other_archive=extra,programs=code,
         protocol=sha(ROOT/"experiments/protocols"/(STEM+".md")),
         input_tar=sha(ARCH/"input.tar.gz"),strict=sha(ARCH/"original_replay.py"),
         initial_dispatch=sha(ARCH/"initial_dispatch.py"),
         stages={str(p.relative_to(ARCH)):sha(p) for p in (LAB/"a_done.json",ARCH/"a_done.json",
                LAB/"b_done.json",LAB/"verified.json")}))
    print("Released",len(files),"tables and audit packets",sha(dest0))


if __name__=="__main__":
    release(Path(sys.argv[1]))
