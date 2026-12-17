"""Reconstruct instrumented states from pressure differences, flows and material shares."""
import json
from collections import defaultdict, deque
from pathlib import Path
import sys

import numpy as np

from p2_report import packets, ROOT, OUT, read, sha, table, pct, median, TAGS, TOL


def pair_audit():
    checks=read(ROOT/"details.json")
    assert checks["stamp"]["base"]==sha(ROOT/"grad.json")
    assert checks["stamp"]["paths"]==sha(ROOT/"runs.json")
    rows=[]
    for z in checks["checks"]:
        assert z["solves"]["systems"]==48
        for j,k in enumerate(z["ids"]):
            assert z["ok"][j]==(z["gap"][j]<=TOL)
            rows.append(dict(seed=z["s"],graph=k,ratio=z["ratio"][j],gap=z["gap"][j],ok=z["ok"][j]))
    assert len(set((r["seed"],r["graph"]) for r in rows))==len(rows)==128
    table("mirror.csv",rows)
    output=dict(controls=dict(max_drop_error=max(z["gauge"] for z in checks["checks"]),
        max_gate_error=max(z["d_error"] for z in checks["checks"]),
        mirror_both=sum(r["ok"] and r["ratio"]<1-1e-8 for r in rows),
        mirror_power=pct([r["ratio"] for r in rows]),worst=max(r["gap"] for r in rows),
        solves=sum(z["solves"]["systems"] for z in checks["checks"])))
    groups=defaultdict(list)
    first=read(ROOT/"grad.json")
    systems=0
    for name,h in checks["files"].items():
        f=ROOT/"details"/name
        assert sha(f)==h
        data=read(f)
        assert data["stamp"]==checks["stamp"]
        systems+=data["solves"]["systems"]
        assert sha(ROOT/"grad"/name)==first["files"][name]
        prev=read(ROOT/"grad"/name)
        for k,v in zip(("D","N","average"),data["groups"]["all"][:3]):
            assert abs(prev[k]["e"]-v)<1e-9
        for k,(a,b,avg,diff,cos) in data["groups"].items():
            np.testing.assert_allclose(avg**2+diff**2,(a*a+b*b)*.5,atol=1e-16,rtol=1e-10)
            if cos is not None:
                np.testing.assert_allclose(avg**2-diff**2,a*b*cos,atol=1e-16,rtol=1e-10)
            groups[str(data["ep"])+"/"+k].append((a,b,avg,diff,cos))
    result={}
    for tag,arr in groups.items():
        assert len(arr)==16
        a,b,c,d,cos=zip(*arr)
        rms=lambda x:float(np.mean(np.square(x))**.5)
        scale=rms(a+b)
        result[tag]=dict(cos=median(cos),n=sum(v is not None for v in cos),rms=scale,
                         shared=rms(c)/scale if scale else None,contrast=rms(d)/scale if scale else None)
    output.update(by_block=result,layer_systems=systems)
    return output


def hops(ends,roots,n):
    graph=[[] for _ in range(n)]
    for u,v in ends.T:
        graph[u].append(v)
        graph[v].append(u)
    d=np.full(n,n+1,dtype=int)
    d[list(roots)]=0
    q=deque(roots)
    while q:
        v=q.popleft()
        for w in graph[v]:
            if d[w]>d[v]+1:
                d[w]=d[v]+1
                q.append(w)
    return d[ends].min(0)


def physical():
    count=0
    cases=defaultdict(list)
    mix=[]
    rowset=[]
    attribution=[]
    for z in packets("runs"):
        for j,i in enumerate(z["ids"]):
            em=z["valid"][j]
            u,v=ends=z["edges"][j][:,em]
            n=z["DD_P"].shape[-1]
            A=(np.eye(n)[u]-np.eye(n)[v]).T
            dR=hops(ends,range(4),n)
            assert np.array_equal(dR,z["dR"][j,em])
            assert np.array_equal(hops(ends,range(1,4),n),z["dchange"][j,em])
            q0=z["DD_flow"][0,j,em]
            b0=A@q0
            p0=z["DD_P"][0,j]
            power0=p0@b0
            assert abs(b0[4:]).max()<1e-8
            result={}
            for t in TAGS:
                P=z[t+"_P"][:,j]
                Q=z[t+"_flow"][:,j][:,em]
                B=Q@A.T
                if t[1]=="D":
                    np.testing.assert_allclose(P[:,:4],np.tile(p0[:4],(16,1)),atol=1.e-9,rtol=0)
                    assert np.abs(B[:,4:]).max()<1.e-8
                else:
                    np.testing.assert_allclose(B,np.tile(b0,(16,1)),atol=1.e-8,rtol=0)
                    np.testing.assert_allclose(P[:,0],p0[0],atol=1.e-9,rtol=0)
                power=(P*B).sum(1)
                np.testing.assert_allclose(power*133.322368e-3/60,z[t+"_power"][:,j],rtol=1e-10,atol=1e-12)
                # Exact finite cross-work. Individual contributions are signed, not edge interventions.
                sign=1 if t[1]=="D" else -1
                work=sign*(Q[1]*(p0@A)-q0*(P[1]@A))/power0
                assert abs(work.sum()-(power[1]/power0-1))<1e-9
                far=z["dchange"][j,em]>=2
                delta=z[t+"_x"][1,j,em]-z[t+"_x"][0,j,em]
                attribution.append(dict(seed=z["meta"]["seed"],graph=int(i),tag=t,
                    near=float(work[~far].sum()),far=float(work[far].sum()),
                    total=float(work.sum()),net_far=float(delta[far].sum()),
                    positive_near=float(work[~far].clip(min=0).sum()),
                    positive_far=float(work[far].clip(min=0).sum())))
                missing=(z["cap_min"][j,em]-abs(Q)).clip(min=0)*z["targets"][j,em]
                np.testing.assert_allclose(missing,z[t+"_deficit"][:,j][:,em],rtol=0,atol=1e-12)
                x=z[t+"_x"][:,j][:,em]
                a=z[t+"_score"][:,j][:,em]
                lo,hi=z["lower"][j,em],z["upper"][j,em]
                logits=np.log(x[:-1])+a
                interior=(x[1:]>lo+1e-12)&(x[1:]<hi-1e-12)
                assert interior.any(1).all()
                tau=((logits-np.log(x[1:]))*interior).sum(1)/interior.sum(1)
                np.testing.assert_allclose(np.clip(np.exp(logits-tau[:,None]),lo,hi),x[1:],rtol=0,atol=1e-12)
                if t=="NN":
                    assert (2*x[0]-x[1]>=lo-1e-12).all() and (2*x[0]-x[1]<=hi+1e-12).all()
                result[t]=power/power0
                cases[t].append(result[t])
                count+=len(power)
            for label in ("D","N"):
                ds=z[label+"D_P"][1,j]@A
                nq=z[label+"N_flow"][1,j,em]
                assert abs(ds@nq/power0-1)<1.e-9
                assert result[label+"D"][1]*result[label+"N"][1]>=1.-1.e-9
            mix.append((result["DD"][1]<result["ND"][1],result["NN"][1]<result["DN"][1]))
            anchor_shares=np.stack([z[f"share{k}"][j] for k in range(4)])
            scalar=np.array([a["chi"][j] for a in z["meta"]["anchors"]])
            anchor_tv=np.abs(anchor_shares[:,None]-anchor_shares).sum(-1).max()/2
            bc_tv=abs(z["DD_x"][1,j]-z["NN_x"][1,j]).sum()/2
            rowset.append((anchor_tv,bc_tv,np.ptp(scalar)))
    assert count==8192
    table("work.csv",attribution)
    m=np.array(mix)
    tv=np.array(rowset)
    audit=dict(states=count,only_D=int((m[:,0]&~m[:,1]).sum()),only_N=int((m[:,1]&~m[:,0]).sum()),
        both=int(m.all(1).sum()),neither=int((~m.any(1)).sum()),anchor_larger=int((tv[:,0]>tv[:,1]).sum()),
        median_anchor_chi=float(np.median(tv[:,2])))
    for t in TAGS:
        value=np.stack(cases[t])
        work=[v for v in attribution if v["tag"]==t]
        split={k:float(np.mean([v[k] for v in work])) for k in
               ("near","far","total","positive_near","positive_far","net_far")}
        split.update(far_up=sum(v["far"]>0 for v in work),near_up=sum(v["near"]>0 for v in work))
        audit[t]=dict(down_after1=int((np.diff(value[:,1:],axis=1)<-1e-8).sum()),
              work=split,
              always_up_from1=int((np.diff(value[:,1:],axis=1)>1e-8).all(1).sum()),
              min_T15=float(value[:,-1].min()),max_T15=float(value[:,-1].max()))
    return audit


if __name__=="__main__":
    result=pair_audit()
    result["states"]=physical()
    result["script"]=sha(Path(__file__))
    with (OUT/"check.json").open("x",encoding="utf8") as f:
        json.dump(result,f,allow_nan=False,indent=1)
    for key in ("states","controls"):
        print(key,result[key])
    for k,v in sorted(result["by_block"].items()):
        if k.startswith("init/") or k.endswith("/all"):
            print(k,v)
