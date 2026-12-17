"""Offline harmonic decomposition of already executed mixed-boundary candidates, never model inputs."""
from pathlib import Path
import json
import numpy as np

from p2_results import ROOT,DEST,read,sha,table,TEST,med

CONST=133.322368e-3/60


def split(A,G,P,Q,kw):
    # Nodes 0,3 retain pressure; every other node has prescribed injection.
    fixed=np.array([0,3])
    free=np.setdiff1d(np.arange(len(P)),fixed)
    L=(A*G)@A.T
    harmonic=P.copy()
    harmonic[free]=np.linalg.solve(L[np.ix_(free,free)],-L[np.ix_(free,fixed)]@P[fixed])
    H=A.T@harmonic
    F=A.T@(P-harmonic)
    np.testing.assert_allclose((A@(G*H))[free],0.,rtol=0,atol=2e-9)
    np.testing.assert_allclose(G*(H+F),Q,rtol=1e-10,atol=2e-9)
    total=kw/CONST
    assert abs((G*H)@F)<1e-9*total
    assert abs(G@(H*H+F*F)-total)<1e-9*total
    return H,F,total


def audit():
    index=read(ROOT/"synthetic.json")
    with np.load(ROOT/"geometry.npz") as f:
        geom=dict(f)
    samples,rows,errors=[],[],[]
    count=0
    for task in TEST:
        ref={}
        for arm in ("joint","contrast","damage","damage_cond"):
            for s in range(2):
                path=ROOT/"scores"/f"{task}_{arm}{s}.npz"
                assert sha(path)==index["files"][path.name]
                with np.load(path) as f:
                    z={k:f["M_"+k] for k in ("P","Q","G","power","beta","cap_deficit")}
                for j,key in enumerate(index["setup"][task]["keys"]):
                    n=geom[task+"_nodes"][j].sum()
                    em=geom[task+"_dist"][j]>=0
                    u,v=geom[task+"_edges"][j][:,em]
                    A=(np.eye(n)[u]-np.eye(n)[v]).T
                    def state(t):
                        return (A,z["G"][t,j,em],z["P"][t,j,:n],z["Q"][t,j,em],z["power"][t,j])
                    g0=state(0)[1]
                    if j not in ref:
                        H,F,p=split(*state(0))
                        count+=1
                        signed=g0*(H*H-F*F)/p
                        weight=g0*(H*H+F*F)/p
                        pos,neg=signed>1e-10,signed< -1e-10
                        beta=z["beta"][0,j]
                        other=(pos if beta<0 else neg)
                        samples.append(dict(split=task,index=j,key=key,beta=beta,edges=int(em.sum()),
                            pos=int(pos.sum()),neg=int(neg.sum()),pos_weight=weight[pos].sum(),
                            neg_weight=weight[neg].sum(),other_weight=weight[other].sum(),
                            opposite_any=int(pos.any() and neg.any())))
                        ref[j]=(H,F,p,pos,neg,g0,state(0)[3])
                    H,F,p,pos,neg,gr,qr=ref[j]
                    np.testing.assert_allclose(g0,gr,atol=1e-12,rtol=0)
                    np.testing.assert_allclose(state(0)[3],qr,atol=1e-10,rtol=1e-10)
                    for t in (1,15):
                        args=state(t)
                        h,f,new=split(*args)
                        count+=1
                        np.testing.assert_allclose((A@(args[3]-qr))[np.setdiff1d(np.arange(n),[0,3])],
                                                   0.,rtol=0,atol=2e-9)
                        np.testing.assert_allclose((args[2]-state(0)[2])[[0,3]],0.,rtol=0,atol=1e-10)
                        work=(args[1]-g0)*(H*h-F*f)/p
                        errors.append(abs(work.sum()-(new/p-1)))
                        rows.append(dict(split=task,index=j,key=key,arm=arm,seed=s,t=t,change=new/p-1,
                            ok=int(z["cap_deficit"][t,j].max()<=1e-6),pos=work[pos].sum(),
                            neg=work[neg].sum(),other=work[~(pos|neg)].sum()))
    assert count==680 and len(samples)==40 and len(rows)==640 and max(errors)<1e-8
    table("mixed_work.csv",rows)
    table("mixed_sources.csv",samples)
    out=dict(source=sha(ROOT/"synthetic.json"),layout=sha(ROOT/"geometry.npz"),code=sha(Path(__file__)),
             solves=count,max_error=max(errors),mixed=sum(r["opposite_any"] for r in samples),
             median_opposite=med([r["other_weight"] for r in samples]),
             total={k:sum(v[k] for v in samples) for k in ("edges","pos","neg")})
    for a in ("joint","contrast","damage","damage_cond"):
        for t in (1,15):
            sub=[v for v in rows if v["arm"]==a and v["t"]==t]
            out[f"{a}/{t}"]={k:float(np.mean([r[k] for r in sub])) for k in ("change","pos","neg","other","ok")}
    with (DEST/"mixed.json").open("x",encoding="utf8") as f:
        json.dump(out,f,indent=1,allow_nan=False)
    print(out)


if __name__=="__main__":
    audit()
