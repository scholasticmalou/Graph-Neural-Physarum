"""Independent primal fit and rank checks for X7, plus within-graph contrasts.
No state input beyond the existing archives; no controller or threshold is fitted.
"""
from collections import defaultdict
from pathlib import Path
import sys

from p2_trace_probe import np, ROOT, STEM, JOBS, PANEL, sha, read, dump, table
from p2_trace_summary import read_rows


def direct_rank(labels,values):
    """Count below and tied negatives by sorted score bins; AP is stepwise precision."""
    order=np.unique(values,return_inverse=True)[1]
    cnt=np.bincount(order)
    pos=np.bincount(order,weights=labels)
    neg=cnt-pos
    if pos.sum()==0 or neg.sum()==0:
        return None,None
    sumrev=lambda z:np.cumsum(z[::-1])[::-1]
    return (pos@(np.cumsum(neg)-.5*neg)/(pos.sum()*neg.sum()),
            (pos@(sumrev(pos)/sumrev(cnt)))/pos.sum())


def primal(tr,te,y):
    mean=tr.mean(0)
    std=tr.std(0)
    active=std>1.e-10*np.maximum(abs(mean),1.)
    v=(tr[:,active]-mean[active])/std[active]
    w=(te[:,active]-mean[active])/std[active]
    ctr=v.mean(0)
    v=v-ctr
    b=y.mean()
    reg=.01*len(v)*v.shape[1]
    weights=np.linalg.solve(v.T@v+reg*np.eye(v.shape[1]),v.T@(y-b))
    return b+(w-ctr)@weights


def check_scores(probe):
    scores=read_rows(probe,"SCORES")
    metrics=read_rows(probe,"PROBES")
    contrasts=[]
    index=[]
    blocks=defaultdict(list)
    for r in scores:
        blocks[r["label"],r["policy"],r["target"]].append(r)
    worst=0.
    test_count=0
    primal_count=0
    held=0
    max_resid=0.
    with np.load(probe/"states.npz") as f:
        for (j,p,t),rows in blocks.items():
            pre=f"{j}/{p}/"
            get=lambda k:f[pre+"d/"+k]
            y=np.array([int(r["actual"]) for r in rows])
            test=np.array([int(r["index"]) for r in rows])
            ok=get("trajectory")
            tau=get("t")
            raw=np.array([int(r["t"]) for r in rows])
            assert (raw==tau[test]).all()
            assert np.array_equal(tau,ok.argmax(1))
            labels=np.array([int(not v[u+1:u+4 if t=="next3" else 16].all()) for u,v in zip(tau,ok)])
            if t=="next3":
                labels[tau>12]=-1
            if t=="reduce":
                s=get("scores")
                labels=((s[:,0]+1.e-12<s[:,1])&(s[:,0]+2.e-14<s[:,2])).astype(int)
            assert np.array_equal(labels,get(t))
            assert np.array_equal(labels[test],y)
            assert np.array_equal(test,np.flatnonzero((get("fold")==-1)&(labels>=0)))
            ids=get("graph")
            train=(get("fold")>=0)&(labels>=0)&(get("side")=="D")
            assert not set(ids[train])&set(ids[test])
            assert np.array_equal(ids[test],np.array([r["graph"] for r in rows]))
            assert (get("edge")[test]==np.array([int(r["edge"]) for r in rows])).all()
            for r,tid in zip(rows,get("index")[test]):
                index.append(dict(label=j,policy=p,target=t,pooled=r["index"],split=r["split"],index=tid,
                                  graph=r["graph"],edge=r["edge"],tau=r["t"],value=r["actual"]))
            for name in ("current","p_encoded","p_pooled","p_feature","six_aux","physical"):
                x=f[pre+"f/"+name]
                pred=primal(x[train],x[test],labels[train])
                resid=max(abs(pred-np.array([float(r["lin/"+name]) for r in rows])))
                assert resid<1.e-9
                max_resid=max(max_resid,resid)
                primal_count+=1
            lookup={(r["model"]+"/"+r["feature"],r["panel"]):r for r in metrics if
                    r["label"]==j and r["policy"]==p and r["target"]==t and r["side"]=="D"}
            groups=np.equal.outer(ids[test],ids[test])
            pairs=np.where(groups&(y[:,None]==1)&(y[None,:]==0))
            for name in (h for h in rows[0] if "/" in h):
                pred=np.array([float(r[name]) for r in rows])
                same=.5+.5*np.sign(pred[pairs[0]]-pred[pairs[1]])
                contrasts.append(dict(label=j,policy=p,target=t,probe=name,n=len(same),
                         graphs=len(set(ids[test][pairs[0]])),correct=same.sum(),rate=same.mean() if len(same) else None))
                for segment,part in zip(("external","id","ood"),(None,*PANEL)):
                    mask=np.array([not part or x["split"]==part for x in rows])
                    ref=lookup[name,segment]
                    assert len(y[mask])==int(ref["n"]) and y[mask].sum()==int(ref["pos"])
                    v=direct_rank(y[mask],pred[mask])
                    test_count+=1
                    if not ref["auc"]:
                        assert v==(None,None)
                        held+=1
                    else:
                        worst=max(worst,abs(v[0]-float(ref["auc"])),abs(v[1]-float(ref["ap"])))
    assert worst<2.e-12
    stats=dict(score_rows=len(scores),rank_checks=test_count,one_class=held,max_rank_error=worst,
               primal_fits=primal_count,max_prediction_error=max_resid)
    return index,contrasts,stats


def monitor(release):
    data=read_rows(release,"DECISIONS")
    paths=defaultdict(list)
    for r in data:
        paths[r["label"],r["policy"],r["split"],r["index"]].append(r)
    drift=[];ranks=[]
    features=("theta","m0","ms","mf")
    for pol in ("z","p"):
        for label in (*JOBS,"all"):
            pick=[v for k,v in paths.items() if k[1]==pol and label in (k[0],"all")]
            # Compare only trajectories with a distinct first and last eligible decision.
            for event in (0,1):
                groups=[q for q in pick if len(q)>1 and int(int(q[-1]["actual"])>0)==event]
                assert all(int(r["actual"])==0 for c in groups for r in c[:-1])
                for name in features:
                    diff=np.array([float(v[-1][name])-float(v[0][name]) for v in groups])
                    drift.append(dict(label=label,policy=pol,lost=event,n=len(groups),field=name,
                        decreases=(diff<0).sum(),mean=diff.mean(),median=np.median(diff)))
            if label=="all":
                continue
            obs=[r for v in pick for r in v]
            flag=lambda k:np.array([int(r[k])>0 for r in obs])
            vec=lambda k:np.array([float(r[k]) for r in obs])
            hit=flag("actual")
            other=flag("other")
            time=vec("t")
            for choice,sel,signal in (("loss",np.ones(len(obs),bool),hit),
                                      ("avoidable",hit,~other),("matched",hit!=other,hit),
                                      ("s",np.ones(len(obs),bool),flag("s")),
                                      ("f",np.ones(len(obs),bool),flag("f"))):
                y=signal[sel].astype(int)
                mask=np.equal.outer(time[sel][y==1],time[sel][y==0])
                for item in features:
                    pred=-vec(item)[sel]
                    auc,ap=direct_rank(y,pred)
                    u=pred[y==1][:,None]-pred[y==0][None,:]
                    ranks.append(dict(policy=pol,label=label,field=item,task=choice,n=len(y),
                                positives=y.sum(),auc=auc,ap=ap,matched_pairs=mask.sum(),
                                matched_auc=.5+.5*np.sign(u[mask]).mean() if mask.any() else None))
    return drift,ranks


def main(probe,release,out):
    receipts=read(probe/"receipts.json")
    reference=read(release/(STEM+"_SUMMARY.json"))
    assert sha(probe/"receipts.json")==reference["references"]["receipts.json"]
    for source,files in ((probe,receipts["files"]),(release,reference["sha256"])):
        assert all(sha(source/name)==v for name,v in files.items())
    original=ROOT/"archive/micro_trace_20261215/sealed_code/p2_trace_summary.py"
    if sha(Path(__file__).with_name("p2_trace_summary.py"))!=reference["code"]:
        assert sha(original)==reference["code"]
    index,pairs,check=check_scores(probe)
    drift,prior=monitor(release)
    cases={(r["label"],r["policy"],r["part"],r["index"]):r for r in read_rows(probe,"STATES") if r["part"] in PANEL}
    for row in index:
        r=cases[row["label"],row["policy"],row["split"],str(row["index"])]
        assert (r["graph"],r["t"],r["edge"])==(row["graph"],row["tau"],row["edge"])
    out.mkdir(exist_ok=False)
    for name,collection in (("MAP",index),("SAME_GRAPH",pairs),("DRIFT",drift),("IMMEDIATE",prior)):
        table(out,name,collection)
    check.update(sha256={f.name:sha(f) for f in out.glob("*.csv")},code=sha(Path(__file__)),
                 inputs=reference["references"],summary=sha(release/(STEM+"_SUMMARY.json")))
    dump(out/(STEM+"_CHECK.json"),check)
    print(check)


if __name__=="__main__":
    main(*(Path(v) for v in sys.argv[1:]))
