"""Independent post-audit of system data and decision tables; no solver, no network."""
from p2_assess_pair_report import (np, sys, Path, value, vec, data, table, dump, sha, read,
                                   NAME, TIE, identity)
from p2_assess_pair_tables import BASE, RECEIPT, RESERVE, TOL


def evaluate_score(m,minimum,energy,use_reserve):
    def option(i):
        high=np.max(np.maximum(0.,-m[:,i]),axis=1)
        debit=np.max(np.maximum(0.,minimum-m[:,i]),axis=1) if use_reserve else np.zeros_like(high)
        return high,debit,energy[:,i]
    a,b=option(0),option(1)
    ans=np.zeros(len(m),int)
    for x,y in zip(a[::-1],b[::-1],strict=True):
        ans=np.where(abs(x-y)<=TIE,ans,(x>y).astype(int))
    return ans


def local_response(C,q,d,trial,M):
    # Explicitly apply two simultaneous half corrections x += D^{-1}(b-Kx)/2.
    # This is independent of the production scatter and the closed form in tables.
    diag=(C[:,None]@np.abs(M))[:,0]
    diag=np.where(diag>0,diag,1.)
    inj=(trial-C[:,None])*d[:,None]
    x=np.zeros((*trial.shape[:2],M.shape[-1]))
    for _ in range(2):
        residual=(inj-(x@M.swapaxes(1,2))*C[:,None])@M
        x=x+.5*residual/diag[:,None]
    return q[:,None]+inj-(x@M.swapaxes(1,2))*C[:,None]


def physics(stamp,receipts,cases):
    logs=[]
    for slot,meta in stamp["runs"].items():
        c=BASE/(slot+"_choice.npz")
        o=BASE/(slot+"_audit.npz")
        assert sha(c)==meta["choice"] and sha(o)==receipts["complete"][slot]["file"]
        with np.load(c) as a, np.load(o) as v:
            q,C,d,cap,edge,X,Z=(a[k] for k in ("q","G","drop","cap","edge","x","y"))
            G,Q,P,Y=(v[k] for k in ("conduct","flow","pressure","y"))
            n,m=q.shape
            M=np.zeros((n,m,a["free"].shape[1]))
            ids=np.arange(n)[:,None]
            for k,sign in (("u",1.),("v",-1.)):
                M[ids,np.arange(m)[None],a[k]]+=sign*edge
            drop=P@M.swapaxes(1,2)
            check=G*drop
            M=M*a["free"][:,None]
            np.testing.assert_allclose(check,Q,rtol=1.e-11,atol=1.e-10)
            actual=(Q*drop).sum(-1)
            np.testing.assert_allclose(actual,v["actual"],rtol=1.e-10,atol=1.e-10)
            np.testing.assert_allclose(Y,Z,rtol=0,atol=1.e-10)
            np.testing.assert_allclose(Q@M,0.,atol=1.e-8)
            assert (actual[:,0]<actual[:,1]).all()
            upper=(G*d[:,None]**2).sum(-1)
            px=(d*q).sum(1)[:,None]
            inv=(q[:,None]**2/np.where(G>0,G,1.)).sum(-1)
            lower=px**2/inv
            np.testing.assert_allclose(upper,v["known_upper"],atol=1.e-10)
            np.testing.assert_allclose(lower,v["known_lower"],atol=1.e-10)
            norm=np.sum(((Q-.5*(G*d[:,None]+q[:,None]*(px/inv)[:,:,None]))**2)/
                        np.where(G>0,G,1.),axis=-1)
            ip=float(np.max(abs(norm-.25*(upper-lower))/px))
            assert ip<1.e-8
            sep=(lower[:,1]-upper[:,0])/px[:,0]
            sep_proxy=(a["cert_lower"][:,1]-a["cert_upper"][:,0])/px[:,0]
            assert (sep>TIE).all() and (sep_proxy>TIE).all()
            # Calibrate how much of the error comes from unobserved candidate conductance.
            # Operate on the exact same chosen candidates; no changed action is applied.
            nominal=local_response(C,q,d,a["gx"],M)
            known=local_response(C,q,d,G,M)
            np.testing.assert_allclose(nominal,a["q_pair"],rtol=1.e-10,atol=1.e-10)
            floor=a["floor"]
            scale=np.maximum(.1,floor)
            minm=np.where(cap,(abs(q)-floor+TOL)/scale,0.).clip(0,RESERVE)
            score=lambda flows:np.where(cap[:,None],(abs(flows)-floor[:,None]+TOL)/scale[:,None],0.)
            mp,mk,truth=map(score,(nominal,known,Q))
            up=a["cost"]
            judgment=lambda service,price:evaluate_score(service,minm,price,True)
            pair=judgment(mp,up)
            np.testing.assert_array_equal(pair,a["use_Pair"])
            np.testing.assert_array_equal(evaluate_score(mp,minm,up,False),a["use_Floor"])
            exact_g=judgment(mk,up)
            observed=judgment(truth,up)
            safe=truth.min(-1)>=0
            for i in range(n):
                k=(meta["label"],meta["policy"],meta["split"],str(a["index"][i]),str(a["t"][i]))
                row=cases[k]
                assert int(row["Pair"])==pair[i] and int(row["TrueService"])==observed[i]
                np.testing.assert_array_equal(safe[i],np.array([value(row,"okA"),value(row,"okB")]))
            select=safe[:,1]&~safe[:,0]
            other=~safe[:,1]&safe[:,0]
            cases0=select&(a["key_Pair"][:,:,1]<=TIE).all(1)
            swap=lambda use:(select&use.astype(bool)).sum()
            harm=lambda use:(other&use.astype(bool)).sum()
            scale_err=lambda x:np.abs(x).sum()
            logs.append(dict(label=meta["label"],split=meta["split"],policy=meta["policy"],n=n,
               main_n=int(2*cap.sum()),sep=float(sep.min()),sep_public=float(sep_proxy.min()),
               orthogonal_error=ip,propagation=float(abs(nominal-a["q_pair"]).max()),known_g_switches=int((pair!=exact_g).sum()),
               conductance_delta=float(abs(G-a["gx"]).max()),
               nominal_error=float(scale_err(truth-mp)),known_error=float(scale_err(truth-mk)),
               local_delta=float(scale_err(mp-mk)),b_only=select.sum(),
               nominal_avoided=swap(pair),known_avoided=swap(exact_g),known_new=harm(exact_g),
               zero_miss=cases0.sum(),known_zero=sum(cases0&exact_g.astype(bool))))
    return logs


def cross(rows,results):
    verified=0
    for result in results:
        sub=[r for r in rows if r["policy"]==result["policy"] and
             result["group"] in ("all",r["label"],r["label"][:-1]) and
             result["scope"] in ("all","id" if r["split"]=="event_id_24" else "ood",
                                  "first" if r["first"]=="True" else "later")]
        a,b=vec(sub,"okA"),vec(sub,"okB")
        w=vec(sub,result["rule"])
        p=vec(sub,"powerA")
        q=vec(sub,"powerB")
        live=(a*b)>0
        avg=(1-w)*a+w*b
        expect=[len(sub),sum(w),sum(1-avg),sum(avg-a),sum(avg*(1-a)),sum((1-avg)*a),
                100*np.expm1(np.mean(np.log(q[live]/p[live])*w[live])),
                100*np.expm1(np.mean(np.log(p[live]/q[live])*(1-w[live])))]
        obs=[float(result[k]) for k in ("n","select","failure","net","avoided","new","pctA","pctB")]
        np.testing.assert_allclose(expect,obs,atol=1.e-9,rtol=0.)
        verified+=1
    return verified


if __name__=="__main__":
    tables,report,split,dest=map(Path,sys.argv[1:])
    records={}
    for name,p in (("tables",tables),("report",report),("split",split)):
        suf=dict(tables="AUDIT",report="CHECK",split="SPLIT_CHECK")[name]
        doc=p/(NAME+"_"+suf+".json")
        records[name]=sha(doc)
        for file,digest in read(doc)["files"].items():
            assert sha(p/file)==digest
    assert read(report/(NAME+"_CHECK.json"))["source"]==records["tables"]
    assert read(split/(NAME+"_SPLIT_CHECK.json"))["data"]==records["report"]
    state={identity(r):r for r in data(report,"MATCHED")}
    assert len(state)==4072
    stamp=read(BASE/"choices.json")
    receipts=read(RECEIPT)
    assert sha(BASE/"choices.json")==receipts["selection"]
    audit=physics(stamp,receipts,state)
    n=cross(list(state.values()),data(report,"RESULTS"))
    dest.mkdir(exist_ok=False)
    table(dest,"PHYSICS",audit)
    dump(dest/(NAME+"_VERIFY.json"),dict(sha=sha(Path(__file__)),source=records,n_result_rows=n,
                         physics=sha(dest/(NAME+"_PHYSICS.csv"))))
    print("VERIFIED",n,len(state),sum(v["known_g_switches"] for v in audit))
