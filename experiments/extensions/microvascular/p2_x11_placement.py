"""Offline reachability witnesses only: never used by a policy."""
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import scipy.optimize as opt
from p2_x11_panel import ROOT, X10, HIST, panel, event_data, ops, write, sha, read, save, np, torch, Path


OUT=ROOT/"placement"
NAMES=("same","interval","box")
TOL=1.e-6


def signature():
    assert sha(ROOT/"panels.json")=="0732b141ca6ad3fb941ca83fbd990a6d10871d42d69168f55a9f632b9b0bf1e6"
    return dict(source=sha(Path(__file__)),inputs=sha(ROOT/"panels.json"),
                x10=sha(X10/"sealed.json"))


def cases():
    out=[]
    for seed in (0,1):
        folder=X10/f"sq{seed}"
        assert sha(folder/"manifest.json")==read(X10/"sealed.json")["jobs"][folder.name]
        manifest=read(folder/"manifest.json")["raw"]
        for split in ("id_24","ood_42"):
            tag="e_event_"+split+"_D"
            file=folder/(tag+".npz")
            assert sha(file)==manifest[tag]["hash"]
            with np.load(file) as data:
                z={k:data[k] for k in ("Q","P","G","x","qmin","tgt","source","full","theta","ok","weight")}
            for j,v in enumerate(z["ok"].T):
                loss=np.flatnonzero(v[:-1]&~v[1:])
                if not len(loss):
                    continue
                t=int(loss[0])
                assert v[t] and not v[t+1]
                gap=z["qmin"][j]-abs(z["Q"][t+1,j])
                mask=(gap>TOL)&z["tgt"][j]
                i=int(np.where(mask,gap/np.maximum(.1,z["qmin"][j]),-np.inf).argmax())
                assert mask[i]
                info=HIST["event_"+split]
                out.append(dict(seed=seed,split=split,j=j,t=t,i=i,graph=info["keys"][j],
                          x=z["x"][t,j],y=z["x"][t+1,j],s=z["source"][t,j],f=z["full"][t,j],
                          theta=float(z["theta"][t,j]),floor=z["qmin"][j],cap=z["tgt"][j],
                          Q=z["Q"][t:t+2,j],G=z["G"][t:t+2,j],P=z["P"][t:t+2,j]))
    assert len(out)==59
    return out


def initialize():
    global env
    torch.set_num_threads(1)
    env={}
    for k in ("id_24","ood_42"):
        data,meta=panel(k)
        g,mask,_=event_data(data["D"],meta)
        env[k]=(g,mask)


def lin_step(x,y,s,f,V,left,right,point,margin,J,cap,offset,mode,radius,change):
    # p,n are the positive and negative motions from x in units of the original TV.
    # Fixed orthant first. In the MILP each edge chooses at most one side of x.
    m=len(x)
    k=2*m+1
    size=k+m if change else k
    low=np.maximum((left-x)/V,(point-x)/V-radius)
    high=np.minimum((right-x)/V,(point-x)/V+radius)
    if not change:
        pos=y>=x
        low[pos]=np.maximum(0,low[pos])
        high[~pos]=np.minimum(0,high[~pos])
    ubp,ubn=np.maximum(high,0),np.maximum(-low,0)
    lb=np.r_[np.maximum(0,low),np.maximum(0,-high),-np.inf,np.zeros(size-k)]
    ub=np.r_[ubp,ubn,np.inf,np.ones(size-k)]
    if (lb>ub+1.e-10).any():
        return None,-1
    lb=np.minimum(lb,ub)
    cost=np.zeros(size)
    cost[k-1]=-1
    a=np.zeros((2+int(mode=="same"),size))
    a[0,:m]=a[1,m:2*m]=1.
    rhs=[1.,1.]
    if mode=="same":
        idx=(f>s).astype(float)
        a[2,:m]=idx
        a[2,m:2*m]=-idx
        rhs.append(idx@(y-x)/V)
    # Maximise a lower bound on all linearised signed service margins.
    mat=np.zeros((len(cap),size))
    mat[:,:m]=-V*J
    mat[:,m:2*m]=V*J
    mat[:,k-1]=1.
    rhs2=margin-offset+J@(x-point)
    if change:
        binary=np.zeros(size)
        binary[k:]=1
        sign=np.zeros((2*m,size))
        sign[:,:2*m]=np.eye(2*m)
        sign[:m,k:]=-np.diag(ubp)
        sign[m:,k:]=np.diag(ubn)
        result=opt.milp(cost,integrality=binary,bounds=opt.Bounds(lb,ub),
            constraints=[opt.LinearConstraint(a,rhs,rhs),opt.LinearConstraint(mat,-np.inf,rhs2),
                         opt.LinearConstraint(sign,-np.inf,np.r_[np.zeros(m),ubn])],
            options={"node_limit":160,"mip_rel_gap":1.e-6})
    else:
        result=opt.linprog(cost,mat,rhs2,a,rhs,bounds=np.stack([lb,ub],1),method="highs",
                   options={"primal_feasibility_tolerance":1.e-9})
    if result.x is None:
        return None,result.status
    return x+V*(result.x[:m]-result.x[m:2*m]),result.status


def search(task):
    n,case=task
    split,j,i=case["split"],case["j"],case["i"]
    g,mask=env[split]
    g=g.slice(slice(j,j+1))
    occ=mask[j:j+1]
    chart=g.coordinates()
    m=int(g.edge_mask.sum())
    assert g.edge_mask[0,:m].all() and i<m
    np.testing.assert_array_equal(g.capillary_mask[0].numpy(),case["cap"])
    np.testing.assert_array_equal(g.q_min_capillary[0].numpy(),case["floor"])
    x,y,s,f=[case[k][:m].copy() for k in ("x","y","s","f")]
    tv=lambda a,b:.5*abs(a-b).sum()
    V=tv(x,y)
    budget=tv(s,y)
    assert V>1.e-12 and abs(budget-case["theta"]*tv(s,f))<3.e-12
    cap=np.flatnonzero(case["cap"])
    where=int(np.flatnonzero(cap==i)[0])
    qmin=case["floor"][cap]
    scale=np.maximum(.1,qmin)
    pre=abs(case["Q"][0,i]/case["G"][0,i])
    ref=case["G"][1,i]
    original=abs(case["Q"][1,cap])<qmin-TOL
    required=np.zeros(len(cap))
    required[where]=max(0.,(pre*ref-qmin[where]+TOL)/scale[where])
    lower=chart.lower[0,:m].numpy()
    upper=chart.upper[0,:m].numpy()
    records=[]
    saved=[]
    costs=dict(solves=0,adjoint_rhs=0,lp=0,milp=0,invalid=0,nonoptimal=0)
    def physical(z,gradient=False):
        point=torch.tensor(z,dtype=torch.double,requires_grad=gradient)
        a=torch.nn.functional.pad(point,(0,g.edge_mask.shape[1]-m))[None]
        sol=ops.solve(g,chart,a,occ)
        costs["solves"]+=1
        assert sol["mass_residual"].max()<1.e-8
        q,conduct,pres=(sol[k][0].detach().numpy() for k in ("Q","G","P"))
        margin=(abs(q[cap])-qmin+TOL)/scale
        obj=float(sol["dissipation"].detach())*ops.POWER
        J=None
        if gradient:
            v=sol["Q"][0,cap].abs()/torch.from_numpy(scale)
            J=torch.autograd.grad(v,point,grad_outputs=torch.eye(len(cap),dtype=torch.double),
                                  is_grads_batched=True)[0].detach().numpy()
            costs["adjoint_rhs"]+=len(cap)
            assert np.isfinite(J).all()
        return margin,J,q,conduct,pres,obj
    started=perf_counter()
    for k,point in enumerate((x,y)):
        temp=physical(point,k==1)
        for field,array in zip(("Q","G","P"),temp[2:5]):
            np.testing.assert_allclose(array,case[field][k],atol=1.e-8,rtol=1.e-9)
    init=temp
    old_power=init[5]
    assert init[0][where]<0
    prefix={k:case[k] for k in ("seed","split","j","t","i","graph","theta")}
    prefix.update(id=n,m=m,move=V,original_bad=int(original.sum()),pre_dp=pre,
        threshold=(qmin[where]-TOL)/ref,dp=abs(case["Q"][1,i])/ref,power=old_power,
        ceiling=bool(max(s[i],f[i])-y[i]<=1.e-12),rise=bool(y[i]-x[i]>1.e-12 and ref>case["G"][0,i]))
    for mode in NAMES:
        lo,hi=(lower.copy(),upper.copy()) if mode=="box" else (np.minimum(s,f),np.maximum(s,f))
        lo[i]=hi[i]=y[i]
        assert (y>=lo-1.e-12).all() and (y<=hi+1.e-12).all()
        # A feasible witness in a smaller set is also one for every enclosing set.
        for aim in ("service","restore"):
            if any(r[aim] for r in records):
                continue
            offset=np.zeros_like(required) if aim=="service" else required
            for flip in (False,True):
                point=y
                best=min(init[0]-offset)
                for r,rad in enumerate((.02,.10,.5,2.,.08,.025)):
                    details=init if point is y else physical(point,True)
                    z,code=lin_step(x,y,s,f,V,lo,hi,point,details[0],details[1],cap,offset,mode,rad,flip)
                    costs["milp" if flip else "lp"]+=1
                    costs["nonoptimal"]+=int(code!=0)
                    if z is None:
                        continue
                    z[i]=y[i]
                    if (abs(z.sum()-1)>2.e-11 or abs(tv(x,z)-V)>2.e-11 or
                        (mode=="same" and abs(tv(s,z)-budget)>2.e-11) or
                        (z<lo-1.e-12).any() or (z>hi+1.e-12).any()):
                        costs["invalid"]+=1
                        continue
                    margin,_,q,conduct,pres,power=physical(z)
                    assert abs(conduct[i]-ref)<1.e-10
                    dp=abs(q[i])/conduct[i]
                    bad=margin<0
                    record=dict(mode=mode,aim=aim,flip=flip,iteration=r,service=bool(not bad.any()),
                        restore=bool(not bad.any() and dp>=pre-1.e-10),fail=int(bad.sum()),
                        target=bool(not bad[where]),new=int((bad&~original).sum()),dp=dp,
                        worst=min(margin),pct=100*(power/old_power-1),relocation=tv(y,z),move_diff=tv(x,z)-V,
                        theta_diff=tv(s,z)-budget,eq=abs(z.sum()-1),extra=max(0.,max(np.maximum(np.minimum(s,f)-z,z-np.maximum(s,f)))))
                    records.append(record)
                    saved.append((z,q[:m],pres))
                    if min(margin-offset)>best:
                        point=z
                        best=min(margin-offset)
                    if record[aim]:
                        break
                if any(a[aim] for a in records):
                    break
        if any(r["restore"] for r in records):
            break
    assert saved
    zs,qs,ps=map(np.stack,zip(*saved))
    path=OUT/f"w{n:02}.npz"
    digest=write(path,dict(x=x,y=y,s=s,f=f,z=zs,q=qs,p=ps,cap=cap,qmin=qmin,ref=ref,lo=lower,hi=upper,
                           original=case["Q"][1,:m]))
    record=dict(info=prefix,costs=costs,seconds=perf_counter()-started,digest=digest,trials=records)
    save(path.with_suffix(".json"),record)
    print(n,split,len(records),next((r["mode"] for r in records if r["service"]),"none"),flush=True)
    return path.stem,sha(path.with_suffix(".json"))


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    assert not (OUT/"complete.json").exists()
    tasks=cases()
    with ProcessPoolExecutor(max_workers=5,initializer=initialize) as pool:
        files=dict(pool.map(search,enumerate(tasks)))
    assert len(files)==59
    for key,digest in files.items():
        meta=OUT/(key+".json")
        assert sha(meta)==digest and read(meta)["digest"]==sha(meta.with_suffix(".npz"))
    save(OUT/"complete.json",dict(lock=signature(),files=files))
    print("PLACEMENT",sha(OUT/"complete.json"))
