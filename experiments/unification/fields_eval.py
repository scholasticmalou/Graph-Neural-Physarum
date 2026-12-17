"""U10: run the original U8 harness without modifying its archived modules on disk."""
from fields_core import *
import csv
import goal_axis
from fields_fit import gate


def seal():
    packet=read(FIT/"seal.json")
    assert packet["gate"]==gate()
    for k,h in packet["models"].items():
        assert digest(FIT/k/"end.pt")==h
        assert digest(FIT/k/"history.json")==packet["histories"][k]
    return [digest(FIT/"seal.json"),digest(Path(__file__))]


def load(arm,seed):
    return model(seed,arm,trained=True)


def assess(args):
    arm,seed,n,tight,lock=args
    # Each process has a separate module namespace. Preserve U8 Early's checks and file layout.
    goal_eval.OUT=HERE/"paired"/arm
    goal_eval.load=lambda _,s:load(arm,s)
    key,h=goal_eval.job(("early",seed,n,tight,lock))
    if arm=="separate":
        with np.load(goal_eval.OUT/f"{key}.npz") as a,np.load(U8/f"paired/{key}.npz") as b:
            for k in a:
                np.testing.assert_allclose(a[k],b[k],atol=1.e-9,rtol=1.e-9)
    return arm+"/"+key,h


def rankings(files):
    out=[]
    cache={}
    for label,checksum in files.items():
        dr=HERE/"paired"/label
        assert digest(dr.with_suffix(".json"))==checksum
        arm,name=label.split("/")
        code,n,tight=name.split("_")
        n=int(n)
        with np.load(dr.with_suffix(".npz")) as data:
            x=data["x"][:,0]
            taken={k:data["first_"+k][:,0] for k in ("s","f","p","y")}
        for j in range(32):
            graph_id=(817000 if n==24 else 818000)+j
            if graph_id not in cache:
                cache[graph_id]=goal_axis.law(graph(graph_id,n))
            initial,p,u,i,k,truth,valid,conflict,err=cache[graph_id]
            b,r=divmod(j,8)
            np.testing.assert_allclose(initial,x[b,r,:len(initial)],atol=1.e-12)
            for level,field in taken.items():
                ratio=field[b,[r,r+8],:len(initial)]/initial[None]
                z=ratio[:,i]-ratio[:,k]
                pred=np.where(abs(z)>1e-9,np.sign(z),0.)
                for rel,m in (("opposing",valid&conflict),("same",valid&~conflict)):
                    correct=(truth[:,m]==pred[:,m])
                    out.append(dict(arm=arm,seed=code[-1],guard=tight,graph=graph_id,n=n,level=level,
                           relation=rel,count=int(m.sum()),fd=err,energy=correct[0].mean(),source=correct[1].mean(),
                           dual=correct.all(0).mean(),flipped=(pred[0,m]*pred[1,m]<0).mean()))
    assert len(out)==6144
    write("axes",out)


def write(key,rows):
    with (HERE/"paired"/(key+".csv")).open("w") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    torch.set_num_threads(1)
    dr=HERE/"paired"
    dr.mkdir(exist_ok=True)
    locked=seal()
    assert goal_eval.splits()==read(U8/"paired/panels.json")
    stars=[]
    for arm in COORDINATES:
        (dr/arm).mkdir(exist_ok=True)
        for seed in (0,1):
            net=load(arm,seed)
            for size in (3,6):
                for row in inspect_star(net,size):
                    stars.append(dict(arm=arm,seed=seed,**row))
    write("stars",stars)
    jobs=[(arm,s,n,t,locked) for s in (0,1) for arm in COORDINATES for n in (24,48) for t in (False,True)]
    with ProcessPoolExecutor(8) as pool:
        files=dict(pool.map(assess,jobs))
    assert len(files)==24 and seal()==locked
    rankings(files)
    save(dr/"complete.json",dict(lock=locked,files=files,axes=digest(dr/"axes.csv"),stars=digest(dr/"stars.csv")))
    print("PASS",digest(dr/"complete.json"))
