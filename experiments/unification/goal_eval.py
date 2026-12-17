"""Hold the state fixed, then change the metric. Score swaps outside the policy."""
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import hashlib
import csv
import networkx as nx
from goal_core import *
from goal_gate import cells

OUT=HERE/"paired"
WEIGHTS=(1.,0.,.25,.5,.75)


def seal():
    saved=read(FIT/"seal.json")
    assert saved["gate"]==digest(HERE/"gate.json") and read(HERE/"gate.json")["lock"]==proof()
    for name,h in saved["models"].items():
        assert h==digest(FIT/name/"end.pt")
        assert saved["histories"][name]==digest(FIT/name/"history.json")
    return [digest(FIT/"seal.json"),digest(Path(__file__))]


def load(name,seed):
    return model(seed,name,trained=name!="parent").eval().requires_grad_(False)


def splits():
    result={}
    for base,n,num in ((816000,24,64),(817000,24,32),(818000,48,32)):
        for seed in range(base,base+num):
            edges,length,bc,j,sensor=graph(seed,n)
            key=nx.weisfeiler_lehman_graph_hash(nx.Graph(edges.tolist()),iterations=5,digest_size=32)
            result[str(seed)]=dict(topology=key,geometry=hashlib.sha256(length.tobytes()).hexdigest(),
                                   sensor=int(sensor),fixed=list(map(int,bc)),sources=j.nonzero()[0].tolist())
    for k in ("topology","geometry"):
        assert len({v[k] for v in result.values()})==128
    return result


def check(panel,data):
    for x in data["x"]:
        panel.co.require_feasible(x)
    assert all(a.isfinite().all() for a in data.values())
    for j in ("power","potential","violation","x"):
        initial=data[j][0].chunk(len(WEIGHTS))
        assert all(torch.equal(z,initial[0]) for z in initial)


def swap(panel,first):
    # Shrink each projected move to the smaller TV. Each endpoint is solved once.
    s=first["y"]-panel.x
    m=.5*s.abs().sum(1)
    size=len(m)//len(WEIGHTS)
    a,b=s[:2*size].chunk(2)
    c,d=m[:2*size].chunk(2)
    target=torch.minimum(c,d)
    z=panel.x+torch.cat([a*(target/c.clamp_min(1.e-18))[:,None],b*(target/d.clamp_min(1.e-18))[:,None],
                         *[s[:size]*0 for k in WEIGHTS[2:]]])
    panel.co.require_feasible(z)
    torch.testing.assert_close(.5*(z[:2*size]-panel.x[:2*size]).abs().sum(1),target.repeat(2),atol=1e-11,rtol=1e-11)
    eq,p,u=panel.solve(z,False)
    margin=eq.service.margin(eq.state,True).amin(1)
    def two(v):
        return v[:size],v[size:2*size]
    pa,pb=two(p)
    ua,ub=two(u)
    ma,mb=two(margin)
    extra=dict(equal_mass=target,pp=pa,pu=pb,up=ua,uu=ub,okp=ma>=0,oku=mb>=0,
               p_adv=(pb-pa)/panel.p0[:size],u_adv=(ua-ub)/10)
    for key in ("s","f","p","y"):
        u1,u2=two(first[key])
        extra[key+"_tv"]=.5*(u1-u2).abs().sum(1)
    return extra


@torch.no_grad()
def job(arg):
    arm,seed,n,tight,locked=arg
    key=f"{arm}{seed}_{n}_{int(tight)}"
    dest=OUT/key
    if dest.with_suffix(".json").exists():
        lock=read(dest.with_suffix(".json"))
        assert lock["lock"]==locked and lock["raw"]==digest(dest.with_suffix(".npz"))
        return key,digest(dest.with_suffix(".json"))
    net=load(arm,seed)
    star=cells(net)
    base=817000 if n==24 else 818000
    packs,rows=[],[]
    ticks=perf_counter()
    for offset in range(0,32,8):
        ids=list(range(base+offset,base+offset+8))
        panel=make([graph(j,n) for j in ids],[tight]*8,WEIGHTS)
        _,d,first=path(panel,net,True)
        check(panel,d)
        swapped=swap(panel,first)
        if arm!="early":
            assert all(swapped[k+"_tv"].max()<1e-10 for k in ("s","f","p"))
        packs.append({k:v.numpy() for k,v in d.items()}|{"first_"+k:v.numpy()[None] for k,v in first.items()}
                     |{"valid":panel.top.edge_mask.numpy()[None]})
        good=d["violation"]<=1.e-6
        motion=.5*(d["x"][1:]-d["x"][:-1]).abs().sum(2)
        for j,idx in enumerate(ids):
            for q,w in enumerate(WEIGHTS):
                k=j+8*q
                ok=good[:,k]
                record=dict(arm=arm,seed=seed,n=n,guard=int(tight),graph=idx,weight=w,
                    p0=float(d["power"][0,k]),u0=float(d["potential"][0,k]),
                    power=float(d["power"][-1,k]),potential=float(d["potential"][-1,k]),
                    gain=float(d["gain"][-1,k]),gain1=float(d["gain"][1,k]),
                    served=int(ok[-1]),held=int(ok.all()),lost=int((ok[:-1]&~ok[1:]).sum()),
                    area=float(d["violation"][1:,k].sum()),tv1=float(motion[0,k]),tv=float(motion[:,k].sum()),
                    **{name:v[j].item() for name,v in swapped.items()})
                rows.append(record)
    width=max(v["x"].shape[2] for v in packs)
    def padded(a):
        if a.ndim<3:
            return a
        return np.pad(a,[(0,0),(0,0),(0,width-a.shape[2])]+[(0,0)]*(a.ndim-3))
    data={k:np.stack([padded(v[k]) for v in packs]) for k in packs[0]}
    np.savez_compressed(dest.with_suffix(".npz"),**data)
    with dest.with_suffix(".csv").open("w") as fh:
        wr=csv.DictWriter(fh,fieldnames=rows[0],lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)
    save(dest.with_suffix(".json"),dict(lock=locked,raw=digest(dest.with_suffix(".npz")),
         table=digest(dest.with_suffix(".csv")),star=star,n=len(rows),loaded=len(rows)*16,
         reference=len(rows)*15,forward=len(rows)*60,transpose=len(rows)*30,
         panel_init=len(rows),offline=len(rows),seconds=perf_counter()-ticks))
    print(key,len(rows),round(sum(r["gain"] for r in rows)/len(rows),4),sum(r["served"] for r in rows),flush=True)
    return key,digest(dest.with_suffix(".json"))


if __name__=="__main__":
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    locked=seal()
    save(OUT/"panels.json",splits())
    jobs=[(arm,s,n,k,locked) for s in (0,1) for arm in ("parent",*ARMS) for n in (24,48) for k in (False,True)]
    with ProcessPoolExecutor(8) as pool:
        logs=dict(pool.map(job,jobs))
    assert len(logs)==24 and seal()==locked
    save(OUT/"seal.json",dict(lock=locked,logs=logs,panels=digest(OUT/"panels.json")))
    print("PASS",digest(OUT/"seal.json"))
