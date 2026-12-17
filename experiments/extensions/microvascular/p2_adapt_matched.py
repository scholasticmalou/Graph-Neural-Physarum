"""Match T0 volumes across fixed X25 score removals. Re-evaluate just the uniform D start."""
import csv
from concurrent.futures import ProcessPoolExecutor
from p2_adapt_geometry import HOME,bind,original,ops,np,torch,old,sha,Path,save,read,predicted_margin
from p2_adapt_routing import PARENT

CASES = ("current","u","c","flat")


@torch.no_grad()
def match(job):
    tag,seed=job
    torch.set_num_threads(1)
    with ops.count() as setup:
        graphs,ids=original.prev.get_graphs(tag)
    assert setup["all_systems"]==0
    g,_,mask=graphs["D"]
    co,flow=g.coordinates(),ops.Flow(g)
    data,raw=bind(HOME,"global_heads",seed,tag,"D")
    assert ids["keys"]==data["history"]
    with np.load(raw) as z:
        s,f,x,t,u,c,alpha,q,p=[torch.from_numpy(z[k][0]) for k in
            ("source","full","x","theta","rank","change","alpha","Q","P")]
        was=1-z["power"][1]/z["power"][0]
    candidates=torch.stack([old.settle(s,f,w,t) for w in (u+c,u,c,u*0)])
    moves=alpha[None]*ops.tv(candidates,x)
    goal=moves.amin(0)
    assert goal.min()>0.
    d=flow.drop(p)
    p0=(q*d).sum(1)
    rows=[]
    with ops.count() as budget:
        for name,mv,proposal in zip(CASES,moves,candidates,strict=True):
            rate=alpha*goal/mv
            y=x+rate[:,None]*(proposal-x)
            co.require_feasible(y)
            actual=ops.tv(y,x)
            assert (actual-goal).abs().max()<2e-12
            conduct=ops.nominal(g,co,y)
            upper=(conduct*d.square()).sum(1)/p0
            lower=p0/(q.square()/conduct.masked_fill(~flow.edge,1.)).sum(1)
            sol=ops.solved(g,co,mask,y)
            ratio=sol["dissipation"]/p0
            assert (lower<=ratio+1e-9).all() and (ratio<=upper+1e-9).all()
            margin=predicted_margin(flow,sol["Q"])
            for i,key in enumerate(ids["keys"]):
                rows.append(dict(seed=seed,batch=tag,graph=key,case=name,j=i,original=was[i],
                                 old_tv=float(mv[i]),tv=float(actual[i]),goal=float(goal[i]),
                                 rate=float(rate[i]),lo=float(lower[i]),hi=float(upper[i]),
                                 margin=float(margin[i]),gain=float(1-ratio[i])))
    assert len(rows)==budget["equilibria"]==budget["all_systems"]
    return rows


if __name__=="__main__":
    assert sha(HOME/"release/complete.json")==PARENT
    jobs=[(tag,i) for tag in original.prev.TAGS for i in [0,1]]
    with ProcessPoolExecutor(4) as pool:
        rows=sum(pool.map(match,jobs),[])
    assert len(rows)==896
    dest=HOME/"matched"
    dest.mkdir(exist_ok=False)
    file=dest/"volume.csv"
    with file.open("x",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    save(dest/"complete.json",dict(parent=PARENT,code=sha(Path(__file__)),csv=sha(file),equilibria=len(rows)))
    for name in CASES:
        for only_bad in (False,True):
            v=[r for r in rows if r["case"]==name and (not only_bad or r["original"]<=1e-8)]
            print(name,len(v),sum(r["hi"]<1-1e-8 for r in v),sum(r["lo"]>1 for r in v),
                  sum(r["gain"]>1e-8 for r in v),sum(r["margin"]>=0 for r in v),np.mean([r["gain"] for r in v]))
