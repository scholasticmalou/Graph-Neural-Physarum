"""Post-hoc quota-to-motion derivative at a fixed archived state. No equilibrium solve."""
import csv
from p2_x20_eval import ROOT,TRAIN,OUT,FULL,contract,prev,read,sha,ops,torch,np,old,load
from p2_x20_model import control,midpoint


def local(g,co,flow,d,t,head):
    x,s,f,q=[d[k][t] for k in ("x","source","full","raw")]
    theta=d["theta"][t].clone().requires_grad_()
    sol=ops.exact_state(d,t,flow)
    a={k:d[k][t] for k in ("features","error")}
    m=(sol["Q"].abs()-flow.min+1.e-6)/flow.scale
    def evaluate(z):
        proposal=old.settle(s,f,q,z)
        preview=old.parent.realized_preview(flow,g,co,x,proposal,sol)
        features=old.features(g,flow,sol,x,proposal,preview,a,m)[0]
        alpha=head(control(features,"ratio10")).squeeze(-1).sigmoid()
        plan=ops.tv(x,proposal)
        return proposal,plan,alpha,plan*alpha
    y,plan,alpha,move=evaluate(theta)
    for k,u in (("proposal",y),("planned",plan),("alpha",alpha),("move",move)):
        torch.testing.assert_close(u,d[k][t],atol=1.e-10,rtol=1.e-9)
    dp,da,de=[torch.autograd.grad(v.sum(),theta,retain_graph=True)[0] for v in (plan,alpha,move)]
    with torch.no_grad():
        delta=f-s
        # Recover both side levels from the applied fraction through the known scores.
        from p2_x19_model import Level
        slope=torch.zeros_like(x)
        cap=ops.tv(s,f)
        for sign in (1,-1):
            b=(sign*delta).relu()
            mu=Level.apply(b,q,theta)
            z=q-mu[:,None]
            w=b*z.sigmoid()*(-z).sigmoid()
            denom=w.sum(1,True)
            assert (denom>0).all()
            slope+=sign*cap[:,None]*w/denom
        formula=.5*((y-x).sign()*slope).sum(1)
        torch.testing.assert_close(dp,formula,atol=1.e-10,rtol=1.e-7)
        torch.testing.assert_close(de,alpha*formula+plan*da,atol=1.e-10,rtol=1.e-7)
        assert (dp.abs()<=cap+1.e-10).all()
        eps=torch.minimum(theta,1-theta).clamp_max(1.e-5)*.1
        assert eps.min()>1.e-10
        greater=evaluate(theta+eps)[3]
        lower=evaluate(theta-eps)[3]
        fd=(greater-lower)/(2*eps)
        return dict(theta=theta,alpha=alpha,plan=plan,move=move,d_plan=dp,d_alpha=da,
                    direct=alpha*formula,indirect=plan*da,d_move=de,fd=fd,fd_err=(fd-de).abs(),
                    analytic_err=(dp-formula).abs(),capacity=cap)


def main():
    torch.set_num_threads(1)
    assert sha(OUT/"complete.json")=="a3a19dd493684a1d92c250528340d424e6a95112ae2e619bb1d47148c30761ac"
    assert contract()==read(OUT/"complete.json")["lock"]
    rows=[]
    with ops.count() as cost:
        for seed in (0,1):
            head=load(seed).fixed["step"]
            for tag in prev.TAGS:
                graphs,info=prev.get_graphs(tag)
                for side in (("N","event") if tag==300 else ("event",)):
                    job=f"direct{seed}_"+(side if tag==300 else "small")
                    block=f"{tag}_{side}"
                    g=graphs[side][0]
                    co,flow=g.coordinates(),ops.Flow(g)
                    file=OUT/(job+".json")
                    assert sha(file)==read(OUT/"complete.json")["jobs"][job]
                    field=read(file)["fields"][block]
                    assert info["keys"]==field["history"] and (side!="event" or field["events"]==info["events"])
                    raw=FULL/(job+"_"+block+".npz")
                    assert sha(raw)==field["raw"]
                    with np.load(raw) as z:
                        keys="x source full raw error features theta Q G P power proposal planned alpha move ok"
                        d={k:torch.from_numpy(z[k]) for k in keys.split()}
                    exits=d["ok"][:-1]&~d["ok"][1:]
                    first=exits&(exits.long().cumsum(0)==1)
                    for t in range(15):
                        values=local(g,co,flow,d,t,head)
                        for j in range(g.batch_size):
                            event=info["events"][j] if side=="event" else None
                            graph=info["keys"][event["graph_idx"] if event else j]
                            group=("first" if first[t,j] else "later" if exits[t,j] else
                                   "stable" if d["ok"][t,j] else "unserved")
                            rows.append(dict(batch=tag,seed=seed,side=side,j=j,t=t+1,graph=graph,group=group,
                                **{k:float(v[j].detach()) for k,v in values.items()}))
    assert len(rows)==15*(446+48) and not cost["all_systems"] and not cost["adjoints"]
    path=ROOT/"GENFP_MICRO_DIRECT_ADOPTION_2026-12-15_MOTION.csv"
    with path.open("w",encoding="utf8",newline="") as fp:
        out=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    print(len(rows),sha(path),dict(cost))
    print(max(r["fd_err"] for r in rows),max(r["analytic_err"] for r in rows))


if __name__=="__main__":
    main()
