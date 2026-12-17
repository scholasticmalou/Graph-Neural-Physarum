"""Post-seal D0 capacity check only. One solve per shared state, not a third training arm."""
import csv
from p2_x19_eval import ROOT,OUT,FULL,prev,read,sha,ops,torch,np,old,contract,load,write
from p2_x19_model import control
from p2_x12_data import bundle,panel


def parent(tag,seed,arm,info):
    job=f"{arm}{seed}_"+("D" if tag==300 else "small")
    field=f"{tag}_D"
    file=OUT/(job+".json")
    assert sha(file)==read(OUT/"complete.json")["jobs"][job]
    meta=read(file)["fields"][field]
    p=FULL/(job+"_"+field+".npz")
    assert meta["history"]==info["keys"] and sha(p)==meta["raw"]
    with np.load(p) as z:
        return {k:torch.from_numpy(z[k][:1]) for k in
                "x P G Q source full raw error features power".split()}


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    assert sha(OUT/"complete.json")=="379ac0ee4b0c7679a4366af36af4783e348a80ce96b7fb4320e3e850ca56e0a0"
    assert contract()==read(OUT/"complete.json")["lock"]
    rows=[]
    detailed={}
    heads=[load("bare",s).fixed["step"] for s in (0,1)]
    for s in (0,1):
        ref=load("anchor",s).fixed["step"]
        assert all(torch.equal(v,ref.state_dict()[k]) for k,v in heads[s].state_dict().items())
    with ops.count() as count:
        for tag in prev.TAGS:
            table,info=bundle(tag) if isinstance(tag,int) else panel(tag)
            g=table["D"]
            co,flow=g.coordinates(),ops.Flow(g)
            assert not g.node_inflow.any()
            for seed in (0,1):
                d=parent(tag,seed,"bare",info)
                other=parent(tag,seed,"anchor",info)
                for k,v in d.items():
                    torch.testing.assert_close(v,other[k],rtol=1.e-10,atol=1.e-10)
                sol=ops.exact_state(d,0,flow)
                a={k:v[0] for k,v in d.items()}
                s,f,x=a["source"],a["full"],a["x"]
                theta=torch.full_like(a["power"],.90)
                proposal=old.settle(s,f,a["raw"],theta)
                ops.check_mass(proposal,s,f,theta)
                m=(a["Q"].abs()-flow.min+1.e-6)/flow.scale
                preview=old.parent.realized_preview(flow,g,co,x,proposal,sol)
                features=old.features(g,flow,sol,x,proposal,preview,a,m)[0]
                alpha=heads[seed](control(features,"ratio10")).squeeze(1).sigmoid()
                y=x+alpha[:,None]*(proposal-x)
                co.require_feasible(y)
                result=ops.solved(g,co,None,y)
                power=result["dissipation"]*ops.POWER
                slack=((result["Q"].abs()-flow.min+1.e-6)/flow.scale).masked_fill(~flow.cap,torch.inf)
                worst=slack.amin(1)
                gap=result["cap_deficit"].amax(1)
                torch.testing.assert_close(flow.net(result["Q"]),g.node_inflow.masked_fill(~flow.free,0.),
                                           rtol=0.,atol=1.e-8)
                assert torch.equal(gap<=1.e-6,worst>=0)
                ratio=power/a["power"]-1.
                move=ops.tv(x,y)
                for j,graph in enumerate(info["keys"]):
                    rows.append(dict(batch=tag,seed=seed,j=j,graph=graph,alpha=float(alpha[j]),
                        move=float(move[j]),change=float(ratio[j]),gap=float(gap[j]),worst=float(worst[j]),
                        accepted=int(worst[j]>=0 and ratio[j]<-1.e-8)))
                field=dict(x=y,alpha=alpha,proposal=proposal,power=power,
                           **{k:result[k] for k in ("G","P","Q","cap_deficit")})
                detailed.update({f"{tag}_{seed}/{k}":v for k,v in field.items()})
    assert len(rows)==count["equilibria"]==count["all_systems"]==224
    assert count["peak_mass"]<1.e-8 and not count["adjoints"]
    raw=write(FULL/"quota90.npz",detailed)
    path=ROOT/"GENFP_MICRO_SHARED_SHIFT_2026-12-15_QUOTA90.csv"
    with path.open("w",encoding="utf8",newline="") as fp:
        out=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    print(len(rows),sum(r["accepted"] for r in rows),sha(path),raw,dict(count))


if __name__=="__main__":
    main()
