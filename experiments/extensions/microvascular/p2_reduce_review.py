"""Review X26 outcomes directly, pairing with the unchanged X25 reference where applicable."""
from p2_reduce_stats import RUN,NAME
from p2_adapt_stats import HOME,STEM,np
from p2_feedback_review import brakes,review
from p2_adapt_review import write,T
from p2_feedback_stats import read
import csv


def interaction():
    # A 2x2 response on whole trajectories. Use a single common subset for the power contrast.
    arms = ("uniform","rank","neural","global_live")
    with (RUN/"report"/(NAME+"_PATHS.csv")).open() as f:
        rows = [r for r in csv.DictReader(f) if r["arm"] in arms]
    panels = ("legacy","42","150","300")
    graphs = [sorted(set(r["graph"] for r in rows if r["panel"]==p)) for p in panels]
    idx = {g:i for i,g in enumerate(sum(graphs,[]))}
    assert len(idx)==112
    rng = np.random.default_rng(1214)
    draws = np.column_stack([rng.multinomial(len(g),[1/len(g)]*len(g),5000) for g in graphs])
    for side in ("event","N","D"):
        def cohort(arm):
            return {(r["graph"],r["seed"],r["occluded"]):r for r in rows if r["arm"]==arm and r["side"]==side}
        data = list(map(cohort,arms))
        keys = sorted(data[0])
        assert all(len(d)==len(keys) for d in data) and len(keys)==(446 if side=="event" else 224)
        for metric in ("held","ok","T15","power"):
            power = metric=="power"
            take = [k for k in keys if not power or all(int(d[k]["ok"]) for d in data)]
            n = len(take)
            pack = np.array([[float(d[k][metric]) for k in take] for d in data])
            base,u,c,both = np.log(pack) if power else pack
            clusters = [idx[k[0]] for k in take]
            weight = draws@np.bincount(clusters,minlength=112)
            convert = (lambda x:100*np.expm1(x)) if power else (lambda x:100*x)
            for key,diff in [("u_without_c",u-base),("u_with_c",both-c),
                             ("c_without_u",c-base),("c_with_u",both-u),("interaction",both-c-u+base)]:
                values = draws@np.bincount(clusters,weights=diff,minlength=112)
                lo,hi = np.quantile(convert(values[weight>0]/weight[weight>0]),[.025,.975])
                T["FACTOR"].append(dict(side=side,metric=metric,contrast=key,n=n,
                    count_delta="" if power else int(diff.sum()),value=convert(diff.mean()),lo=lo,hi=hi))


if __name__=="__main__":
    results=review(RUN,RUN/"report",NAME)
    previous=review(HOME,HOME/"report",STEM)
    joined={**results,**previous}
    T["BRAKE"]=brakes(joined,"old_live","continued_brake")
    interaction()
    for (arm,seed,block),(o,p,a,t,raw,m) in results.items():
        # The four scoring interventions cannot alter s/f, theta or grant different initial resources.
        target=previous["global_live",seed,block]
        np.testing.assert_array_equal(p[0],target[1][0])
        if arm in ("neural","no_credit","rank","uniform"):
            np.testing.assert_array_equal(t[0],target[3][0])
        if arm in ("only_f","only_s","half_quota"):
            assert (t=={"only_f":1.,"only_s":0.,"half_quota":.5}[arm]).all()
        if arm=="full_move":
            assert (a==1.).all()
    write(RUN/"report",NAME)
    extras=[r for path in (RUN/"precision").glob("*.json") for r in read(path)["corrections"]]
    print("Additional precision entries",len(extras))
