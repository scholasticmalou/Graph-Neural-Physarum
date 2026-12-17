"""Post-seal X20 analysis: first relapse, paired loss and same-state ordering only."""
from p2_x20_stats import RUN,X19,STEM,T,read,sha,csv,np


def pack(arm,seed,tag,side):
    folder=RUN if arm=="direct" else X19
    part=side if tag=="300" else "small"
    job=f"{arm}{seed}_{part}"
    prefix=tag+"_"+side
    path=folder/"release"/(job+".json")
    assert sha(path)==read(folder/"release/complete.json")["jobs"][job]
    info=read(path)
    assert sha(path.with_suffix(".npz"))==info["hash"]
    with np.load(path.with_suffix(".npz")) as z:
        d={k.split("/")[1]:z[k] for k in z if k.startswith(prefix+"/")}
    # Independent reconstruction of the unchanged X9b objective from measured fields.
    u=(d["margin"][1:]-.02)/.02
    penalty=.02*np.logaddexp(0.,-u)
    allow=1/(1+np.exp(-u))
    discount=1-((1-allow)[::-1].cumsum(0)[::-1]-(1-allow))/15
    reward=allow*discount/(1+d["power_t"][1:]/d["power_t"][0])
    np.testing.assert_allclose((penalty+1-reward).mean(0),d["loss"],atol=1.e-10,rtol=1.e-10)
    field=info["fields"][prefix]
    return d,(field["history"],field["events"])


def held(o):
    return o.any(0)&~(o[:-1]&~o[1:]).any(0)


def analyze():
    assert sha(RUN/"release/complete.json")=="a3a19dd493684a1d92c250528340d424e6a95112ae2e619bb1d47148c30761ac"
    for seed in ("0","1"):
        params=read(X19/"fit/bounds.json")["jobs"]["bare"+seed]
        W,b,v,a=map(np.array,params["matrices"])
        for tag in ("id_24","ood_42","42","150","300"):
            for side in ("D","N","event"):
                meta=dict(seed=seed,batch=tag,panel=tag if tag.isdigit() else "legacy",side=side)
                z,(keys,events)=pack("direct",seed,tag,side)
                o=z["ok"]
                net=6*(np.tanh(z["context"]@W.T+b)@v.T+a)[:,:,0]
                # Since the bare readout is strictly monotone at fixed state, its
                # predicted shift is sufficient to compare adoption, not outcomes.
                diff=z["equivalent"]-net
                ident=[]
                for j in range(o.shape[1]):
                    e=events[j] if side=="event" else None
                    ident.append(dict(**meta,j=j,graph=keys[e["graph_idx"] if e else j],
                                      occluded=e["occluded_edge"] if e else ""))
                for ref in ("bare","anchor"):
                    y,pattern=pack(ref,seed,tag,side)
                    assert pattern==(keys,events)
                    np.testing.assert_allclose(y["x0"],z["x0"],atol=1.e-12,rtol=0)
                    for j in np.flatnonzero(held(y["ok"])&~held(o)):
                        T["LOST"].append(dict(**ident[j],ref=ref,ever=int(o[:,j].any()),end=int(o[-1,j]),
                            loss_direct=z["loss"][j],loss_ref=y["loss"][j],
                            power_ratio=z["power_t"][-1,j]/y["power_t"][-1,j]))
                exits=o[:-1]&~o[1:]
                for name,sel in (("first",exits&(exits.cumsum(0)==1)),("stable",o[:-1]&o[1:])):
                    for t,j in zip(*np.where(sel)):
                        prior=bool(t>0 and o[t-1,j])
                        row=dict(**ident[j],group=name,t=t+1,prior_safe=int(prior),
                            before=z["margin"][t,j],after=z["margin"][t+1,j],
                            theta=z["theta"][t,j],alpha=z["alpha"][t,j],move=z["moves"][t,j],
                            shift_gap=diff[t,j],proposal_forecast=z["pred"][t,j],
                            forecast=z["actual_pred"][t,j] if t<14 else None,
                            change=z["power_t"][t+1,j]/z["power_t"][t,j]-1)
                        if prior:
                            for k in ("theta","alpha","moves","planned"):
                                row["delta_"+k]=z[k][t,j]-z[k][t-1,j]
                        T["CUTS"].append(row)


def turn():
    path=RUN/(STEM+"_MOTION.csv")
    assert sha(path)=="a7959efd88e393d142a64bdf8d32787996d5905f7601d30695910abb820fde31"
    with path.open(encoding="utf8",newline="") as fp:
        motion=list(csv.DictReader(fp))
    assert len(motion)==7410
    assert all(float(m["d_move"])*float(m["fd"])>0 for m in motion)
    idx={(r["batch"],r["seed"],r["j"],int(r["t"])):r for r in motion if r["side"]=="event"}
    with (RUN/"report"/(STEM+"_PATHS.csv")).open(encoding="utf8",newline="") as fp:
        for v in csv.DictReader(fp):
            if v["arm"]!="direct" or v["side"]!="event":
                continue
            k=int(v["first"])
            if not 0<k<15:
                continue
            row={field:v[field] for field in ("batch","panel","seed","j","graph","occluded","first","held")}
            for tag,t in (("rescue",k),("next",k+1)):
                a=idx[v["batch"],v["seed"],v["j"],t]
                assert v["graph"]==a["graph"]
                for field in ("theta","alpha","move","d_move","fd"):
                    row[tag+"_"+field]=float(a[field])
            row["negative_to_positive"]=int(row["rescue_d_move"]<0<row["next_d_move"])
            T["TURN"].append(row)


if __name__=="__main__":
    analyze()
    turn()
    for name,rows in T.items():
        assert name in ("LOST","CUTS","TURN")
        path=RUN/"report"/(STEM+"_"+name+".csv")
        with path.open("w",encoding="utf8",newline="") as fp:
            out=csv.DictWriter(fp,fieldnames=dict.fromkeys(k for r in rows for k in r),lineterminator="\n")
            out.writeheader()
            out.writerows(rows)
        print(name,len(rows),sha(path))
