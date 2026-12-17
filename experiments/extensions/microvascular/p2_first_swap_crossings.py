"""Post hoc first re-exit accounting on X10 archived simultaneous exchanges."""
import argparse
import csv
from pathlib import Path
import json
import numpy as np

from p2_first_swap_stats import BASE, STEM, read, sha


def scenarios(data):
    fields = ("Q", "G", "x", "source", "full", "weight", "qmin", "tgt", "q_s", "q_f", "theta")
    packet = {k: data[k] for k in fields}
    m = lambda key:np.where(packet["tgt"], (abs(packet[key])-packet["qmin"])/
                           np.maximum(.1,packet["qmin"]), np.inf)
    packet.update(now=m("Q"),s=m("q_s"),f=m("q_f"))
    covered = ((abs(packet["Q"]) >= packet["qmin"]-1.e-6) | ~packet["tgt"]).all(2)
    np.testing.assert_array_equal(covered, data["ok"])
    packet["covered"] = covered
    return packet


def crossings(r, other, keys, part, seed, arm, panel):
    for j, graph in enumerate(keys):
        ok = r["covered"][:,j]
        loss = np.flatnonzero(ok[:-1] & ~ok[1:])
        if not len(loss):
            continue
        t = int(loss[0])
        # Specify one object per affected trajectory: worst normalized deficit among failed targets.
        lost = r["tgt"][j] & (r["qmin"][j]-abs(r["Q"][t+1,j]) > 1.e-6)
        i = int(np.where(lost,r["now"][t+1,j],np.inf).argmin())
        assert lost[i]
        m = lambda key:r[key][t,j,i]
        q0,q1 = r["Q"][t:t+2,j,i]
        g0,g1 = r["G"][t:t+2,j,i]
        assert abs(q0)>abs(q1) and g0>0 and g1>0
        dp = abs((q1/g1)/(q0/g0))
        qratio=abs(q1/q0)
        assert abs(dp*g1/g0-qratio)<1.e-12
        dx=r["x"][t+1,j,i]-m("x")
        room=max(m("source"),m("full"))-r["x"][t+1,j,i]
        assert room>=-1.e-13
        partner=other["covered"][:,j]
        kept=bool(partner[-1] and not (partner[:-1]&~partner[1:]).any())
        implicated=(dx>1.e-12 and g1>g0)
        yield dict(panel=panel,part=part,index=j,seed=seed,arm=arm,graph=graph,t_before=t,
                   n_lost=int(lost.sum()),pipe=i,paired_held=int(kept),pre_min=r["now"][t,j].min(),
                   before=m("now"),after=r["now"][t+1,j,i],paired_before=other["now"][t,j,i],
                   paired_after=other["now"][t+1,j,i],ms=m("s"),mf=m("f"),attention=m("weight"),
                   theta=r["theta"][t,j],added=dx,upper_room=room,deltaG=g1-g0,conductance=g1/g0,
                   drop=dp,flow=qratio,flow_reversed=int(q0*q1<0),added_and_stronger=int(implicated),
                   outside=int(r["now"][t,j].min()>=.02),at_upper=int(room<=1.e-12))


def main(dest):
    assert sha(BASE/"sealed.json")=="ccd79ce3c145b9db629277b8b06632e9c53079a81a53dd0533ad1b0d1d6ad7ed"
    out=[]
    for job, sig in read(BASE/"sealed.json")["jobs"].items():
        work=BASE/job
        assert sha(work/"manifest.json")==sig
        raw=read(work/"manifest.json")["raw"]
        for name,row in raw.items():
            if row["swap"]:
                continue
            paths={}
            for arm in ("e","oe"):
                key=arm+name[1:]
                file=work/(key+".npz")
                assert sha(file)==raw[key]["hash"] and raw[key]["keys"]==row["keys"]
                with np.load(file) as data:
                    paths[arm]=scenarios(data)
            panel="event" if row["part"].startswith("event_") else row["side"]
            for a,b in (("e","oe"),("oe","e")):
                out.extend(crossings(paths[a],paths[b],row["keys"],row["part"],job[-1],a,panel))
    table=[]
    for panel in ("event","D","N"):
        for arm in ("e","oe"):
            for grade in ("all","id","ood","paired_held"):
                rr=[r for r in out if r["arm"]==arm and r["panel"]==panel and
                    (grade=="all" or grade+"_" in r["part"] or (grade=="paired_held" and r["paired_held"]))]
                if not rr:
                    continue
                added=[r for r in rr if r["added_and_stronger"]]
                ratio=lambda field:float(np.median([r[field] for r in added])) if added else ""
                table.append(dict(panel=panel,arm=arm,group=grade,n=len(rr),outside=sum(r["outside"] for r in rr),
                             multi=sum(r["n_lost"]>1 for r in rr),gain=len(added),
                             gain_upper=sum(r["at_upper"] for r in added),
                             gain_high_weight=sum(r["attention"]>.5 for r in added),
                             gain_same_sign=sum(not r["flow_reversed"] for r in added),
                             med_g=ratio("conductance"),med_dp=ratio("drop"),med_q=ratio("flow")))
    dest.mkdir(exist_ok=False,parents=True)
    files={}
    for label,rows in (("EXITS",out),("BALANCE",table)):
        file=dest/(STEM+"_"+label+".csv")
        with file.open("x",encoding="utf8",newline="") as fp:
            w=csv.DictWriter(fp,fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        files[file.name]=sha(file)
    with (dest/(STEM+"_ATTRIBUTION.json")).open("x",encoding="utf8") as fp:
        json.dump(dict(source=sha(BASE/"sealed.json"),code=sha(Path(__file__)),files=files),
                  fp,indent=2,allow_nan=False)
    print("Crossings",len(out), "including",sum(r["panel"]=="event" for r in out),"event re-exits")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("dest",type=Path)
    main(p.parse_args().dest)
