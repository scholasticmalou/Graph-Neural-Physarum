"""Independent endpoints, efficiency and paired-cut review from the X27 archives."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
HOME = ROOT/"archive/micro_retreat_20261216"
REPORT = HOME/"report"
NAME = "GENFP_MICRO_RETREAT_2026-12-16"
ARMS = ("original", "uniform", "A04", "B04", "A20", "B20")
M = HOME/"mixed"
CUT = HOME/"cuts"


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def receipt(file):
    return json.loads(file.read_bytes())


def tab(key, folder=REPORT):
    return pd.read_csv(folder/f"{NAME}_{key}.csv", low_memory=False, dtype={"batch":str, "seed":str})


def write(key, rows):
    path = REPORT/f"{NAME}_{key}.csv"
    pd.DataFrame(rows).to_csv(path, index=False, lineterminator="\n")


def pct(values):
    return 100*np.expm1(np.log(values).mean())


def joint():
    gates = tab("GATES").set_index("arm")
    totals = tab("SUMMARY").query("seed=='all'").set_index("arm")
    power = tab("DELTA").query("metric=='common_power'").set_index(["arm", "ref", "side"])
    costs = tab("COST").groupby("arm")[["seconds", "equilibria", "factor", "forward", "transpose"]].sum()
    out = []
    for arm in ("brake", *ARMS):
        p = gates.loc[arm]
        z = totals.loc[arm]
        ledger = costs.loc[arm]
        assert ledger.equilibria == 894*16
        row = dict(arm=arm, T1_80=p.legacy_first, T15_80=p.legacy_last, both40=p.legacy_both,
                   end158=p.legacy_end, held158=p.legacy_held, RQ_pct=p.rq, upper=p.rq_upper,
                   N300_48=p.large_last, both24=p.large_both, end96=p.large_end, held96=p.large_held,
                   T1_224=z.T1, T15_224=z.T15, first1=z.rescue1, first5=z.rescue5,
                   ever446=z.ever, end446=z.end, held446=z.held, joint=p.combined)
        for comp in ("original", "brake"):
            ratios = []
            for side in ("D", "N", "event"):
                if arm == comp:
                    ratio = 0.
                elif arm == "brake":
                    ratio = 100/(1+power.loc[comp, arm, side]["value"]/100)-100
                else:
                    ratio = power.loc[arm, comp, side]["value"]
                row[comp+"_"+side] = ratio
                ratios.append(1+ratio/100)
            row[comp+"_mean"] = pct(np.array(ratios))
        row.update(pass_all=bool(p.combined and z.T15>=218 and z.end>=398 and z.held>=389 and
                                 row["original_mean"] <= 2), batch_wall_sum=ledger.seconds,
                   ms_graph_step=ledger.seconds*1e3/(894*15),
                   **{k:int(ledger[k]//894) for k in ("equilibria", "factor", "forward", "transpose")})
        out.append(row)
    qualified = sorted([r for r in out if r["arm"] in ARMS[2:] and r["pass_all"]],
                       key=lambda r:(-r["held446"], -r["T15_224"], r["original_mean"],
                                     -r["T1_80"], not r["arm"].startswith("B"), r["arm"].endswith("04")))
    for r in out:
        r["priority"] = 1+qualified.index(r) if r in qualified else None
    write("JOINT", out)
    print("joint order:", [(r["arm"], round(r["original_mean"], 3)) for r in qualified])


def natural():
    mark = receipt(HOME/"release/complete.json")
    parts = []
    for job, digest in mark["jobs"].items():
        path = HOME/f"release/{job}.json"
        meta = receipt(path)
        assert sha(path) == digest and sha(path.with_suffix(".npz")) == meta["hash"]
        with np.load(path.with_suffix(".npz")) as z:
            for name, desc in meta["fields"].items():
                tag, side = name.rsplit("_", 1)
                def take(k):
                    return z[name+"/"+k]
                t, j = np.indices((15, desc["n"]))
                good = take("ok")
                p = take("power_t")
                df = pd.DataFrame(dict(arm=meta["policy"], batch=tag, side=side, seed=str(meta["seed"]),
                                       step=t.ravel()+1, j=j.ravel(), before=good[:-1].ravel(), after=good[1:].ravel(),
                                       power=(p[1:]/p[:-1]).ravel(), scale=(p[1:]/p[:1]).ravel(),
                                       **{k:take(k).ravel() for k in
                                          ("low", "w", "moves", "theta", "alpha", "allocation", "actual_pred")}))
                parts.append(df)
    data = pd.concat(parts, ignore_index=True)
    assert len(data) == 15*mark["rows"]
    data["lost"] = data.before & ~data.after
    data["missed"] = data.lost & (data.actual_pred >= 0)
    data["win"] = data.after & (data.power < 1-1e-8)
    out = []
    for section, d in (("T1", data[data.step == 1]), ("late", data[data.step > 1])):
        for arm, subset in d.groupby("arm"):
            for side in ("all", "D", "N", "event"):
                a = subset if side == "all" else subset[subset.side == side]
                for band, test in (("all", a.w>=0), ("tight", a.low<=.02), ("loose", a.low>.02),
                                   ("full04", a.low>=.04), ("full20", a.low>=.2),
                                   ("transition", (a.w>0) & (a.w<1)), ("off", a.w==0)):
                    q = a[test]
                    if q.empty:
                        continue
                    out.append(dict(arm=arm, stage=section, side=side, band=band, n=len(q),
                                    held_start=int(q.before.sum()), exits=int(q.lost.sum()), missed=int(q.missed.sum()),
                                    recovery=int((~q.before & q.after).sum()), win=int(q.win.sum()),
                                    power_pct=pct(q.power), actual_move=100*q.moves.mean(),
                                    placement=100*q.allocation.mean(), mean_weight=q.w.mean()))
    write("BAND", out)
    write("EXITS", data[data.lost])
    return data


def mixed():
    for filename, fields in (("complete", ("M_PATHS", "M_STEPS")), ("support", ("M_SUPPORT",)),
                             ("freedom", ("M_FREEDOM",))):
        mark = receipt(M/(filename+".json"))
        suffix = {"complete":"mixed", "support":"support", "freedom":"freedom"}[filename]
        source = f"p2_retreat_{suffix}.py"
        assert sha(Path(__file__).with_name(source)) == mark["code"] == sha(HOME/source)
        for typ, key in zip(("paths", "steps") if len(fields) == 2 else ("table",), fields, strict=True):
            assert mark[typ] == sha(M/(NAME+"_"+key+".csv"))
    assert receipt(M/"support.json")["parent"] == sha(M/"complete.json")
    assert receipt(M/"freedom.json")["parent"] == sha(M/"support.json")
    d, p = tab("M_STEPS", M), tab("M_PATHS", M)
    assert len(d) == 6000 and len(p) == 400 and not d.isna().any().any()
    np.testing.assert_allclose(d.actual, d.slope+d.law+d.fixed_p+d.fixed_q, rtol=0, atol=2e-11)
    assert np.array_equal(d.sign, np.where(abs(d.slope)>1e-8, np.sign(d.slope), 0))
    assert np.array_equal(d.truth, np.where(abs(d.actual)>1e-8, np.sign(d.actual), 0))
    out, signs = [], []
    for k, rows in p.groupby("arm"):
        for seed in ("all", "0", "1"):
            a = rows if seed == "all" else rows[rows.seed == seed]
            r = a[a.T15 == 1]
            out.append(dict(arm=k, seed=seed, n=len(a), T1=a.T1.sum(), T15=a.T15.sum(),
                            held=a.held.sum(), win1=a.win1.sum(), win15=a.win15.sum(),
                            mean_pct=100*r.change.mean(), geo_pct=pct(1+r.change),
                            median_pct=100*r.change.median(), power_mean=r.p15.mean()))
        for stage in ("all", "T1", "later"):
            v = d[d.arm == k]
            if stage != "all":
                v = v[v.step == 1] if stage == "T1" else v[v.step > 1]
            hit = v.truth == v.sign
            tp = ((v.truth == -1) & hit).sum()
            tn = ((v.truth == 1) & hit).sum()
            den = (v.truth == -1).sum()
            inc = (v.truth == 1).sum()
            signs.append(dict(arm=k, stage=stage, n=len(v), correct=hit.sum(),
                              majority=v.truth.value_counts().max(), decrease=den, hit_down=tp,
                              increase=inc, hit_up=tn, balanced=.5*(tp/den+tn/inc), predicted_down=(v.sign<0).sum(),
                              H_sign=(np.sign(v.H)==v.truth).sum(), abs_err=abs(v.actual-v.slope).mean(),
                              avg_abs_law=v.law.abs().mean(), avg_pressure=-v.fixed_p.mean(),
                              avg_flow=v.fixed_q.mean(), positive=(v.fixed_q+v.fixed_p>0).sum(),
                              peak_residual=v[["balance", "cross", "direct"]].abs().max().max()))
    write("M_SUMMARY", out)
    write("M_DIRECTION", signs)
    keys = ["tag", "seed", "graph", "step", "i"]
    s = tab("M_SUPPORT", M).merge(tab("M_FREEDOM", M), on=keys, validate="one_to_one")
    assert len(s) == 1200 and np.max(np.abs(s.tv-s.moved)) < 2e-12
    dual = receipt(M/"dual.json")
    assert dual["calls"]["equilibria"] == dual["calls"]["adjoints"] == 0
    assert dual["calls"].get("all_systems", 0) == 0
    assert dual["parent"] == sha(M/"complete.json")
    assert dual["code"] == sha(HOME/"p2_retreat_dual.py") == sha(Path(__file__).with_name("p2_retreat_dual.py"))
    assert dual["rows"] == sha(M/(NAME+"_M_DETAIL.csv")) and dual["summary"] == sha(M/(NAME+"_M_RANGE.csv"))
    raw, limits = tab("M_DETAIL", M), tab("M_RANGE", M)
    assert len(raw) == 6000 and len(limits) == 15
    paired = s.merge(raw, on=keys+["arm"], validate="one_to_one", suffixes=("_p", "_d"))
    assert len(paired) == 1200
    for k in ("s", "f", "interval", "quota"):
        factor = paired.rate if k in ("s", "f") else 1.
        np.testing.assert_allclose(paired[k+"_p"], factor*paired[k+"_d"], atol=1e-12, rtol=0.)
    for row in limits.itertuples(index=False):
        subset = raw[raw.arm == row.arm]
        if row.group != "all":
            subset = subset[(subset.step == 1) == (row.group == "T1")]
        assert len(subset) == row.n and max(subset.s_err.max(), subset.f_err.max()) < 1e-12
        assert row.excluded == (subset.interval >= 0).sum()
        assert row.either == ((subset.s<0) | (subset.f<0)).sum()
        assert row.free == (subset.interval < 0).sum() and row.fixed == (subset.quota < 0).sum()
    write("M_RANGE", limits)
    np.testing.assert_allclose(s.origin, d[d.arm == "original"].set_index(keys).loc[
        pd.MultiIndex.from_frame(s[keys]), "slope"], rtol=0, atol=1e-9)
    assert (s["interval"] <= s.quota+1e-10).all() and (s.quota<=s.origin+1e-10).all()
    budget = []
    for section, a in (("all", s), ("T1", s[s.step == 1]), ("later", s[s.step>1]),
                       ("nonnegative", s[s["interval"] >= 0]), ("descending", s[s["interval"]<0])):
        for k in ("origin", "s", "f", "flat", "quota", "interval", "outside"):
            if k == "origin":
                dot, cost, ok = a.origin, a.actual, a.after
            elif k == "outside":
                dot, cost, ok = a.slope, a.cost, a.safe == 1
            else:
                dot, cost, ok = a[k], a[k+"_actual"], a[k+"_served"]
            win = (cost < -1e-8) & ok
            budget.append(dict(set=section, point=k, n=len(a), tangent_down=(dot<-1e-8).sum(),
                               true_down=(cost<-1e-8).sum(), served=ok.sum(), both=win.sum(),
                               pct=pct(cost+1), gain=((a.actual>=-1e-8) & win).sum(),
                               lose=((a.actual< -1e-8) & ~win).sum(),
                               strict_slack=(a.margin>0).sum(), feasible_descent=((a.derivative_gap>0)&(a.margin>0)).sum()))
    write("M_SPACE", budget)
    print("M nonnegative", (s["interval"]>=0).sum(), "minimum", s[s["interval"]>=0]["interval"].min())


def load_cuts(data):
    doc = receipt(CUT/"complete.json")
    assert sha(HOME/"release/complete.json") == doc["parent"]
    assert doc["model"] == sha(Path(__file__).with_name("p2_retreat_cuts.py")) == sha(HOME/"p2_retreat_cuts.py")
    jobs, cost = [], []
    for name, digest in doc["jobs"].items():
        p = CUT/(name+".json")
        meta = receipt(p)
        assert sha(p) == digest and sha(p.with_suffix(".csv")) == meta["hash"]
        assert meta["parent"] == doc["parent"] and meta["model"] == doc["model"]
        block = pd.read_csv(p.with_suffix(".csv"), dtype={"batch": str, "seed": str})
        assert len(block) == sum(b["count"]*15 for b in meta["batches"])
        jobs.append(block)
        for b in meta["batches"]:
            assert b["calls"]["all_systems"] == b["count"]*16
            cost.append(dict(job=name, arm=b["arm"], cuts=b["count"], equilibria=b["calls"]["equilibria"],
                             factor=b["column"]["factor"], forward=b["column"]["forward"],
                             residual=b["calls"]["peak_mass"], fixes=len(b["fixes"]), refined=len(b["precision"])))
    write("REPLAY_COST", cost)
    df = pd.concat(jobs, ignore_index=True)
    keys = ["origin", "batch", "side", "j", "seed", "step"]
    same = df[(df.origin==df.trial)&(df.rate=="head")].copy()
    assert len(same)*15 == len(df) and not df.duplicated(keys+["trial", "rate"]).any()
    ref = data[data.lost | ((data.arm=="original") & ((data.step==1) | ((data.low>.02) & data.before)))]
    ref = ref.rename(columns={"arm":"origin"})
    paired = ref.merge(same, on=keys, suffixes=("_run", ""), validate="one_to_one")
    assert len(paired) == len(ref) == len(same)
    assert (paired.after_run == (paired.after>=0)).all()
    for k in ("theta","alpha","low"):
        np.testing.assert_allclose(paired[k], paired[k+"_run"], rtol=0, atol=1e-8)
    np.testing.assert_allclose(paired.power+1, paired.power_run, rtol=0, atol=1e-8)
    print("cuts", len(same), "exact states, candidate endpoints", len(df))
    # The arm identical to the origin is also the missing fixed-execution duplicate.
    return pd.concat([df, same.assign(rate="fixed")], ignore_index=True)


def histories(data, df):
    events = tab("PATHS").query("side == 'event'").copy()
    keys = ["batch", "seed", "j"]
    by_arm = {k:q.set_index(keys).sort_index() for k,q in events.groupby("arm")}
    pairs = df[(df.rate=="head") & (df.side=="event")].set_index(["origin", *keys, "step", "trial"])
    traj = data[data.side=="event"].set_index(["arm", *keys, "step"]).sort_index()
    records = []
    for a, b in (("B04","A04"), ("B20","A20"), ("B04","B20"), ("B04","original")):
        left, right = by_arm[a], by_arm[b]
        for key in left.index[left.held != right.held]:
            good, lost = (a,b) if left.loc[key,"held"] else (b,a)
            x, y = by_arm[good].loc[key], by_arm[lost].loc[key]
            assert x.graph==y.graph and x.occluded==y.occluded
            u, v = (traj.loc[(which, *key)] for which in (good, lost))
            diff = np.maximum(abs(u.moves-v.moves), abs(u.power-v.power))
            diff = np.maximum(diff, abs(u.allocation-v.allocation))
            divergence = int(diff.index[diff > 1e-10].min())
            out = dict(pair=a+"_"+b, seed=key[1], batch=key[0], j=key[2], graph=x.graph,
                       earlier=divergence, occluded=x.occluded, held=good, failed=lost, recovery=x["first"],
                       recovery_lost=y["first"], step=y["exit"], final_lost=y.ok,
                       power_held=x.power, power_lost=y.power,
                       earlier_low=u.at[divergence, "low"], earlier_low_lost=v.at[divergence, "low"],
                       earlier_weight=u.at[divergence,"w"], earlier_weight_lost=v.at[divergence,"w"],
                       earlier_ratio=u.at[divergence,"power"]/v.at[divergence,"power"],
                       earlier_held_served=u.at[divergence,"after"], earlier_failed_served=v.at[divergence,"after"])
            if y["exit"] > 0:
                prefix = (lost,*key,int(y["exit"]))
                back = pairs.loc[(*prefix,good)]
                orig = pairs.loc[(*prefix,lost)]
                assert abs(orig.after-orig.natural)<1e-7 and orig.natural<0
                out.update(at_alert=int(orig.low<=.02), low=orig.low, counterfactual=back.after,
                           original=orig.natural, saved=int(back.after>=0),
                           same=bool(abs(orig.after-back.after)<1e-8 and abs(orig.power-back.power)<1e-8))
            records.append(out)
    write("HISTORIES", records)
    swap = []
    events = df[(df.before>=0)&(df.natural<0)]
    for (k,m,t), sub in events.groupby(["origin","trial","rate"]):
        swap.append(dict(origin=k, test=m, rate=t, n=len(sub), rescued=(sub.after>=0).sum(),
                         safe_save=((sub.after>=0)&(sub.power< -1e-8)).sum(),
                         detected=(sub.preview < 0).sum(), same=((sub.natural-sub.after).abs()<1e-8).sum()))
    write("SWITCH", swap)


def cuts(data):
    df = load_cuts(data)
    histories(data, df)
    keys = ["origin", "batch", "side", "j", "seed", "step"]
    raw = df[(df.origin==df.trial)&(df.rate=="head")&(df.before>=0)&(df.after<0)].copy()
    assert len(raw)==data.lost.sum()
    dead = raw[(raw.low>.02)&(raw.step>1)].copy()
    assert len(dead) == data[(data.step>1)&data.lost&(data.low>.02)].shape[0]
    dead["orientation"] = ((dead.source*dead.current<0)|(dead.full*dead.current<0))
    dead["target_avg"] = ((abs(dead.current+dead.alpha*((1-dead.theta)*dead.source+
                           dead.theta*dead.full-dead.current))-dead.floor+1e-6)/dead.denom)
    dead["rank_delta"] = dead.target_preview-dead.target_avg
    dead["curvature"] = dead.target_end-dead.target_preview
    anchors = df[(df.rate=="fixed") & (df.trial=="uniform")].set_index(keys)
    uniform = anchors.loc[pd.MultiIndex.from_frame(dead[keys])]
    np.testing.assert_allclose(uniform.target_preview, dead.target_avg, rtol=0, atol=1e-9)
    dead["uniform_min"] = uniform.after.to_numpy()
    dead["uniform_cost"] = uniform.power.to_numpy()
    write("HIDDEN", dead)
    selection = dead[keys]
    detail = df.merge(selection, on=keys, validate="many_to_one")
    write("HIDDEN_REPLAY", detail)
    parent = df[df.origin == "original"]
    results, effects = [], []
    for rate in ("head", "fixed"):
        group = parent[parent.rate==rate].set_index(keys, drop=False)
        by = {k:z.sort_index() for k,z in group.groupby("trial")}
        lhs = by["original"]
        choose = {
            "first_D":(lhs.step==1)&(lhs.side=="D"), "first_N":(lhs.step==1)&(lhs.side=="N"),
            "first_event":(lhs.step==1)&(lhs.side=="event"),
            "exits":(lhs.step>1)&(lhs.natural<0),
            "loose":(lhs.step>1)&(lhs.low>.02),
            "below04":(lhs.step>1)&(lhs.low>.02)&(lhs.low<.04),
            "mid04_20":(lhs.step>1)&(lhs.low>=.04)&(lhs.low<.2),
            "full04":(lhs.step>1)&(lhs.low>=.04),
            "full20":(lhs.step>1)&(lhs.low>=.2),
        }
        for a, r in by.items():
            assert r.index.equals(lhs.index)
            for sec, pick in choose.items():
                w = r[pick]
                ok, was = w.after>=0, w.natural>=0
                results.append(dict(trial=a, rate=rate, where=sec, n=len(w),
                                    ok=ok.sum(), safe_win=(ok & (w.power < -1e-8)).sum(),
                                    rescue=(ok&~was).sum(), new=(~ok&was).sum(),
                                    common=(ok&was).sum(), lower=(ok&was&(w.power<lhs[pick].power-1e-8)).sum(),
                                    cost_parent_pct=pct((1+w.power[ok&was])/(1+lhs[pick].power[ok&was])),
                                    mean_alpha=w.alpha.mean(), mean_move=100*w.move.mean()))
        for band in ("04","20"):
            for l, r in (("B"+band,"A"+band), ("B"+band,"bare"+band)):
                for part, select in choose.items():
                    a, b = by[l][select], by[r][select]
                    wins, losses = a.after>=0, b.after>=0
                    common = wins & losses
                    effects.append(dict(candidate=l, comparator=r, rate=rate, where=part, n=len(a),
                                       gained=(wins&~losses).sum(), lost=(~wins&losses).sum(), common=common.sum(),
                                       both_lost=(~wins&~losses).sum(), lower=(common&(a.power < b.power-1e-8)).sum(),
                                       higher=(common&(a.power > b.power+1e-8)).sum(),
                                       pct=pct((1+a.power[common])/(1+b.power[common])),
                                       mean_change=a.move.mean()-b.move.mean()))
            off = choose["full"+band]
            for other in ("A"+band, "bare"+band):
                np.testing.assert_allclose(by[other][off].power, by["uniform"][off].power, atol=1e-8, rtol=0)
    write("REPLAY", results)
    write("CONTRAST", effects)


if __name__ == "__main__":
    joint()
    data = natural()
    mixed()
    cuts(data)
