"""Paired analysis, by underlying topology, including all E12 controls."""
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from summarize_competition import cluster, digest, metric, read, verify_row


ARMS = ("fromW", "fromM", "fromW12", "fromM12")
POLICIES = ("w1", "replay", "path", "margin", *ARMS)
PANELS = ("independent", "confirm", "final")
CELLS = ("id_0", "id_1", "ood_0", "ood_1")


def summarize(rows, task, detail, *, policies=POLICIES):
    stats = {}
    for policy in policies:
        x = [r[policy] for _,r in rows]
        rec = metric(x)
        rec["ok_rate"] = rec["ok"]/len(x)
        rec["recovered_but_relost_rate"] = rec["relost"]/max(1,rec["ever"])
        if task == "nominal":
            pairs = [(key,r[policy],r["w1"]) for key,r in rows]
            rec["vs_w1"] = cluster(pairs, "obj", log=True)
            rec["cost_all"] = 100*math.expm1(fmean(math.log(u["obj"]/v["obj"]) for key,u,v in pairs))
            rec["above_two"] = sum(u["obj"] > 1.02*v["obj"] for _,u,v in pairs)
        elif detail:
            pairs = [(key,r[policy],r["margin"]) for key,r in rows]
            rec["vs_m"] = {k:cluster(pairs,k,log=(k=="diss")) for k in ("ok","clean","area","relost","diss")}
            rec["gained"] = sum(u["ok"] and not v["ok"] for _,u,v in pairs)
            rec["lost"] = sum(v["ok"] and not u["ok"] for _,u,v in pairs)
            rec["gap_t"] = [fmean(u["path"][i] for u in x) for i in range(16)]
            rec["ok_t"] = [sum(u["path"][i] <= 1e-4 for u in x) for i in range(16)]
        stats[policy] = rec
    return stats


def collect():
    selection = read(Path("selection.json"))
    groups, files, seen = defaultdict(list), {}, set()
    for i in range(60):
        f = Path(f"eval/{i}.json")
        d = read(f)
        files[i] = digest(f)
        tag = PANELS[i//20]
        assert d["shard"] == i and d["seal"] == digest(Path(tag)/"seal.json")
        assert d["selection"] == digest(Path("selection.json"))
        if i == 0:
            hashes = d["hashes"]
        assert hashes == d["hashes"]
        size = d["split"].split("_")[-1]
        head = d["head"]
        keys = read(Path(tag)/"seal.json")[d["split"]]["keys"]
        for task, outputs in d["outputs"].items():
            for seed in (0,1):
                for j in range(8):
                    key = keys[d["j"]+j]
                    token = tag, task, key, head, seed
                    assert token not in seen
                    seen.add(token)
                    vals = {arm:outputs[arm+str(seed)][j] for arm in POLICIES}
                    for row in vals.values():
                        verify_row(row)
                        good = [i for i in range(1,16) if row["path"][i] <= 1e-4]
                        assert row["first_service"] == (good[0] if good else None)
                        assert row["relost"] == bool(good and not row["ok"])
                    for part in ("all",f"seed{seed}",f"{size}_{head}",f"{size}_{head}_{seed}"):
                        groups[f"{tag}/{task}/{part}"].append((key,vals))
    assert len(seen) == 1440
    metrics = {k:summarize(r,k.split("/")[1],k.endswith("/all")) for k,r in groups.items()}
    assert metrics["independent/wide/all"]["path"]["relost"] == 46
    assert metrics["confirm/wide/all"]["path"]["relost"] == 50
    train = {}
    for key, selection_item in selection["selection"].items():
        train[key] = {}
        for ep, rec in selection_item["records"].items():
            by_head = [read(Path(f"out/{key}/train{h}_{ep}.json")) for h in (0,1)]
            assert all(x["sha"] == rec["sha"] for x in by_head)
            train[key][ep] = [x["tasks"] for x in by_head]
    return dict(groups=metrics, files=files, hashes=hashes, validation=selection, train=train)


def decide(metrics, *, panels=PANELS, arms=ARMS, policies=POLICIES):
    checks = {}
    for tag in panels:
        t,w = [metrics[f"{tag}/{k}/all"] for k in ("tight","wide")]
        for arm in arms:
            normal = [metrics[f"{tag}/nominal/{cell}"][arm] for cell in CELLS]
            gates = dict(nominal=all(r["ok"]==r["n"] and r["cost_all"]<=2 for r in normal),
                         local=all(t[arm][k]>=t["path"][k]-.02*160 for k in ("ok","clean")),
                         wide=w[arm]["ok"]>=w["replay"]["ok"] and w[arm]["relost"]<w["path"]["relost"]
                              and w[arm]["area"]<w["replay"]["area"])
            assert len({r["n"] for r in t.values()}) == 1 and t[arm]["n"] == w[arm]["n"] == 160
            checks[f"{tag}/{arm}"] = dict(gates, passed=all(gates.values()))
        print(tag)
        for k in policies:
            cells = [metrics[f"{tag}/nominal/{cell}"][k] for cell in CELLS]
            print(k, "normal",sum(r["ok"] for r in cells),[round(r["cost_all"],2) for r in cells],
                  "tight", t[k]["ok"],t[k]["clean"], "wide",w[k]["ever"],w[k]["ok"],w[k]["relost"],
                  round(w[k]["area"],2), "gain/loss",w[k]["gained"],w[k]["lost"])
    return checks


if __name__ == "__main__":
    result = collect()
    result["checks"] = decide(result["groups"])
    output = Path("GENFP_CLOSEDLOOP_2026-12-12.json")
    output.write_text(json.dumps(result,allow_nan=False))
    print(digest(output),result["checks"])
