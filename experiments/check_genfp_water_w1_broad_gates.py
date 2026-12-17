"""Score the predeclared W1-Broad gates without touching training or checkpoints."""

import argparse
import json
from pathlib import Path


def score(d):
    old_direction = sum(x["old"]["both_signs_correct"] for x in d["independent"].values())
    new_direction = sum(x["broad"]["both_signs_correct"] for x in d["independent"].values())
    g1 = {key: [bool(p["treatment"]["service"] >= p["control"]["service"]
                    and p["geo_delta_pct"] is not None and p["geo_delta_pct"] <= 2.)
                for p in x["pair"]] for key,x in d["independent"].items()}
    derived = {}
    for key in ("B22_3_60","B42_3_60"):
        row = d["stress"][key]
        val = row["delta"]["unit"]["delta_pct"]
        derived[key] = {"delta_pct":val,"passed":val is not None and val <= 2.}
    n80 = d["stress"]["B80_2_60"]["arms"]
    deep = {"outcomes":[r["terminal"] for r in d["deep"]["broad"]]}
    deep["passed"] = len(deep["outcomes"])==2 and all(deep["outcomes"])
    direction = {}
    for k in ("old","broad"):
        wide = [x["arms"][k] for x in d["stress"].values() if x["spec"]["block"]=="boundary" and x["spec"]["span"]==60]
        denominator = sum(z["feasible_transitions"] for z in wide)
        count = sum(z["small_uphill"] for z in wide)
        direction[k] = {"uphill":count,"denominator":denominator,"rate":count/denominator,
                        "service":sum(z["finish_ok"] for z in wide)}
    old, broad = direction["old"], direction["broad"]
    direction["passed"] = (broad["rate"] <= .75*old["rate"] and broad["service"] >= old["service"]
                           and broad["denominator"] >= old["denominator"])
    return {"independent":{"cells":g1,"direction_old":old_direction,"direction_broad":new_direction,
                           "passed":new_direction>=27 and all(all(v) for v in g1.values())},
            "wide_cost":derived, "n80_rebound":{
                "old":n80["old"]["rebound_over_2pct"],"broad":n80["broad"]["rebound_over_2pct"],
                "passed":n80["broad"]["rebound_over_2pct"]<=4 and n80["broad"]["finish_ok"]>=n80["old"]["finish_ok"]},
            "deep":deep, "wide_uphill":direction}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("summary",type=Path)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    obj = score(json.loads(a.summary.read_text(encoding="utf-8")))
    a.out.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")
