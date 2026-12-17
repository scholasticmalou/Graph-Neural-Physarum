"""Prelocked C3-D confirmation. One new panel shared by all frozen methods."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from .decision_audit import SEED, COUNT
from .delayed import run as relay
from .evaluate_c3 import replay
from .fit_response_price import methods, stamp, ROOT, MODES_D
from .fit_reach import checks
from .opportunity_report import report, compare
from .policy_c3 import trajectory
from .prepare_c3 import DATA, make_gains, prepare, digest
from .refresh_policy import roll
from .response_price import run as price
from .score_refresh import evaluate, load_networks

OUT = Path("held")
FRESH_SEED = 1731027
NUMBER = 512


def record():
    here = Path("experiments/coordination")
    files = [here/(mod+".py") for mod in ("confirm_opportunity","evaluate_c3","fit_credit",
        "fit_refresh","fit_reach","fit_response_price","score_refresh","report_c3",
        "c3_gate_report","opportunity_report","prepare_c3","decision_audit","action_space",
        "value_credit","refresh_policy","policy_c3","response_price","reachable",
        "delayed","c3_opportunity","train_c3")]
    files.extend(Path("experiments/protocols")/("GENFP_C3_"+name+"_2026-12-17.md") for name in
                 ("DELAYED","REACH","LOCAL_VALUE","RESPONSE_PRICE","D_LOCK"))
    for folder in (ROOT,Path("reach"),Path("credit"),Path("runs")):
        files.extend(sorted(folder.glob("*/last.pt")))
    return dict(seed=FRESH_SEED,size=NUMBER,primary="relay",hashes={str(p):digest(p) for p in files})


def generate():
    dst = OUT/"draws.npz"
    if dst.exists():
        assert digest(dst)==json.loads((OUT/"draws.json").read_text())["sha"]
        return dst
    seen = {v for item in json.loads((DATA/"manifest.json").read_text())["files"].values()
              for v in item["hashes"]}
    seen.update(json.loads((DATA/"confirm.json").read_text())["hashes"])
    seen.update(digest(h.tobytes()) for seed in (SEED, SEED+1) for h in make_gains(seed,COUNT))
    h = np.stack(list(make_gains(FRESH_SEED, NUMBER)))
    ids = [digest(a.tobytes()) for a in h]
    assert len(set(ids))==NUMBER and not seen.intersection(ids)
    indices, p, stage, flags, bill = [],[],[],[],[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for index,(starts,stats) in enumerate(pool.map(prepare,h)):
            for j,x in enumerate(starts):
                indices.append(index)
                stage.append(j)
                p.append(x)
            flags.append(len(starts)==3)
            bill.append(stats)
    np.savez(dst,h=h,ids=indices,p=p,stage=stage,feasible=flags)
    (OUT/"draws.json").write_text(json.dumps(dict(seed=FRESH_SEED,n=len(h),sha=digest(dst),
        possible=sum(flags),hashes=ids,costs=bill),indent=2))
    return dst


def policies():
    result = methods()
    for name in ("stay","half","ray","now_rule","post_rule"):
        result[name,-1] = partial(trajectory,arm=name,trace=True)
    result["slack_now_all",-1] = partial(roll,mode="slack_now_all",trace=True)
    for (arm,seed),net in load_networks(ROOT,MODES_D,stamp(),"cuda").items():
        if arm=="credit":
            for variant in ("relay","shift"):
                result[variant,seed] = partial(relay,mode=variant,net=net,trace=True)
            result["flat_price",seed] = partial(price,mode="spread",net=net,trace=True)
    return result


def certify(device):
    results = checks(device,relay,("relay",))
    with np.load(DATA/"valid.npz") as a:
        x = torch.from_numpy(a["p"]).to(device)
        h = torch.from_numpy(a["h"][a["ids"]]).to(device)
        flags = a["feasible"][a["ids"]] & (a["stage"]==0)
        served = a["stage"]!=0
    with torch.no_grad():
        for (arm,seed),net in load_networks(ROOT,MODES_D,stamp(),device).items():
            if arm!="credit":
                continue
            ref = price(h,x,arm,net,trace=True)
            off = relay(h,x,"off",net,trace=True)
            torch.testing.assert_close(ref[1],off[1],rtol=1e-8,atol=1e-9)
            for variant in ("relay","shift"):
                r,p,d = relay(h,x,variant,net,trace=True)
                torch.testing.assert_close(p[:,:2],ref[1][:,:2],atol=1e-12,rtol=0.)
                torch.testing.assert_close(p[served],ref[1][served],atol=1e-7,rtol=1e-7)
                replay(h.cpu().numpy(),p.cpu().numpy(),r.cpu().numpy())
                results[f"{variant}_{seed}"] = int((r[flags,-1,:50].amin(1)>=1.5-1e-8).sum())
    return results


def assess(panel,tag):
    dest = OUT/tag
    if not (dest/"done.json").exists():
        evaluate(panel,dest,policies(),["relay","credit","use_post_net","shift"],True)
    report(dest,["relay","credit"])
    compare(dest,["relay","credit"],["now_scale","use_post_net","credit","shift","both","help"])


if __name__=="__main__":
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    lock = OUT/"lock.json"
    cmd = sys.argv[1]
    if cmd=="gate":
        gates = {k:certify(k) for k in ("cpu","cuda")}
        print(gates)
        (OUT/"gate.json").write_text(json.dumps(dict(code=record(),results=gates),indent=2))
    elif cmd=="launch":
        assert not lock.exists() and not (OUT/"draws.npz").exists()
        current = record()
        assert json.loads((OUT/"gate.json").read_text())["code"]==current
        lock.write_text(json.dumps(current,indent=2))
        with (OUT/"verify.log").open("ab") as f:
            p = subprocess.Popen([sys.executable,"-u","-B","-m",__spec__.name,"verify"],
                      stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
        print(p.pid)
    elif cmd=="verify":
        assert json.loads(lock.read_text())==record()
        path = generate()
        assess(DATA/"valid.npz","valid")
        assess(path,"fresh")
        assert json.loads(lock.read_text())==record()
        print("finished")
