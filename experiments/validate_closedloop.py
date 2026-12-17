"""N22-only selection. A single checkpoint must serve both workloads."""
import sys
import json
import math
from pathlib import Path
from statistics import fmean
from time import monotonic, sleep

import torch
import train_closedloop as c
from summarize_competition import metric, verify_row

e, a = c.e, c.a


def candidate(arm, seed, epoch):
    root = Path(f"out/{arm}{seed}")
    m = c.base(c.STARTS[arm], seed)
    m.load_state_dict(torch.load(root/f"e{epoch}.pt", weights_only=True))
    return m.eval()


@torch.no_grad()
def validation(m):
    graphs = c.normal("validation")
    out = {"tight": [], "wide": []}
    for h in (0, 1):
        batch = (*c.t.nominal(graphs[h], torch.arange(20)), None)
        out[f"nominal{h}"] = e.evaluate(m, "path", batch, None)
        for j in (0, 8):
            for task, b in e.inputs("val", h, j, False).items():
                out[task].extend(e.evaluate(m, "path", b, None))
    for rows in out.values():
        for row in rows:
            verify_row(row)
    assert len(out["tight"]) == len(out["wide"]) == 32
    return dict(rows=out, weights=a.sha256_tensors(m.state_dict()))


def evaluate(arm, seed):
    root = Path(f"out/{arm}{seed}")
    start = monotonic()
    for epoch in c.EPOCHS:
        while not (root/f"e{epoch}.pt").exists():
            if monotonic()-start > 1800:
                raise RuntimeError("checkpoint timeout")
            sleep(2)
        output = root/f"val{epoch}.json"
        if not output.exists():
            data = validation(candidate(arm, seed, epoch))
            output.write_text(json.dumps(data, allow_nan=False))
        print(arm, seed, epoch, "validated", flush=True)


def rank(rows, w, m, epoch):
    gaps = {}
    ratios = []
    for h in (0, 1):
        k = f"nominal{h}"
        pairs = list(zip(rows[k], w[k], strict=True))
        diff = math.expm1(fmean(math.log(x["obj"]/y["obj"]) for x,y in pairs))
        ratios.append(100*diff)
        gaps[k] = diff-.02
        gaps[k+"_ok"] = fmean(y["ok"]-x["ok"] for x,y in pairs)
    for task, flags in [("tight", ("ok", "clean")), ("wide", ("ok", "relost"))]:
        for flag in flags:
            sign = -1 if flag == "relost" else 1
            gaps[task+"_"+flag] = sign*fmean(y[flag]-x[flag] for x,y in zip(rows[task], m[task], strict=True))
    z = [max(0., v) for v in gaps.values()]
    stats = {k:metric(rows[k]) for k in ("tight", "wide")}
    score = [max(z), sum(z), stats["wide"]["area"], epoch]
    return dict(score=score, gaps=gaps, cost_pct=ratios, **stats)


def lock():
    decision = {}
    for s in (0, 1):
        w, m = [e.read(Path(f"out/{k}{s}/val0.json"))["rows"] for k in ("fromW","fromM")]
        for arm in c.STARTS:
            root = Path(f"out/{arm}{s}")
            meta = e.read(root/"manifest.json")
            assert meta["weights"]["0"] == a.sha256_tensors(c.base(c.STARTS[arm], s).state_dict())
            assert meta["source"] == e.digest(Path(f"prior/out/margin{s}/manifest.json"))
            assert len(meta["history"]) == 12 and sum(len(r["steps"]) for r in meta["history"]) == 192
            for f, digest in meta["cache"].items():
                assert e.digest(Path("cache")/f) == digest
            records = {}
            for ep in c.EPOCHS:
                d = e.read(root/f"val{ep}.json")
                h = a.sha256_tensors(candidate(arm, s, ep).state_dict())
                assert d["weights"] == meta["weights"][str(ep)] == h
                records[ep] = dict(rank(d["rows"], w, m, ep), sha=h, source=e.digest(root/f"val{ep}.json"))
            pick = min(records, key=lambda ep: records[ep]["score"])
            decision[arm+str(s)] = dict(epoch=pick, records=records)
            print(arm,s,pick,records[pick]["score"],records[pick]["cost_pct"])
    result = dict(selection=decision, val=e.digest(Path("val.pt")), panels=e.digest(Path("panels.pt")),
                  protocol=e.digest(Path("experiments/GENFP_CLOSEDLOOP_2026-12-12.md")))
    with Path("selection.json").open("x") as f:
        json.dump(result,f,allow_nan=False)


if __name__ == "__main__":
    torch.set_num_threads(1)
    a.enable_strict_determinism(0)
    if sys.argv[1] == "lock":
        lock()
    else:
        evaluate(sys.argv[1], int(sys.argv[2]))
