"""Locked reevaluation. Reuse hashed historical outputs; replay all controls on new graphs."""
from pathlib import Path
import json
import sys

import torch
import validate_closedloop as v
from summarize_competition import verify_row

c, e = v.c, v.e
CONTROLS = ("w1", "replay", "path", "margin")
ARMS = (*c.STARTS, "fromW12", "fromM12")
PANELS = ("independent", "confirm", "final")


def models_for_test():
    lock = e.read(Path("selection.json"))
    assert lock["protocol"] == e.digest(Path("experiments/GENFP_CLOSEDLOOP_2026-12-12.md"))
    assert lock["val"] == e.digest(Path("val.pt")) and lock["panels"] == e.digest(Path("panels.pt"))
    models = {}
    for arm in c.STARTS:
        for seed in (0, 1):
            rec = lock["selection"][arm+str(seed)]
            for name, ep in [(arm, rec["epoch"]), (arm+"12", 12)]:
                m = v.candidate(arm, seed, ep)
                assert e.a.sha256_tensors(m.state_dict()) == rec["records"][str(ep)]["sha"]
                models[name+str(seed)] = m
    return models


def controls():
    return {k+str(s):c.base(k,s) for k in CONTROLS for s in (0,1)}


def original(i, hashes):
    if i < 40:
        data = e.read(Path(f"prior/eval/{i}.json"))
        assert e.digest(Path(f"prior/eval/{i}.json")) == e.read(
            Path("prior/GENFP_PRESSURE_ALIGNMENT_2026-12-12.json"))["files"][str(i)]
    else:
        data = e.read(Path(f"eval/ref{i}.json"))
    assert (data["split"],data["head"],data["j"]) == e.JOBS[i%20]
    assert data["shard"] == i and all(data["hashes"][k] == h for k,h in hashes.items())
    return data


@torch.no_grad()
def run(i, reference):
    assert 0 <= i < 60 and (not reference or i >= 40)
    split, h, j = e.JOBS[i%20]
    folder = Path(PANELS[i//20])
    cases = e.inputs(split,h,j,True,folder=folder)
    models = controls()
    if not reference:
        old = original(i, e.fingerprint(models))
        models.update(models_for_test())
    stamps = e.fingerprint(models)
    results = {}
    for task, batch in cases.items():
        by_hash = {}
        cells = {}
        for name,m in models.items():
            if not reference and name[:-1] in CONTROLS:
                rows = old["outputs"][task][name]
                by_hash[stamps[name]] = rows
            elif stamps[name] in by_hash:
                rows = by_hash[stamps[name]]
            else:
                rows = e.evaluate(m, "path", batch, None)
                by_hash[stamps[name]] = rows
            assert len(rows) == 8
            for row in rows:
                verify_row(row)
            cells[name] = rows
        for ix in range(8):
            assert len({r[ix]["start"] for r in cells.values()}) == 1
        results[task] = cells
    assert stamps == e.fingerprint(models)
    data = dict(shard=i, split=split, head=h, j=j, hashes=stamps, outputs=results,
                seal=e.digest(folder/"seal.json"), selection=None if reference else e.digest(Path("selection.json")))
    file = Path(f"eval/{'ref' if reference else ''}{i}.json")
    file.write_text(json.dumps(data, allow_nan=False))
    print(file, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    c.a.enable_strict_determinism(0)
    for index in sys.argv[2:]:
        run(int(index), sys.argv[1] == "ref")
