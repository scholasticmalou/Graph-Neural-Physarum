"""Audit P0 query coverage from frozen packets; no fitting, rollout or hydraulic calls."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from verify import TOL, read, sha

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "archive/absolute_service_20261214"
INDEX_SHA = "ad9dddc6a399a35cae412de81d06759be99dbb75edbf119c6f2058516d1bd94b"


def bottom(values, k):
    """Include all ties at the cutoff. A node ID must not break a tie."""
    if not len(values) or k < 1 or not np.isfinite(values).all():
        raise ValueError("expected positive k and finite user margins")
    j = min(k, len(values)) - 1
    return values <= np.partition(values, j)[j]


def queries(current, preview):
    c1, p1 = bottom(current, 1), bottom(preview, 1)
    c2, p2 = bottom(current, 2), bottom(preview, 2)
    return dict(current1=c1, preview1=p1, union1=c1 | p1,
                current2=c2, preview2=p2, union2=c2 | p2)


def checks():
    c = np.array([1., 2., 2., 4., 3.])
    z = np.array([8., 5., 6., 7., 4.])
    order = [2, 0, 4, 3, 1]
    assert bottom(c, 2).tolist() == [True, True, True, False, False]
    for name, mask in queries(c, z).items():
        np.testing.assert_array_equal(queries(c[order], z[order])[name], mask[order])
    assert bottom(np.array([1.]), 2).all()


def panels():
    index = ARCHIVE / "evaluated.json"
    assert sha(index) == INDEX_SHA
    manifest = read(index)
    assert sha(ARCHIVE / "sealed.json") == manifest["stamp"]["seal"]
    for i, digest in manifest["files"].items():
        header = ARCHIVE / "eval" / (i + ".json")
        assert sha(header) == digest
        panel = read(header)
        assert panel["stamp"] == manifest["stamp"] and panel["i"] == int(i)
        yield panel


def audit():
    checks()
    tags, seen, failed = {}, set(), set()
    counts, sizes, by_query = Counter(), Counter(), {}
    for panel in panels():
        for key in panel["keys"]:
            assert tags.setdefault(key, panel["tag"]) == panel["tag"]
        for row in panel["rows"]:
            if row["arm"] != "sec" or row["task"] != "wide":
                continue
            path = ARCHIVE / "eval" / row["file"]
            assert sha(path) == row["sha"]
            with np.load(path) as z:
                mask, start = z["target"], z["start_room"]
                actual, pred, raw = z["actual_room"], z["pred_room"], z["base_room"]
            assert actual.shape == pred.shape == raw.shape == (15, *mask.shape)
            for j, key in enumerate(panel["keys"]):
                episode = (key, panel["head"], row["seed"])
                assert episode not in seen
                seen.add(episode)
                valid = mask[j]
                for t in range(15):
                    current = (start[j] if t == 0 else actual[t-1, j])[valid]
                    if current.min() < -TOL:
                        continue
                    proposal = pred[t, j, valid]
                    candidates = queries(current, proposal)
                    alarm = proposal.min() < -TOL
                    # Both outcome arrays are labels; neither is used by queries().
                    truth = actual[t, j, valid] < -TOL
                    raw_safe = raw[t, j, valid].min() >= -TOL
                    n = int(truth.sum())
                    counts.update(eligible=1, users=len(current), alarms=int(alarm), lost_users=n)
                    if n:
                        failed.add(key)
                        sizes[n] += 1
                        counts.update(crossings=1, missed=int(not alarm), introduced=int(raw_safe))
                        if not alarm:
                            counts["positive_pair"] += int(min(current.min(), proposal.min()) > 0)
                    for name, selection in candidates.items():
                        summary = by_query.setdefault(name, Counter())
                        hits = int((truth & selection).sum())
                        summary.update(queries=int(selection.sum()), hits=hits, any=int(hits > 0),
                                       all=int(n > 0 and hits == n), missed_hit=int(hits > 0 and not alarm),
                                       introduced_hit=int(hits > 0 and raw_safe))
    assert len(seen) == 800 and len({k for k, _, _ in seen}) == 200
    assert counts["eligible"] == 9998 and counts["alarms"] == 303
    assert (counts["crossings"], counts["missed"], counts["introduced"]) == (117, 20, 18)
    assert sizes == {1: 111, 2: 6}
    assert (by_query["current1"]["any"], by_query["preview1"]["any"]) == (92, 112)
    assert by_query["union1"]["any"] == 115 and by_query["preview1"]["missed_hit"] == 20
    assert [by_query["union2"][k] for k in ("queries", "any", "all", "hits")] == [22309, 117, 116, 122]
    return dict(input_sha256=INDEX_SHA, code_sha256=sha(Path(__file__)), arm="abs_sec", task="wide",
                topology_tags=Counter(tags.values()), episodes=len(seen), affected_topologies=len(failed),
                counts=counts, affected_users_per_crossing=sizes, by_query=by_query)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional new audit file; existing results are read-only")
    dest = parser.parse_args().output
    outcome = audit()
    text = json.dumps(outcome, indent=2, sort_keys=True)
    if dest:
        with dest.open("x", encoding="utf-8") as fp:
            print(text, file=fp)
    print(text)
