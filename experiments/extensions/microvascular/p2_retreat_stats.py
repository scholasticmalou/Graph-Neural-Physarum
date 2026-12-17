"""X27 local join. Rebuild the historical gates and verify the parent array by array."""
from p2_adapt_stats import (ROOT, HERE, HOME, collect, analyze, read, sha, T, np)
from p2_feedback_stats import append_run, ARCHIVE
from p2_feedback_review import review

RUN = ROOT/"archive/micro_retreat_20261216"
STEM = "GENFP_MICRO_RETREAT_2026-12-16"
ARMS = ("original", "uniform", "A04", "B04", "A20", "B20")


def verify():
    assert sha(RUN/"release/complete.json") == "7bbe55634f7b5d22cc1adac3e4ccfda04919dc3ed7de6fcbce4ea10e05ed68ac"
    doc = read(RUN/"gate.json")
    lock = doc["lock"]
    assert lock["origin"] == sha(HOME/"release/complete.json")
    assert lock["brake"] == sha(ARCHIVE/"release/complete.json")
    assert lock["precision"] == sha(HOME/"p2_balance_precision.py")
    for name, part in (("code", "p2_retreat.py"), ("gate", "p2_retreat_gate.py")):
        assert lock[name] == sha(RUN/part) == sha(HERE/part)
    assert lock["spec"] == sha(ROOT/"experiments/protocols"/(STEM+".md")) == sha(RUN/(STEM+".md"))
    manifest = read(RUN/"release/complete.json")
    assert tuple(manifest["arms"]) == ARMS
    equal = 0
    for key, h in manifest["jobs"].items():
        entry = read(RUN/f"release/{key}.json")
        seed, arm = str(entry["seed"]), entry["policy"]
        old = read(HOME/f"fit/global_heads{seed}/done.json")
        assert lock["weights"][int(seed)] == old["hash"] and entry["weight"] == old["state"]
        for device in ("cpu", "cuda"):
            assert doc["results"][seed][device][arm]["net"] == entry["weight"]
        receipt = read(RUN/f"precision/{key}.json")
        assert receipt["release"] == h
        for row in receipt["corrections"]:
            assert row["corrected"] < 1.e-8 and row["flow_vs_60digits"] < 1.e-8
        for v in entry["fields"].values():
            n = v["n"]
            assert v["response"] == dict(factor=15*n, law=15*n, forward=45*n, transpose=15*n)
        with np.load(RUN/f"release/{key}.npz") as z:
            if arm == "original":
                old_name = key.replace(arm, "global_heads")
                with np.load(HOME/f"release/{old_name}.npz") as prev:
                    for field in prev:
                        np.testing.assert_array_equal(z[field], prev[field])
                        equal += 1
            for block in entry["fields"]:
                p = block+"/"
                m, w = z[p+"low"], z[p+"w"]
                if arm in ARMS[2:]:
                    d = np.clip((m-.02)/(.02 if arm.endswith("04") else .18), 0., 1.)
                    np.testing.assert_allclose(w, 1-3*d**2+2*d**3, rtol=0, atol=2e-14)
                if arm == "uniform":
                    assert not z[p+"allocation"].any()
                np.testing.assert_array_equal(z[p+"original_alpha"], z[p+"alpha"])
    print("identical X25 arrays", equal, flush=True)
    return dict(gate=sha(RUN/"gate.json"), lock=lock)


if __name__ == "__main__":
    idx, before, after = collect()
    new = append_run(RUN, verify(), idx)
    assert tuple(new) == ARMS
    analyze(before+after+new, ["global_heads", "brake", *ARMS], STEM, RUN/"report")
    review(RUN, RUN/"report", STEM)
