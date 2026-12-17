"""Numerical and accounting checks before launching U11."""
from budget_physics import *
import platform

LOCK = dict(micro="0a48d681b8d1a639afb81ee42cb8e9cf1fc8dbb4d44528168cacd2139051e183",
            transfer="d387a84db24a94dffb477da0c43a09414558971245a058cc3c2e37416a66e6a5",
            paired="0d6d1267f007b5e30989f40956ed46e196af1d77361c6f8637e7e4b5b0f6e693")


def seal():
    assert __debug__
    assert digest(U3/"output/sealed.json") == "65c1e24027b76f5372f9db52315fb49f339ed0d976f139d325eb19286a0b56a7"
    for name, key in LOCK.items():
        assert digest(U10/name/"complete.json") == key
    assert digest(U2/"eval/complete.json") == "6c3fc42e3096134aef90b5e44189e0269cc2cfdf7de4485a9ac113721e20b8be"
    assert digest(U8/"paired/seal.json") == "2ea8a8b073f8032c455c11c1a20b19de8da535ed1488568bf2b8f2a4deea538c"
    return dict(input=LOCK, src={p:digest(HERE/p) for p in (SPEC,"budget_physics.py","budget_gate.py")},
                versions=dict(python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__))


def sample(ds):
    x = ds.x
    actual, grad = probe(ds, x, True)
    v = torch.randn_like(x)
    v = x * (v - (v*x).sum(1, True))
    eps = 1.e-5
    def value(norm):
        s, _ = probe(ds, x + norm*v, False)
        return torch.where(actual["ok"], s["phi"], s["debt"])
    fd = (value(eps) - value(-eps)) / (2*eps)
    exact = (v * grad).sum(1)
    err = abs(exact-fd) / (1+abs(fd))
    print("gradient", len(x), int((~actual["ok"]).sum()), float(err.max()), flush=True)
    torch.testing.assert_close(exact, fd, rtol=5.e-5, atol=3.e-6)
    md = run_md(ds, 3, False)
    bt = run_md(ds, 3, True)
    np.testing.assert_array_equal(md["x"][1], bt["x"][1])
    same = equal(ds, md["x"][1], bt["x"][1])
    np.testing.assert_allclose(same["a_j"], md["j"][1])
    assert not equal(ds, md["x"][0], bt["x"][1])["mass"].any()
    if isinstance(ds, Micro):
        unit = ds.unit()
        np.testing.assert_allclose(unit["x"][0], md["x"][0], atol=1.e-13)
        np.testing.assert_array_equal(unit["ok"][0], md["ok"][0])
        np.testing.assert_allclose(unit["j"][0], md["j"][0])
    return dict(n=len(x),initial_failure=int((~actual["ok"]).sum()),max_error=float(err.max()),
                rejected=int((~bt["take"]).sum()))


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(61116)
    doc = seal()
    cases = {}
    for job in tasks():
        if job[0] in ("micro_id_24_small","micro_M_42","paired_24_1","elec002",
                      "water012","water013","heat016","heat017","heat023","heat024","paired_48_1"):
            for b, ds in batches(job):
                print(job[0], b, flush=True)
                cases[job[0]+"/"+b] = sample(ds)
                if job[1] == "paired":
                    break
    assert len(cases) >= 12
    assert sum(c["initial_failure"] for c in cases.values()) > 0
    assert sum(c["rejected"] for c in cases.values()) > 0
    assert seal() == doc
    save(HERE/"gate.json",dict(seal=doc, tests=cases))
    print("PASS", digest(HERE/"gate.json"))
