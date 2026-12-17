"""Post-seal check for family identity, ordered cuts and frozen comparators."""
from p2_adapt_stats import (ROOT, HERE, HOME, collect, analyze, read, sha, T, np)
from p2_feedback_stats import append_run

RUN=ROOT/"archive/micro_feedback_reduction_20261216"
NAME="GENFP_MICRO_FEEDBACK_REDUCTION_2026-12-16"


def verify():
    proof=read(RUN/"gate.json")
    lock=proof["lock"]
    assert lock["source"]==sha(HOME/"release/complete.json")
    assert lock["weights"]==sha(HOME/"fit/sealed.json")
    assert lock["code"]==sha(HERE/"p2_reduce.py")==sha(RUN/"p2_reduce.py")
    assert lock["gate"]==sha(HERE/"p2_reduce_gate.py")==sha(RUN/"p2_reduce_gate.py")
    assert lock["spec"]==sha(ROOT/f"experiments/protocols/{NAME}.md")==sha(RUN/(NAME+".md"))
    assert lock["precision"]==sha(HOME/"p2_balance_precision.py")
    for label,h in lock["receipts"].items():
        assert sha(HOME/f"fit/{label}/refinement.json")==h
    release=read(RUN/"release/complete.json")
    for key,h in release["jobs"].items():
        rec=read(RUN/f"release/{key}.json")
        guard=read(RUN/f"precision/{key}.json")
        seed=str(rec["seed"])
        old=proof["results"][seed]
        assert guard["release"]==h and rec["weight"]==old["interventions"][rec["policy"]]["model"]
        if rec["policy"] in ("neural","rank","uniform","no_credit"):
            assert rec["weight"]==old["origin"]==read(HOME/f"fit/global_live{seed}/done.json")["state"]
        for row in guard["corrections"]:
            assert row["corrected"]<1.e-8 and row["flow_vs_60digits"]<1.e-8
    return dict(gate=sha(RUN/"gate.json"),lock=lock)


if __name__=="__main__":
    index,before,after=collect()
    extras=append_run(RUN,verify(),index)
    analyze(before+after+extras,["global_live","brake","rank","neural","both","continued_brake"],
            NAME,RUN/"report")
