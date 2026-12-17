"""Predeclared frozen X26 interventions. Original score input and direct score are distinct."""
from contextlib import contextmanager
import os
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
X25 = Path(os.environ["GENFP_X25"])
sys.path.insert(0,str(X25))
from p2_adapt_fit import signature as fit_lock, load
from p2_adapt import PANEL, sha, read, save, torch, batches, state, inherited
from p2_balance_precision import checked
import p2_feedback_eval as evaluation
import p2_feedback_transfer as core

SPEC = ROOT/"GENFP_MICRO_FEEDBACK_REDUCTION_2026-12-16.md"
LABELS = ("neural","rank","uniform","no_credit","half_quota","full_move",
          "only_f","only_s","frozen_neural","continued_brake")
OLD_RUN = evaluation.run
ATTR = core.attribution
CLOSE = evaluation.close


def lock():
    index = X25/"release/complete.json"
    doc = read(index)
    assert __debug__ and doc["lock"]==fit_lock() and doc["rows"]==4*894
    receipts = {}
    for folder in (X25/"fit").iterdir():
        file=folder/"refinement.json"
        if file.exists():
            meta=read(file)
            assert meta["repair"]==sha(X25/"p2_balance_precision.py")
            assert meta["corrections"] and all(c["corrected"]<1e-8 for c in meta["corrections"])
            receipts[folder.name] = sha(file)
    return dict(source=sha(index),weights=sha(X25/"fit/sealed.json"),spec=sha(SPEC),
                code=sha(ROOT/"p2_reduce.py"),precision=sha(X25/"p2_balance_precision.py"),
                receipts=receipts,gate=sha(ROOT/"p2_reduce_gate.py"))


def model(label,seed):
    core.require(label in LABELS,"unknown intervention")
    if label=="frozen_neural":
        return inherited(seed),"both"
    if label=="continued_brake":
        return load("old_live",seed)[0],"brake"
    return load("global_live",seed)[0],"both"


@torch.no_grad()
def configure(net,label):
    # Exact endpoints in FP64, on an in-memory copy; no change to the source files.
    if label in ("half_quota","only_s","only_f"):
        net.head[-1].weight.zero_()
        net.head[-1].bias.fill_({"only_s":-160.,"half_quota":0.,"only_f":160.}[label])
    if label=="full_move":
        net.fixed["step"][-1].weight.zero_()
        net.fixed["step"][-1].bias.fill_(64.)


def get(label,seed):
    net,arm=model(label,seed)
    configure(net,label)
    return net,arm,False


def verify_action(label,a):
    s,f = a["source"],a["full"]
    if label in ("neural","frozen_neural","no_credit","uniform"):
        CLOSE(a["raw"],a["change"])
    if label in ("rank","uniform"):
        CLOSE(a["raw"],a["rank"])
    if label=="uniform":
        assert not a["raw"].any()
        CLOSE(a["proposal"],s+a["theta"][:,None]*(f-s),2.e-12)
    if label in ("half_quota","only_s","only_f"):
        value = {"only_s":0.,"half_quota":.5,"only_f":1.}[label]
        assert (a["theta"]==value).all()
        if value!=.5:
            CLOSE(a["proposal"],s if value==0 else f,0.)
    if label=="full_move":
        assert (a["alpha"]==1).all()


@contextmanager
def intervention(label):
    core.require(label in LABELS,"unregistered intervention")
    def attribute(*args):
        a = ATTR(*args)
        if label in ("neural","frozen_neural","uniform","no_credit"):
            a["rank"] = torch.zeros_like(a["rank"])
        if label in ("rank","uniform"):
            a["change"] = torch.zeros_like(a["change"])
        a["raw"] = a["rank"] + a["change"]
        return a

    def no_credit_design(*args):
        u,feat = full_design(*args)
        # Last of 50 edge inputs is sat(u,10); preserve the 4-dimensional graph summary.
        assert feat.size(-1)==54
        CLOSE(feat[...,49],u/torch.hypot(u,u.new_tensor(10.)))
        feat = feat.clone()
        feat[...,49] = 0.
        return u,feat

    def validate(net,r,*args):
        for a in r["actions"]:
            verify_action(label,a)
        return full_audit(net,r,*args)

    full_design = core.design
    full_audit = evaluation.audit
    with patch.object(core,"attribution",attribute), patch.object(evaluation,"audit",validate), \
         patch.object(core,"design",no_credit_design if label=="no_credit" else full_design):
        yield


def run(job):
    _,_,_,label,seed,part = job
    with intervention(label),checked() as precision:
        name,h = OLD_RUN(job)
    rec = ROOT/"precision"/(name+".json")
    if not rec.exists():
        save(rec,dict(release=h,corrections=precision))
    assert read(rec)["release"]==h
    return name,h


def signature():
    gate = ROOT/"gate.json"
    meta = read(gate)
    assert meta["lock"]==lock() and set(meta["results"])=={"0","1"}
    return dict(gate=sha(gate),lock=meta["lock"])


if __name__=="__main__":
    (ROOT/"precision").mkdir(exist_ok=True)
    with patch.object(evaluation,"run",run):
        evaluation.evaluate(ROOT,LABELS,signature,get,workers=12)
