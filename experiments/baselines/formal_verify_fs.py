"""Independent numpy audit of locally produced test exports; do not load third-party result pickles."""
import hashlib
import json
from pathlib import Path
import pickle
import numpy as np
import torch
from formal_native_fs import DATA, digest, SRC


def audit(task, seed):
    folder = Path("native")/f"{task}{seed}"
    info = json.loads((folder/"done.json").read_text())
    result = next(folder.rglob("*.pkl"))
    assert digest(result) == info["results"][str(result.relative_to(folder))]
    payload = pickle.loads(result.read_bytes())
    assert (payload["seed"],payload["method"],len(payload["train_history"])) == (seed, "FSNet", 100)
    file = next((SRC/"datasets/convex"/task).glob("random*"))
    assert digest(file) == DATA[task]
    arrays = pickle.loads(file.read_bytes())
    test_idx = torch.randperm(10000, generator=torch.Generator().manual_seed(seed)).numpy()[8000:]
    audit_rows = []
    for size, batches in payload["test_results"]["detailed_results_all_batch_sizes"].items():
        def concatenate(field):
            return np.concatenate([r[field].detach().numpy() for r in batches])
        x,y,ref = map(concatenate,["X","Y_final","Y_true"])
        assert np.array_equal(x,arrays["X"][test_idx]) and np.array_equal(ref,arrays["Y"][test_idx])
        def cost(a):
            return (0.5*(a@arrays["Q"])*a + arrays["p"]*a).sum(1)
        gap = (cost(y)-cost(ref))/np.abs(cost(ref))
        eq = np.abs(y@arrays["A"].T - x).sum(1)
        if task=="socp":
            v = np.linalg.norm(np.einsum('kij,bj->bki', arrays["G"], y)+arrays['h'],axis=-1)
            v -= y@arrays["C"].T+arrays["d"]
        else:
            v = y@arrays["G"].T-arrays["h"]
            if task=="qcqp":
                v += .5*np.einsum('bi,kij,bj->bk',y,arrays["H"],y,optimize=True)
        ine = np.maximum(v,0).sum(1)+np.maximum(arrays['YL']-y,0).sum(1)+np.maximum(y-arrays['YU'],0).sum(1)
        a = np.stack([gap,eq,ine],axis=1)
        assert a.shape==(2000,3) and np.isfinite(a).all()
        reported = np.array([[b["metrics"][k] for k in
                         ("opt_gap_mean","eq_violation_l1_mean","ineq_violation_l1_mean")] for b in batches])
        computed = np.stack([a[i:i+size].mean(0) for i in range(0,len(a),size)])
        diff = float(np.abs(computed-reported).max())
        assert diff < 1e-8, diff
        np.savez_compressed(folder/f"audit{size}.npz", ids=test_idx, gap=gap,eq=eq,ine=ine)
        audit_rows.append(dict(seed=seed,task=task,batch=size,n=len(y),mean=a.mean(0).tolist(),
                        min=a.min(0).tolist(),max=a.max(0).tolist(),error=diff, wall=info["seconds"],
                        test_indices=hashlib.sha256(test_idx.tobytes()).hexdigest()))
    assert sorted(r["batch"] for r in audit_rows)==[256,512]
    return audit_rows


def main():
    torch.set_num_threads(1)
    report={}
    for task in DATA:
        if not all((Path("native")/f"{task}{s}/done.json").exists() for s in (2025,2027,2029)):
            continue
        rows = sum([audit(task,s) for s in (2025,2027,2029)],[])
        report[task]=rows
        avg = np.mean([r["mean"] for r in rows if r["batch"]==512],0)
        print(task,avg)
        # Execution check only. The thresholds here are ratios, NOT the paper's percentage points.
        report[task+"_gate"]=bool(-1e-3<=avg[0]<={"qp":.03,"qcqp":.07,"socp":.092}[task] and
                                  avg[1]<1e-3 and avg[2]<1e-4)
    assert report["qp_gate"]
    Path("fs_native.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
