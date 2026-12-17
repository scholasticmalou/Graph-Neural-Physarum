"""Posthoc verification of archived development states. Never generates a proposal."""
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
import torch

from experiments.baselines.score_linear import verified
from experiments.transfer.service_stress import BASE, PUBLIC, INTAKE, case, read, save, sha
from experiments.extensions.microvascular import microvascular_physics as mv
from src import hanoi_hydraulics as hw


def anatomy(ds, y):
    g = ds.batch
    d = ds.chart.to_native(y)
    k,_ = mv.conductance_nl_min_mmhg(d,g.lengths,g.hematocrit,g.edge_mask,in_vivo=g.in_vivo)
    u,v = g.edge_index[0].numpy()
    # Separate assembly and sparse LU. Ground the free field at the single pressure anchor.
    m,n = len(u),g.node_mask.shape[1]
    fixed = g.fixed_mask[0].numpy()
    assert int(fixed.sum())==1 and int(g.capillary_mask.sum())==553
    incidence = sparse.csr_matrix((np.r_[np.ones(m),-np.ones(m)],
                                  (np.tile(np.arange(m),2),np.r_[u,v])),shape=(m,n))
    a = incidence[:,~fixed]
    mat = a.T @ sparse.diags(k[0].numpy()) @ a
    rhs = g.node_inflow[0].numpy()[~fixed]
    p = spsolve(mat.tocsc(),rhs)
    drop = a@p
    q = k[0].numpy()*drop
    balance = np.abs(a.T@q-rhs).max()
    margin = (np.abs(q)-g.q_min_capillary[0].numpy())[g.capillary_mask[0].numpy()]
    power = (q@drop)*mv.POWER_NW_PER_NL_MMHG_MIN
    return float(power),margin,balance,0.


def water(ds,y):
    g = ds.batch
    d = ds.chart.to_native(y)
    sol = hw.solve_hazen_williams(d,g)
    flow,heads = sol["Q"][:,0],sol["H"][:,0]
    a = ds.top.full_incidence(torch.float64)
    net = (a.mT@flow[...,None]).squeeze(-1)
    balance = float((net+g.demands[:,0])[ds.top.free].abs().max())
    resistance = hw._compute_resistance_coeff(d,g.lengths,g.roughness,g.edge_mask)
    loss = hw._headloss_and_deriv_q(sol["Q"],resistance,g.edge_mask)[0][:,0]
    err = float(((a@heads[...,None]).squeeze(-1)-loss).abs().max())
    margin = (heads-g.effective_h_min(dtype=torch.float64))[ds.top.free].numpy()
    return float(sol["diss_kw"][0]),margin,balance,err


@torch.no_grad()
def check():
    torch.set_num_threads(1)
    intake = read(verified(PUBLIC/"intake.json",INTAKE))
    expected = dict(hanoi=240.712,balerma=7.148,pescara=427.541,modena=91.483,zhijiang=17.881)
    output = {}
    for kind,fn in (("micro",anatomy),("water",water)):
        root = BASE/(kind+"_stress")
        hashes = read(root/"complete.json")["files"]
        inputs = torch.load(verified(PUBLIC/(kind+".pt"),intake["public"][kind]),weights_only=True)
        for name,sample in inputs.items():
            ds,_ = case(kind,"static",sample)
            records = {}
            key = name+".npz"
            with np.load(verified(root/key,hashes[key])) as data:
                for method in ("shared0","shared1","MD","BT"):
                    pre = "static/"+method+"/"
                    table = []
                    for t,row in enumerate(data[pre+"x"]):
                        y = torch.tensor(row)
                        ds.chart.require_feasible(y)
                        j,margin,balance,err = fn(ds,y)
                        dev = abs(j-float(data[pre+"cost"][t,0]))
                        gap = max(0.,-float(margin.min()))
                        tol = 1.e-6 if kind=="micro" else 1.e-4
                        assert (gap<=tol)==bool(data[pre+"ok"][t,0])
                        assert int((margin < -tol).sum())==int(data[pre+"count"][t,0])
                        assert abs(gap-float(data[pre+"gap"][t,0]))<1.e-6 and dev<1.e-6
                        if t==0:
                            if kind=="micro":
                                assert abs(j-72.110)<.00051
                            else:
                                assert abs(gap-expected[name])<.00051
                        table.append((float(margin.min()),float(balance),err,dev,float(y.sum()-1.)))
                    a = np.array(table)
                    records[method] = dict(states=len(a),min_margin=float(a[:,0].min()),
                       final_margin=float(a[-1,0]),max_mass_error=float(a[:,1].max()),
                       max_head_error=float(a[:,2].max()),max_cost_error=float(a[:,3].max()),
                       max_budget_error=float(abs(a[:,4]).max()))
            output[name] = records
    save(BASE/"physical_check.json",dict(cases=output,code=sha(Path(__file__))))
    for name, values in output.items():
        print(name, {k:max(v[k] for v in values.values()) for k in values["MD"] if k.startswith("max")})


if __name__=="__main__":
    check()
