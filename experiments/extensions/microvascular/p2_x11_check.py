"""Read-only witness verification from the stored states and independent incidence sums."""
from p2_x11_panel import ROOT, SIZES, ops, panel, event_data, PH, save, read, sha, torch, np, Path, write


PLACED=ROOT/"placement"
CHECK=ROOT/"review"
assert sha(PLACED/"complete.json")=="9b292984d543b0abb108da26cf4fa388bd5f153be88007250c564aed61f7a78e"


def certify(key,info,data):
    record=read(PLACED/(key+".json"))
    r=record["info"]
    g,mask=data[r["split"]]
    row=r["j"]
    h=g.slice(slice(row,row+1))
    count=len(record["trials"])
    m=r["m"]
    tar=r["i"]
    assert h.edge_mask.sum()==m
    path=PLACED/(key+".npz")
    assert sha(path)==record["digest"]
    with np.load(path) as z:
        x,y,s,f,w=[torch.from_numpy(z[field]) for field in ("x","y","s","f","z")]
        q,p=torch.from_numpy(z["q"]),torch.from_numpy(z["p"])
    assert count==len(w) and (w[:,tar]==y[tar]).all()
    full=torch.nn.functional.pad(w,(0,h.edge_mask.shape[1]-m))
    chart=h.coordinates()
    assert ((full>=chart.lower-1.e-12)&(full<=chart.upper+1.e-12)).all()
    diam=torch.sqrt(full*h.budget[:,None]/(np.pi/4*h.lengths.clamp_min(1.e-8)))
    diam=torch.where(mask[row],(diam*.05).clamp_min(1.5),diam)
    law=PH.conductance_nl_min_mmhg(diam,h.lengths,h.hematocrit,h.edge_mask,in_vivo=h.in_vivo)[0][:,:m]
    u,v=h.edge_index[0,:,:m]
    dp=p[:,u]-p[:,v]
    torch.testing.assert_close(law*dp,q,atol=1.e-8,rtol=1.e-10)
    power=(q*dp).sum(1)*ops.POWER
    net=torch.zeros_like(p)
    net.index_add_(1,u,q)
    net.index_add_(1,v,-q)
    fixed=h.fixed_mask[0]
    torch.testing.assert_close(p[:,fixed],h.bc_pressure[:,fixed].expand(count,-1))
    res=net[:,~fixed].abs().max()
    assert res<1.e-8
    ok=((q.abs()+1.e-6>=h.q_min_capillary[0,:m]) | ~h.capillary_mask[0,:m]).all(1)
    known=info[r["split"]]
    assert r["graph"]==known["keys"][known["events"][row]["graph_idx"]]
    tv=(w-x).abs().sum(1)*.5
    diff=(tv-r["move"]).abs().max()
    assert diff<2.e-11 and (w.sum(1)-1).abs().max()<2.e-11
    for i,t in enumerate(record["trials"]):
        if t["mode"]!="box":
            assert (w[i]>=torch.minimum(s,f)-1.e-12).all() and (w[i]<=torch.maximum(s,f)+1.e-12).all()
        if t["mode"]=="same":
            assert abs((w[i]-s).abs().sum() - r["theta"]*(s-f).abs().sum()) < 5.e-11
        assert bool(ok[i])==t["service"]
        assert abs(t["dp"]-float(dp[i,tar].abs()))<1.e-8
        assert abs(t["pct"]-float(100*(power[i]/r["power"]-1)))<1.e-8
        assert bool(ok[i] and dp[i,tar].abs()>=r["pre_dp"]-1.e-10)==t["restore"]
    return dict(count=count,flow=float(res),move=float(diff),balance=float((w.sum(1)-1).abs().max()))


if __name__=="__main__":
    CHECK.mkdir(exist_ok=True)
    data,info,geometry={},{},{}
    for name in ("id_24","ood_42",*SIZES):
        d,meta=panel(name)
        data[name]=event_data(d["D"],meta)[:2]
        info[name]=meta
        g=d["D"]
        geometry[name]=write(CHECK/f"{name}.npz",dict(edge=g.edge_index,nodes=g.node_mask,valid=g.edge_mask,
                         target=g.capillary_mask,minimum=g.q_min_capillary,coords=g.coords,bc=g.bc_pressure))
    reports={}
    for key,proof in read(PLACED/"complete.json")["files"].items():
        assert sha(PLACED/(key+".json"))==proof
        reports[key]=certify(key,info,data)
    out=dict(code=sha(Path(__file__)),geometry=geometry,checks=reports)
    save(CHECK/"done.json",out)
    print("CHECKED",sum(v["count"] for v in reports.values()),max(v["flow"] for v in reports.values()),
          max(v["move"] for v in reports.values()),sha(CHECK/"done.json"))
