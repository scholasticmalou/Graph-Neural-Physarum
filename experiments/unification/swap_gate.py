"""U12 structure, endpoint, gradient and loop checks on synthetic states."""
from swap_core import *
from src.material_coordinates import MaterialCoordinates


def inversion():
    x = torch.rand(96,21,dtype=torch.float64)+.5
    x /= x.sum(1,True)
    co = MaterialCoordinates(x,torch.ones(len(x),dtype=x.dtype),x.bool(),1.,.5,2.)
    score = torch.randn_like(x)
    score[:48] = score[:48].round()
    score[0] = 0.
    score[1,1:] = 2.
    prev = torch.zeros(len(x),dtype=x.dtype)
    for k in (0.,.01,.25,1.,8.,50.):
        y = box_softmax(x.log()+k*score,co)
        target = tv(y-x)
        assert (target>=prev-1.e-12).all()
        got,stat = exchange(co,x,score,target,True)
        diff = (y-got).abs().amax(1)
        different = diff>1.e-9
        if different.any():
            beta=stat["beta"]
            print("plateau check",k,int(different.sum()),float(diff.max()),flush=True)
            mid = torch.where(beta<0.,torch.full_like(beta,k+1.),.5*(k+beta))
            middle = box_softmax(x.log()+mid[:,None]*score,co)
            torch.testing.assert_close(tv(middle-x)[different],target[different],atol=2.e-10,rtol=1.e-9)
        if k==1.:
            identity,_ = exchange(co,x,score,target,True,y)
            assert torch.equal(identity,y)
        assert not stat["hit"].any()
        prev = target
    limit,meta = exchange(co,x,score,torch.ones_like(prev),True)
    assert meta["hit"].all() and meta["cap"][0]==0.
    assert (meta["cap"]>=prev-1.e-9).all()
    z = box_softmax(x.log()+100*score,co)
    torch.testing.assert_close(z[:48],limit[:48],atol=1.e-9,rtol=1.e-9)
    return float(meta["err"].max())


if __name__=="__main__":
    torch.manual_seed(1216)
    torch.set_num_threads(1)
    start = locked()
    error = inversion()
    stats = {}
    for job in tasks():
        if job[0] not in ("paired_24_1","micro_id_24_small","micro_M_42","water013","elec002","heat024"):
            continue
        for b,ds in batches(job):
            key = job[0]+"/"+b
            print(key,flush=True)
            nn,gg = frozen(*job[:2],b,ds,0)
            policy = load("shared",0)
            for side,ref in (("NN",nn),("GG",gg),("GN",None),("NG",None)):
                data,_ = rollout(ds,policy,side,ref,True)
                if "err" in data:
                    error = max(error,float(data["err"].max()))
            local(ds,nn,True)
            stats[key] = len(ds.x)
            if job[1]!="micro" or b.endswith("03"):
                break
    assert locked()==start and len(stats)==8
    save(HERE/"gate.json",dict(inputs=start,tests=stats,max_error=error))
    print("PASS",stats,error)
