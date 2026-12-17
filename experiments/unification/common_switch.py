"""U5 same-volume substitution witness. Reuse p's derivative and the executed readback."""
from collections import Counter
from contextlib import nullcontext
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os, sys, time, csv, json
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
O=HERE/"out"
U2,U3,U4=[Path(os.environ["GENFP_"+k]) for k in ("U2","U3","U4")]
sys.path.insert(0,str(U3))
from common_check import load
from common_domains import Electrical, Thermal, Water, thermal_inputs, Field, digest
from common_gate import micro, ops, core
from execute_eval import source

def certificate():
    records={U2/"eval/complete.json":"6c3fc42e3096134aef90b5e44189e0269cc2cfdf7de4485a9ac113721e20b8be",
             U3/"output/sealed.json":"65c1e24027b76f5372f9db52315fb49f339ed0d976f139d325eb19286a0b56a7",
             U4/"output/complete.json":"8c7f7a53292ff2c4b49b0256fc4bb06faa525a16ee1d3330cbb65e24a1a6753b"}
    assert all(digest(p)==h for p,h in records.items())
    for p,h in json.loads((U3/"checks.json").read_text())["proof"].items():
        assert digest(U3/p)==h
    return [*records.values(),digest(Path(__file__)),digest(HERE/"GENFP_U5_SUBSTITUTION_2026-12-16.md")]


class Capture:
    def __init__(self,response):
        self.r=response
        self.blocks=[]

    def __getattr__(self,k):
        return getattr(self.r,k)

    def forward(self,*pulses):
        fields=self.r.forward(*pulses)
        self.blocks.append(fields)
        return fields


class Micro:
    def __init__(self,block,g,mask,keys,_):
        self.g,self.mask,self.keys=g,mask,keys
        self.co,self.x=g.coordinates(),core.backbone.start(g)
        self.pm=core.old.passive_mask(g)
        self.block=block
        self.count=Counter()

    def solve(self,x,reference):
        eq=micro(self.g,x,self.co,self.mask,self.pm)
        self.count["loaded"]+=len(x)
        return eq,(eq.state.q*eq.transport.drop).sum(1)*ops.POWER


def minimum(m,mask):
    return m.masked_fill(~mask,torch.inf).amin(1).masked_fill(~mask.any(1),0.)


def two(m,mask):
    a,i=m.masked_fill(~mask,torch.inf).topk(2,1,largest=False)
    return i[:,0].masked_fill(~mask.any(1),-1),(a[:,1]-a[:,0]).masked_fill(mask.sum(1)<2,0.)


def rollout(ds,net,intervene):
    x=ds.x
    hist=None
    log=[]
    ticks=time.perf_counter()
    ds.count.clear()
    rms=[]
    bills=np.zeros(4,dtype=np.int64)
    for t in range(16):
        eq,j=ds.solve(x,t<15)
        obj=eq.service
        val=obj.margin(eq.state,True)
        now=minimum(val,obj.mask)
        rms.append(dict(x=x,power=j,marg=now,gap=(-val*obj.scale).relu().amax(1)))
        if t==15:
            break
        probe=Capture(eq.response)
        y,hist,d=net(replace(eq,response=probe),ds.co,x,hist)
        assert [len(a) for a in probe.blocks]==[2,1,1]
        delta=probe.blocks[1][0]
        mass=lambda z: .5*(z-x).abs().sum(1)
        p=d["proposal"]
        tv=mass(p)
        rho=mass(y)/tv.masked_fill(tv==0,1.)
        b=x+rho[:,None]*(p-x)
        torch.testing.assert_close(mass(y),mass(b),atol=1e-11,rtol=1e-10)
        def predict(amount):
            return eq.estimate(Field(amount[:,None]*delta.q,amount[:,None]*delta.p))
        original=predict(d["alpha"])
        eqvol=predict(rho)
        ma,mb,my=[obj.margin(a,True) for a in (original,eqvol,d["forecast"])]
        ia,ga=two(ma,obj.mask)
        ib,gb=two(mb,obj.mask)
        iy,gy=two(my,obj.mask)
        pa,pb,py=[minimum(a,obj.mask) for a in (ma,mb,my)]
        warn=(now>=0)&(pb>=0)&(py<0)
        use=warn & intervene
        log.append(dict(pa=pa,pb=pb,py=py,ia=ia,ib=ib,iy=iy,ga=ga,gb=gb,gy=gy,
                        move=mass(y),changed=mass(p),warn=warn,rerouted=.5*(y-b).abs().sum(1)))
        x=torch.where(use[:,None],b,y)
        hist=replace(hist,predicted=torch.where(use[:,None],obj.margin(eqvol),hist.predicted))
        ds.co.require_feasible(x)
        c=eq.response.calls
        bills+=[len(x),c["reference"],c["forward"],c["transpose"]]
    assert bills[2]==60*len(x) and bills[3]==30*len(x) and ds.count["loaded"]==16*len(x)
    return {k:torch.stack([v[k] for v in seq]).numpy() for seq in [rms,log] for k in seq[0]},dict(
        phys=dict(ds.count),response=bills.tolist(),seconds=time.perf_counter()-ticks)


def records(family,i,part):
    if family=="micro":
        tag,seed=part
        label="_".join(map(str,tag)) if type(tag)==tuple else f"M_{tag}"
        archive=U2/f"eval/local{seed}_{label}.npz"
        assert json.loads(archive.with_suffix(".json").read_text())["raw"]==digest(archive)
        with np.load(archive) as data:
            for pack in source(tag):
                key=pack[0]
                yield Micro(*pack),seed,key,data[key+"/x"],data[key+"/ok"]
    else:
        ds={"elec":Electrical,"heat":Thermal,"water":Water}[family](*part)
        key=f"{family}_{ds.n}_{ds.label}"
        archive=U3/f"output/{family}{i:03d}.npz"
        assert json.loads(archive.with_suffix(".json").read_text())["data"]==digest(archive)
        with np.load(archive) as data:
            for seed in (0,1):
                yield ds,seed,key,data[f"local{seed}/x"],data[f"local{seed}/margin"]>=0


@torch.no_grad()
def job(item):
    i,family,part,lock=item
    key=f"{family}{i:03d}"
    meta=O/(key+".json")
    if meta.exists():
        v=json.loads(meta.read_text())
        # Completed before the micro-only ledger was scoped away from GGA and thermal.
        prior=[*lock[:3],"5393be1a9da6f843df3e826ff7c8532c6f74b0b3fbc9c23caac35db9f1651952",lock[-1]]
        valid=v["lock"]==lock or (family in ("micro","elec") and v["lock"]==prior)
        assert valid and v["raw"]==digest(meta.with_suffix(".npz"))
        return key,digest(meta)
    raw,summary={},[]
    with (ops.count() if family=="micro" else nullcontext({})) as meter:
        for ds,seed,group,xx,ok in records(family,i,part):
            net=load("local",seed)
            a,la=rollout(ds,net,False)
            b,lb=rollout(ds,net,True)
            assert np.array_equal(a["x"][0],b["x"][0])
            untouched=~a["warn"].any(0)
            np.testing.assert_allclose(a["x"][:,untouched],b["x"][:,untouched],rtol=1e-8,atol=1e-9)
            assert np.array_equal(a["warn"].any(0),b["warn"].any(0))
            diff=np.max(abs(a["x"]-xx))
            flips=int(np.sum((a["marg"]>=0)!=ok))
            if diff>=1e-7 or flips:
                print(key,seed,"deviation",diff,flips,flush=True)
            ref=f"{group}/{seed}/"
            summary.append(dict(group=group,seed=seed,keys=ds.keys,peak=float(diff),flips=flips,
                                original=la,intervened=lb))
            for label,d in (("base",a),("test",b)):
                raw.update({ref+label+"/"+k:(v if k!="x" else v[:,~untouched]) for k,v in d.items()})
    np.savez_compressed(meta.with_suffix(".npz"),**raw)
    meta.write_text(json.dumps(dict(lock=lock,raw=digest(meta.with_suffix(".npz")),sets=summary,ops=dict(meter))))
    if i%20==0:
        print(key,"PASS",flush=True)
    return key,digest(meta)


if __name__=="__main__":
    torch.set_num_threads(1)
    lock=certificate()
    O.mkdir(exist_ok=True)
    tags=["id_24","ood_42",42,150,64]+[(300,a) for a in ("D","N","event")]
    tags+=[(n,"small") for n in ("id_24","ood_42",42,150)]
    matrix=[("elec",(n,g,m)) for n in (24,64) for g in (.5,1.5) for m in ("D","N","M")]
    matrix+=[("water",(n,h)) for n in (22,42) for h in (100,85)]
    matrix+=[("heat",parts) for parts in thermal_inputs()]
    tasks=[(i,family,p,lock) for i,(family,p) in enumerate(matrix)]
    tasks=[(j,"micro",(t,s),lock) for j,(t,s) in enumerate((t,s) for t in tags for s in (0,1))]+tasks
    with ProcessPoolExecutor(10) as pool:
        logs=dict(pool.map(job,tasks))
    assert len(logs)==232 and lock==certificate()
    (O/"complete.json").write_text(json.dumps(dict(lock=lock,logs=logs)))
    print("PASS",digest(O/"complete.json"))
